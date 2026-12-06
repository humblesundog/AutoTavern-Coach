"""End-to-end automated tests for AutoTavern self-training, Power.log, CoachAdvisor, Backend & Codex Queue."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import taverngym
from backend.server import app
from scripts.codex_queue import detect_rate_limit, process_queue
from training.coach.advisor import CoachAdvisor, snapshot_to_game
from training.config import get_preset
from training.data.card_features import prepare_card_table
from training.data.match_store import MatchStore
from training.data.obs_parser import ObsLayout
from training.data.powerlog_parser import MinionSnapshot, OpponentSnapshot, ParsedMatch, TurnSnapshot, parse_power_log_file
from training.eval.arena import evaluate_vs_bots
from training.eval.bench_eval import evaluate_checkpoint_on_bench
from training.models.checkpoint import load_checkpoint, save_checkpoint
from training.models.entity_transformer import EntityTransformer
from training.rl.distill import distill_policy
from training.rl.league import OpponentLibraryAdapter
from training.rl.ppo_trainer import PPOTrainer
from training.scripts.transfer_weights import transfer_checkpoint_weights

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_LOG = REPO_ROOT / "training" / "data" / "sample_power.log"


def test_opponent_library_uses_fresh_observations_once(tmp_path: Path) -> None:
    library = MatchStore(tmp_path / "observations.db")
    board = [MinionSnapshot(101, "BG28_300", atk=4, hp=2, permanent_atk=1, permanent_hp=1)]
    seen_at_six = OpponentSnapshot(7, board=board, observed_turn=6, observation_source="combat_log")
    seen_at_ten = OpponentSnapshot(7, board=board, observed_turn=10, observation_source="combat_log")
    ambiguous = OpponentSnapshot(8, board=board)
    match = ParsedMatch("observed", "37.2", mmr_estimate=8400, turns=[
        TurnSnapshot(6, "combat", opponents=[seen_at_six]),
        TurnSnapshot(6, "recruit", opponents=[seen_at_six]),
        TurnSnapshot(9, "recruit", opponents=[seen_at_six, ambiguous]),
        TurnSnapshot(10, "combat", opponents=[seen_at_ten]),
    ])
    assert library.ingest_match(match)["opponent_boards_added"] == 2
    assert library.ingest_match(match)["opponent_boards_added"] == 2
    assert library.get_match_turns("observed")[2]["opponents"][0]["observed_turn"] == 6

    with library._conn() as conn:
        conn.execute("""INSERT INTO opponent_boards (match_id, patch_version, turn, tier, board_json)
                        VALUES ('observed', '37.2', 9, 4, '[]')""")
    stats = library.opponent_library_stats("37.2")
    assert stats["legacy_opponent_boards_excluded"] == 1
    assert stats["total_opponent_boards"] == 2
    out = tmp_path / "opponents.jsonl"
    assert library.export_opponent_library(out, "37.2")["exported_boards"] == 2
    entries = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["player_id"], r["turn"], r["observed_turn"], r["snapshot_turn"]) for r in entries] == [
        (7, 6, 6, 6), (7, 10, 10, 10),
    ]
    assert entries[0]["total_stats"] == 2
    assert entries[0]["mmr_source"] == "local_player_estimate"
    with out.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"turn": 9, "board": entries[0]["board"]}) + "\n")
        file.write(json.dumps({**entries[0], "observation_source": "visible_entities"}) + "\n")
    adapter = OpponentLibraryAdapter(out, require_combat_observation=True)
    assert adapter.total_entries == 2
    assert adapter.sample_board(9, np.random.default_rng(1), exact_turn=True) is None


def test_obs_layout_and_18m_parameter_count(tmp_path: Path) -> None:
    layout = ObsLayout.from_engine()
    assert layout.obs_floats == taverngym.OBS_FLOATS
    assert layout.obs_cards == taverngym.OBS_CARDS
    assert layout.n_actions == taverngym.N_ACTIONS

    card_table = prepare_card_table(cache_path=tmp_path / "cards.pt", text_encoder="hash", text_dim=128)
    assert card_table["static"].shape[0] == taverngym.N_CARDS
    assert card_table["text_emb"].shape == (taverngym.N_CARDS, 128)

    # Verify full 18M primary preset parameter budget
    cfg_18m = get_preset("colab_l4_18m")
    model_18m = EntityTransformer(cfg_18m.model, layout, card_table["static"], card_table["text_emb"])
    n_params = model_18m.count_parameters()
    assert 15_000_000 <= n_params <= 21_000_000, f"Expected ~18M params, got {n_params:,}"

    # Verify exact forward pass + strict illegal-action masking
    g = taverngym.Game(seed=7)
    f_b, c_b = g.observe(0)
    m_b = g.legal_mask(0)
    f = torch.from_numpy(np.frombuffer(f_b, dtype="<f4").copy()).unsqueeze(0)
    c = torch.from_numpy(np.frombuffer(c_b, dtype="<i4").copy()).unsqueeze(0)
    m = torch.from_numpy(np.frombuffer(m_b, dtype=np.uint8).astype(bool).copy()).unsqueeze(0)

    logits, val, pl = model_18m(f, c, m)
    assert logits.shape == (1, taverngym.N_ACTIONS)
    assert val.shape == (1,)
    assert pl.shape == (1, 8)
    probs = torch.softmax(logits, dim=-1)
    illegal_prob = probs[~m].sum().item()
    assert illegal_prob < 1e-6, f"Illegal action received non-zero prob: {illegal_prob}"


def test_smoke_pfsp_training_resume_gate_g2_and_distill(tmp_path: Path) -> None:
    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(tmp_path / "run_smoke")
    cfg.ppo.total_iterations = 2
    card_cache = tmp_path / "cards.pt"

    trainer = PPOTrainer(cfg, card_cache_path=card_cache)
    res1 = trainer.train(max_iterations=2, resume=None)
    assert res1["iterations_completed"] == 2
    assert res1["total_steps"] > 0
    latest = Path(res1["latest_checkpoint"])
    assert latest.is_file()

    # Resume seamlessly to iteration 3 (Colab reconnect verification)
    trainer2 = PPOTrainer(cfg, card_cache_path=card_cache)
    res2 = trainer2.train(max_iterations=3, resume="auto")
    assert res2["iterations_completed"] == 3
    assert res2["total_steps"] > res1["total_steps"]

    # Gate G2 contract check: tampering source_hash must raise RuntimeError
    bad_ckpt = tmp_path / "bad_g2.pt"
    payload = torch.load(latest, map_location="cpu", weights_only=False)
    payload["contract"]["source_hash"] = "deadbeef00000000"
    torch.save(payload, bad_ckpt)
    with pytest.raises(RuntimeError, match="Gate G2"):
        load_checkpoint(bad_ckpt, strict_contract=True)

    # Arena evaluation on unseen seeds
    loaded, _ = load_checkpoint(latest, device="cpu", strict_contract=True)
    eval_res = evaluate_vs_bots(loaded, n_games=2, seed=912_345, threads=2)
    assert eval_res["games"] == 2
    assert 1.0 <= eval_res["avg_place"] <= 8.0

    # Policy distillation smoke test (teacher -> slightly wider student)
    student_cfg = get_preset("smoke").model
    student_cfg.d_model = 96
    student_cfg.n_layers = 2
    distill_res = distill_policy(
        teacher_ckpt=latest,
        student_model_cfg=student_cfg,
        out_ckpt=tmp_path / "distilled.pt",
        steps=2,
        n_games=2,
        batch_size=16,
        device_str="cpu",
    )
    assert Path(distill_res["out_ckpt"]).is_file()


def test_powerlog_store_and_coach_advisor(tmp_path: Path) -> None:
    matches = parse_power_log_file(SAMPLE_LOG, patch_version="37.0.2", mmr_estimate=8500)
    assert len(matches) == 1
    assert len(matches[0].turns) >= 2
    assert matches[0].lobby_races == ["MECH", "BEAST", "DRAGON", "MURLOC", "UNDEAD"]

    last_turn = matches[0].turns[-1]
    assert last_turn.hero_power_card_id == "TB_BaconShop_HP_035"
    assert last_turn.hero_power_exhausted is True
    assert last_turn.hero_power_activations >= 2
    m40 = next(m for m in last_turn.board if m.entity_id == 40)
    assert "BG26_148e" in m40.magnetic_attachments
    assert "BG20_100e_COMBAT" in m40.temp_enchantments
    assert m40.atk == 30
    assert m40.permanent_atk == 24
    assert m40.permanent_hp == 18

    db = MatchStore(tmp_path / "test.db")
    info = db.ingest_match(matches[0])
    assert info["opponent_boards_added"] >= 1

    stats = db.opponent_library_stats(patch_version="37.0.2")
    assert stats["total_matches"] == 1
    assert stats["total_opponent_boards"] >= 1

    export = db.export_opponent_library(tmp_path / "opp.jsonl", patch_version="37.0.2")
    assert export["exported_boards"] >= 1
    assert Path(export["path"]).is_file()

    # Reconstruct live game from parsed snapshot and run hybrid coach (zero weights)
    turns = db.get_match_turns(matches[0].match_id)
    g = snapshot_to_game(turns[-1])
    coach = CoachAdvisor()
    rec = coach.recommend(g, seat=0, top_k=3, combat_sims=64)
    assert rec["mode"] == "engine_lookahead"
    assert len(rec["recommendations"]) >= 1
    pos = coach.optimize_positioning(g, seat=0, sims_per_eval=64)
    assert pos["evaluated"] >= 1


def test_codex_queue_rate_limit_and_retry(tmp_path: Path) -> None:
    limited, secs = detect_rate_limit("Error 429: Rate limit reached, try again in 1h 30m.")
    assert limited is True
    assert secs == 5460  # 5400 + 60s buffer

    limited2, secs2 = detect_rate_limit("All tests passed cleanly.")
    assert limited2 is False
    assert secs2 is None

    # Mock CLI that fails with rate limit on cycle 1, succeeds on cycle 2
    marker = tmp_path / "called.flag"
    mock_cli = tmp_path / "mock_codex.py"
    mock_cli.write_text(
        f"""
import sys, pathlib
p = pathlib.Path({str(marker)!r})
if not p.exists():
    p.write_text("1")
    print("429 Too Many Requests: usage limit reached, try again in 1s")
    sys.exit(1)
print("Done successfully")
sys.exit(0)
""",
        encoding="utf-8",
    )
    prompt_f = tmp_path / "p.md"
    prompt_f.write_text("Mock task", encoding="utf-8")
    q_path = tmp_path / "queue.json"
    q_path.write_text(
        json.dumps(
            {
                "version": 1,
                "tasks": [
                    {
                        "id": "M01",
                        "title": "Mock rate-limit recovery",
                        "prompt_file": str(prompt_f),
                        "verify_cmd": "",
                        "status": "pending",
                        "attempts": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # First cycle hits rate limit -> status becomes cooldown
    d1 = process_queue(
        q_path,
        cmd_template=f"{sys.executable} {mock_cli}",
        use_git=False,
        cooldown_schedule=(1,),
        max_cycles=1,
    )
    assert d1["tasks"][0]["status"] == "cooldown"
    assert d1["tasks"][0]["rate_limit_hits"] == 1

    # Simulate cooldown expiry and resume -> task completes
    d1["tasks"][0]["next_retry_at"] = 0
    q_path.write_text(json.dumps(d1), encoding="utf-8")
    d2 = process_queue(
        q_path,
        cmd_template=f"{sys.executable} {mock_cli}",
        use_git=False,
        max_cycles=1,
    )
    assert d2["tasks"][0]["status"] == "done"


def test_backend_api_endpoints() -> None:
    client = TestClient(app)
    r = client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert body["engine"]["n_actions"] == 245

    r_presets = client.get("/api/train/presets")
    assert r_presets.status_code == 200
    assert "colab_l4_18m" in r_presets.json()
    assert "rtx4060_18m" in r_presets.json()

    r_new = client.post("/api/sandbox/new", json={"seed": 11})
    assert r_new.status_code == 200
    sid = r_new.json()["session_id"]
    r_opt = client.post(f"/api/sandbox/{sid}/optimize-position?sims=64")
    assert r_opt.status_code == 200
    assert "best_odds" in r_opt.json()

    r_quiz = client.get("/api/quiz/tasks?limit=5")
    assert r_quiz.status_code == 200
    quiz_tasks = r_quiz.json()
    assert len(quiz_tasks) > 0
    # Verify a frozen 37.0.2 TavernBench quiz snapshot loads cleanly into Sandbox on 37.2.
    r_quiz_sb = client.post("/api/sandbox/new", json={"state_json": quiz_tasks[0]["state_json"]})
    assert r_quiz_sb.status_code == 200
    assert "session_id" in r_quiz_sb.json()

    r_eval = client.post("/api/train/eval-bench", json={"checkpoint_path": None, "max_tasks": 4, "combat_sims": 32})
    assert r_eval.status_code == 200
    ev = r_eval.json()
    assert ev["evaluated"] == 4
    assert ev["advisor_mode"] == "engine_lookahead"


def test_tavernbench_checkpoint_eval(tmp_path: Path) -> None:
    cfg = get_preset("smoke")
    layout = ObsLayout.from_engine()
    card_table = prepare_card_table(cache_path=tmp_path / "cards.pt", text_encoder="hash", text_dim=128)
    model = EntityTransformer(cfg.model, layout, card_table["static"], card_table["text_emb"])
    ckpt_path = tmp_path / "smoke_bench.pt"
    save_checkpoint(ckpt_path, model, iteration=1)

    with pytest.raises(FileNotFoundError):
        evaluate_checkpoint_on_bench(tmp_path / "does_not_exist.pt", max_tasks=4)

    summary = evaluate_checkpoint_on_bench(ckpt_path, max_tasks=12, combat_sims=32, device="cpu")
    assert summary["advisor_mode"] == "rl_hybrid"
    assert summary["evaluated"] == 12
    assert 0.0 <= summary["overall_accuracy"] <= 1.0
    assert summary["median_latency_ms"] >= 0.0
    assert "combat" in summary["by_category"]
    assert "positioning" in summary["by_category"]
    for cat_stats in summary["by_category"].values():
        assert cat_stats["n"] >= 1
        assert 0.0 <= cat_stats["accuracy"] <= 1.0
        assert cat_stats["median_latency_ms"] >= 0.0


def test_powerlog_tag_order_and_non_magnetic_enchantment(tmp_path: Path) -> None:
    log = tmp_path / "enum_order.log"
    log.write_text(
        "\n".join(
            [
                "D 19:01:00.001 GameState.DebugPrintPower() - CREATE_GAME",
                "D 19:01:00.002 GameState.DebugPrintPower() -     tag=TURN value=1",
                "D 19:01:00.002 GameState.DebugPrintPower() -     tag=BACON_AVAILABLE_RACES value=0,INVALID,MECH,NONE,BEAST",
                "D 19:01:00.003 GameState.DebugPrintPower() -     Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]",
                "D 19:01:00.004 GameState.DebugPrintPower() -         tag=LOCAL_PLAYER value=1",
                # Real Hearthstone GameTag enum order: HEALTH(45), ATK(47) before CARDTYPE(202)
                "D 19:01:00.020 GameState.DebugPrintPower() - FULL_ENTITY - Creating ID=20 CardID=BG20_100",
                "D 19:01:00.021 GameState.DebugPrintPower() -     tag=HEALTH value=5",
                "D 19:01:00.022 GameState.DebugPrintPower() -     tag=ATK value=4",
                "D 19:01:00.023 GameState.DebugPrintPower() -     tag=ZONE value=PLAY",
                "D 19:01:00.024 GameState.DebugPrintPower() -     tag=CONTROLLER value=1",
                "D 19:01:00.025 GameState.DebugPrintPower() -     tag=CARDTYPE value=MINION",
                # Ordinary permanent buff (Blood Gem), NOT magnetic
                "D 19:01:00.030 GameState.DebugPrintPower() - FULL_ENTITY - Creating ID=60 CardID=BG20_GEMe",
                "D 19:01:00.031 GameState.DebugPrintPower() -     tag=CARDTYPE value=ENCHANTMENT",
                "D 19:01:00.032 GameState.DebugPrintPower() -     tag=ZONE value=PLAY",
                "D 19:01:00.033 GameState.DebugPrintPower() -     tag=CONTROLLER value=1",
                "D 19:01:00.034 GameState.DebugPrintPower() -     tag=ATTACHED value=20",
                # Enter combat and apply temporary +10 ATK buff
                "D 19:01:10.000 GameState.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_COMBAT",
                "D 19:01:10.010 GameState.DebugPrintPower() - TAG_CHANGE Entity=20 tag=ATK value=14",
                "D 19:01:15.000 GameState.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE",
            ]
        ),
        encoding="utf-8",
    )
    matches = parse_power_log_file(log)
    assert len(matches) == 1
    assert matches[0].lobby_races == ["MECH", "BEAST"]
    combat_snap = matches[0].turns[-1]
    m20 = next(m for m in combat_snap.board if m.entity_id == 20)
    assert m20.atk == 14
    assert m20.permanent_atk == 4
    assert m20.permanent_hp == 5
    assert m20.magnetic_attachments == []


def test_coach_advisor_onnx_inference_and_gate_g2(tmp_path: Path) -> None:
    cfg = get_preset("smoke")
    layout = ObsLayout.from_engine()
    card_table = prepare_card_table(cache_path=tmp_path / "cards.pt", text_encoder="hash", text_dim=128)
    model = EntityTransformer(cfg.model, layout, card_table["static"], card_table["text_emb"])
    onnx_path = tmp_path / "smoke_coach.onnx"
    model.export_onnx(onnx_path)
    assert onnx_path.is_file()
    sidecar = onnx_path.with_suffix(".onnx.meta.json")
    assert sidecar.is_file()

    coach = CoachAdvisor(checkpoint_path=onnx_path)
    assert coach.has_model is True
    assert coach.checkpoint_meta["backend"] == "onnx_cpu"

    g = taverngym.Game(seed=17)
    rec = coach.recommend(g, seat=0, top_k=3, combat_sims=32)
    assert rec["mode"] == "rl_hybrid"
    assert len(rec["recommendations"]) >= 1
    assert rec["recommendations"][0]["source"] == "rl_onnx_cpu"

    # Evaluate ONNX directly on TavernBench
    ev = evaluate_checkpoint_on_bench(onnx_path, max_tasks=4, combat_sims=32)
    assert ev["advisor_mode"] == "rl_hybrid"
    assert ev["evaluated"] == 4

    # Gate G2 sidecar check: tampered or missing sidecar must raise RuntimeError
    bad_meta = json.loads(sidecar.read_text(encoding="utf-8"))
    bad_meta["contract"]["source_hash"] = "0000badhash0000"
    sidecar.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Gate G2"):
        CoachAdvisor(checkpoint_path=onnx_path)
    sidecar.unlink()
    with pytest.raises(RuntimeError, match="Gate G2"):
        CoachAdvisor(checkpoint_path=onnx_path)


def test_cross_patch_weight_transfer(tmp_path: Path) -> None:
    cfg = get_preset("smoke")
    layout = ObsLayout.from_engine()
    card_table = prepare_card_table(cache_path=tmp_path / "cards.pt", text_encoder="hash", text_dim=128)
    model = EntityTransformer(cfg.model, layout, card_table["static"], card_table["text_emb"])
    old_ckpt = tmp_path / "old_patch.pt"
    save_checkpoint(old_ckpt, model, iteration=5)

    # Simulate an older patch with different source_hash and fewer cards (shifted embedding table)
    payload = torch.load(old_ckpt, map_location="cpu", weights_only=False)
    payload["contract"]["source_hash"] = "oldpatch12345678"
    payload["contract"]["game_version"] = "36.0.0.000000"
    orig_emb = payload["model_state"]["card_enc.id_emb.weight"].clone()
    orig_ids = list(payload["card_ids"])
    # Swap index 1 and 2 in old patch and truncate last 10 rows
    swapped_emb = orig_emb[:-10].clone()
    swapped_emb[1] = orig_emb[2]
    swapped_emb[2] = orig_emb[1]
    swapped_ids = orig_ids[:-10]
    swapped_ids[1], swapped_ids[2] = orig_ids[2], orig_ids[1]
    payload["model_state"]["card_enc.id_emb.weight"] = swapped_emb
    payload["card_ids"] = swapped_ids
    torch.save(payload, old_ckpt)

    migrated_ckpt = tmp_path / "migrated.pt"
    report = transfer_checkpoint_weights(old_ckpt, migrated_ckpt, card_cache_path=tmp_path / "cards.pt")
    assert report["alignment_mode"] == "card_id"
    assert report["aligned_cards"] > 0
    assert report["new_cards"] >= 10

    loaded, _ = load_checkpoint(migrated_ckpt, device="cpu", strict_contract=True)
    # CardID alignment must restore index 1 & 2 to match orig_emb[1] & orig_emb[2]
    new_emb = loaded.state_dict()["card_enc.id_emb.weight"]
    assert torch.allclose(new_emb[1], orig_emb[1])
    assert torch.allclose(new_emb[2], orig_emb[2])


def test_colab_l4_preset_vram_and_kl_guard(tmp_path: Path) -> None:
    l4 = get_preset("colab_l4_18m")
    assert l4.text_encoder == "hash"
    assert l4.ppo.minibatch_size <= 1024
    assert l4.ppo.target_kl > 0

    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(tmp_path / "kl_guard")
    cfg.ppo.ppo_epochs = 4
    cfg.ppo.target_kl = 1e-9  # Force immediate KL early stop after first accum window
    trainer = PPOTrainer(cfg, card_cache_path=tmp_path / "cards.pt")
    res = trainer.train(max_iterations=1, resume=None)
    assert res["iterations_completed"] == 1
    assert res["total_steps"] > 0


def test_bc_warmstart_and_loop_guard(tmp_path: Path) -> None:
    from training.rl.bc_warmstart import run_bc_warmstart

    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(tmp_path / "bc_run")
    card_cache = tmp_path / "cards.pt"
    ckpt = tmp_path / "bc.pt"
    bc_res = run_bc_warmstart(
        cfg,
        out_ckpt=ckpt,
        card_cache_path=card_cache,
        n_games=2,
        record_seats=2,
        epochs=1,
        batch_size=32,
        eval_games=0,
    )
    assert bc_res["bc_samples"] > 0
    assert Path(bc_res["out_ckpt"]).is_file()

    # Resume PPO from BC checkpoint and verify mixed 6-RL/2-Bot + eval_avg_place logging
    cfg.ppo.eval_interval = 1
    cfg.ppo.eval_games = 2
    trainer = PPOTrainer(cfg, card_cache_path=card_cache)
    res = trainer.train(max_iterations=1, resume=ckpt)
    assert res["iterations_completed"] == 1
    assert "eval_avg_place" in res["last_metrics"]
    assert "loop_frac" in res["last_metrics"]
