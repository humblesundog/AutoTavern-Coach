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
from training.data.powerlog_parser import parse_power_log_file
from training.eval.arena import evaluate_vs_bots
from training.models.checkpoint import load_checkpoint, save_checkpoint
from training.models.entity_transformer import EntityTransformer
from training.rl.distill import distill_policy
from training.rl.ppo_trainer import PPOTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_LOG = REPO_ROOT / "training" / "data" / "sample_power.log"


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
    assert len(r_quiz.json()) > 0
