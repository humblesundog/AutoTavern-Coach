"""Tests for paper-aligned PPO batch accumulation, KL release, high-MMR calibration, and search rerank."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import taverngym
import torch

from training.coach.advisor import CoachAdvisor, analyze_snapshot_state
from training.config import get_preset
from training.data.obs_parser import ObsLayout
from training.models.checkpoint import save_checkpoint
from training.rl.ppo_trainer import PPOTrainer
from training.rl.pressure import build_calibration_from_sources, fast_pressure_action, load_opponent_calibration


def test_paper_stage_presets_match_paper_hyperparameters():
    for name in ("rtx4060_paper_stage", "colab_l4_paper_stage"):
        cfg = get_preset(name)
        p = cfg.ppo
        assert p.complete_episode_batches is True
        assert p.target_batch_steps >= 65536
        assert p.opponent_mix == "mixed_strong"
        assert p.controlled_seats == 8
        assert p.gamma == pytest.approx(1.0)
        assert p.gae_lambda == pytest.approx(0.995)
        assert p.ppo_epochs == 1
        assert p.minibatch_size * p.grad_accum_steps == 8192
        assert p.lr == pytest.approx(6e-6)
        assert p.min_lr == pytest.approx(5e-6)
        assert p.placement_coef == pytest.approx(0.1)
        assert p.ent_coef == pytest.approx(0.002)
        assert p.vf_coef == pytest.approx(0.5)
        assert p.kl_anchor_coef == pytest.approx(0.1)
        assert p.kl_anchor_steps > 0
        assert p.update_best_from_eval is False


def test_target_batch_steps_multi_cohort_and_kl_release(tmp_path):
    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(tmp_path / "seed_ckpt")
    anchor_trainer = PPOTrainer(cfg, card_cache_path=tmp_path / "cards.pt")
    anchor_path = tmp_path / "anchor.pt"
    save_checkpoint(anchor_path, anchor_trainer.model, train_cfg=cfg, iteration=0, total_steps=0)

    def make_trainer(run_name: str) -> PPOTrainer:
        c = get_preset("smoke")
        c.device = "cpu"
        c.ppo.run_dir = str(tmp_path / run_name)
        c.ppo.n_games = 1
        c.ppo.threads = 2
        c.ppo.controlled_seats = 8
        c.ppo.learner_seats = 2
        c.ppo.rollout_steps = 2048
        c.ppo.complete_episode_batches = True
        c.ppo.target_batch_steps = 400
        c.ppo.opponent_mix = "mixed_strong"
        c.ppo.gamma = 1.0
        c.ppo.gae_lambda = 0.995
        c.ppo.ppo_epochs = 1
        c.ppo.kl_anchor_coef = 0.1
        c.ppo.kl_anchor_steps = 300
        c.ppo.total_iterations = 2
        c.ppo.eval_interval = 0
        c.ppo.save_interval = 1
        c.ppo.snapshot_interval = 1
        return PPOTrainer(c, card_cache_path=tmp_path / "cards.pt", kl_anchor_ckpt=anchor_path)

    full = make_trainer("full")
    records = []
    full.on_metric = records.append
    summary = full.train(resume=None)
    assert len(records) == 2
    assert records[0]["cohorts_collected"] >= 1
    assert records[0]["n_samples"] >= 400
    assert records[0]["orphan_terminals"] == 0
    assert records[0]["truncated_episodes"] == 0
    assert records[0]["effective_kl_coef"] == pytest.approx(0.1)
    assert records[1]["effective_kl_coef"] == pytest.approx(0.0)
    assert summary["total_steps"] >= 800

    # Verify interrupted resume matches uninterrupted run identically (including per-iter latest.pt)
    res_stage = make_trainer("resumed")
    res_stage.cfg.ppo.save_interval = 5
    res_stage.train(max_iterations=1, resume=None)
    assert (tmp_path / "resumed" / "checkpoints" / "latest.pt").is_file()
    resumed = make_trainer("resumed")
    resumed.cfg.ppo.save_interval = 5
    res_summary = resumed.train(resume="auto")
    assert res_summary["total_steps"] == summary["total_steps"]
    for k, tensor in resumed.model.state_dict().items():
        torch.testing.assert_close(tensor, full.model.state_dict()[k], rtol=0, atol=0)


def test_calibration_excludes_holdout_and_fast_pressure_is_legal(tmp_path):
    video = tmp_path / "video.jsonl"
    rows = [
        # Holdout rows with extreme fake turn=19 must be ignored
        {"split": "holdout", "kind": "upgrade", "turn": 19, "tier_before": 1, "tier_after": 2},
        {"split": "holdout", "kind": "upgrade", "turn": 19, "tier_before": 1, "tier_after": 2},
        {"split": "holdout", "kind": "upgrade", "turn": 19, "tier_before": 1, "tier_after": 2},
        # Train rows calibrate tier 2 around turn 2-3 and tier 3 around turn 4-6
        {"split": "train", "kind": "upgrade", "turn": 2, "tier_before": 1, "tier_after": 2},
        {"split": "train", "kind": "upgrade", "turn": 2, "tier_before": 1, "tier_after": 2},
        {"split": "train", "kind": "upgrade", "turn": 3, "tier_before": 1, "tier_after": 2},
        {"split": "train", "kind": "upgrade", "turn": 4, "tier_before": 2, "tier_after": 3},
        {"split": "train", "kind": "upgrade", "turn": 5, "tier_before": 2, "tier_after": 3},
        {"split": "train", "kind": "upgrade", "turn": 6, "tier_before": 2, "tier_after": 3},
    ]
    video.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    opp_lib = tmp_path / "opps.jsonl"
    opp_rows = [
        {"turn": 7, "observed_turn": 7, "observation_source": "combat_log", "tier": 4, "board": [{"atk": 12, "hp": 14}]},
        {"turn": 7, "observed_turn": 4, "observation_source": "combat_log", "tier": 6, "board": [{"atk": 99, "hp": 99}]},  # stale, ignored
    ]
    opp_lib.write_text("\n".join(json.dumps(r) for r in opp_rows) + "\n", encoding="utf-8")

    out_path = tmp_path / "cal.json"
    summary = build_calibration_from_sources([video], [opp_lib], out_path)
    assert summary["provenance"]["video_train_rows_used"] == 6
    assert summary["provenance"]["video_non_train_rows_skipped"] == 3
    assert summary["provenance"]["opponent_combat_rows_used"] == 1
    loaded = load_opponent_calibration(out_path)
    assert loaded["scaling"][2] <= loaded["economy"][2] <= loaded["tempo"][2] <= 3
    assert loaded["scaling"][3] <= loaded["economy"][3] <= loaded["tempo"][3] <= 6

    # Independent match deduplication & min_matches_per_tier gate
    dedup_vid = tmp_path / "dedup_video.jsonl"
    dedup_rows = [
        # Same recording_id staying at tier 4 on turns 6, 7, 8, 9 must count as ONE match (min turn=6)
        {"split": "train", "recording_id": "m1", "turn": 6, "tier_before": 4},
        {"split": "train", "recording_id": "m1", "turn": 7, "tier_before": 4},
        {"split": "train", "recording_id": "m1", "turn": 8, "tier_before": 4},
        {"split": "train", "recording_id": "m1", "turn": 9, "tier_before": 4},
        {"split": "train", "recording_id": "m2", "turn": 7, "tier_before": 4},
    ]
    dedup_vid.write_text("\n".join(json.dumps(r) for r in dedup_rows) + "\n", encoding="utf-8")
    dedup_summary = build_calibration_from_sources([dedup_vid], [], min_matches_per_tier=3)
    assert dedup_summary["independent_matches_per_tier"]["4"] == 2
    assert dedup_summary["tier_sample_counts"]["4"] == 2
    assert dedup_summary["calibrated_tiers"]["4"] is False  # falls back safely when < min_matches_per_tier

    # Smoke fast_pressure_action directly on a live BatchEnv observation
    layout = ObsLayout.from_engine()
    env = taverngym.BatchEnv(n_games=2, seed=77, controlled=(0,), threads=2)
    for _ in range(40):
        obs = env.observe()
        acts = obs["action_mask"].argmax(axis=1)
        for s in np.flatnonzero(obs["ready"]):
            a = fast_pressure_action(obs["features"][s], obs["action_mask"][s], layout, "economy", tiers=loaded)
            if a is not None:
                assert obs["action_mask"][s, a], f"fast_pressure_action picked illegal action {a}"
                acts[s] = a
        env.step(acts)


def test_search_rerank_hero_select_and_timewarp_preserves_legality(tmp_path):
    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(tmp_path / "smoke_adv")
    trainer = PPOTrainer(cfg, card_cache_path=tmp_path / "cards.pt")
    ckpt_path = tmp_path / "smoke.pt"
    save_checkpoint(ckpt_path, trainer.model, train_cfg=cfg, iteration=1, total_steps=10)
    advisor = CoachAdvisor(ckpt_path, device="cpu")

    hero_snap = {
        "turn": 1,
        "phase": "hero_select",
        "pending_choice": {
            "type": "MULLIGAN",
            "complete": True,
            "count_min": 1,
            "count_max": 1,
            "options": [
                {"card_id": "BG37_HERO_301"},
                {"card_id": "BG34_HERO_000"},
                {"card_id": "BG32_HERO_002"},
                {"card_id": "TB_BaconShop_HERO_34"},
            ],
        },
    }
    res_hero = analyze_snapshot_state(advisor, hero_snap, search_budget_ms=500)
    adv_hero = res_hero["advice"]
    assert adv_hero.get("search_used") is True
    assert len(adv_hero["recommendations"]) == 4
    assert "search_expected_placement" in adv_hero["recommendations"][0]

    tw_snap = {
        "phase": "timewarp",
        "turn": 6,
        "tier": 3,
        "gold": 0,
        "chronum": 2,
        "recruit_gold": 9,
        "pending_choice": {
            "type": "GENERAL",
            "source": "BG34_BlackMarket",
            "complete": True,
            "count_min": 1,
            "count_max": 1,
            "options": [
                {"card_id": "BG37_HeroPowerSpell_003"},
                {"card_id": "BG37_Giant_806"},
                {"card_id": "BG34_Treasure_609"},
                {"card_id": "BG37_Giant_522"},
            ],
        },
    }
    res_tw = analyze_snapshot_state(advisor, tw_snap, search_budget_ms=500)
    adv_tw = res_tw["advice"]
    assert adv_tw.get("search_used") is True
    layout = ObsLayout.from_engine()
    allowed_tw = set(range(layout.a_choose, layout.a_choose + 4))
    assert all(r["action"] in allowed_tw for r in adv_tw["recommendations"])


def test_deepseek_dry_run_ppo_paper_audit():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "scripts/deepseek_t04_review.py"), "ppo-paper-audit", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["job"] == "ppo-paper-audit"
    assert data["input_bytes"] < 160_000

    # Must refuse secret files like .env via --extra
    blocked = subprocess.run(
        [sys.executable, str(root / "scripts/deepseek_t04_review.py"), "ppo-paper-audit", "--extra", ".env", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert blocked.returncode != 0
    assert "sensitive" in blocked.stderr.lower()


def test_deepseek_video_matcher_and_row_builder():
    from scripts.deepseek_video_annotate import CatalogMatcher, vision_to_annotation_row

    matcher = CatalogMatcher()
    # Exact match for Hero Eternus & common Timewarp OCR misread ("覆水难收" -> "时空扭曲")
    assert matcher.resolve("伊特努丝", ("hero",)) == "BG37_HERO_301"
    tw_id = matcher.resolve("覆水难收的智慧之球", ("minion", "tavern_spell", "spell"))
    assert tw_id == "BG37_Giant_887"
    assert matcher.resolve("完全不存在的虚构卡牌XYZ", ("minion",)) is None

    row = vision_to_annotation_row(
        {"match_id": "m1", "turn": 1, "kind": "hero_select", "before_ms": 1000, "after_ms": 5000},
        {
            "turn": 1,
            "phase": "hero_select",
            "before": {
                "tier": 1,
                "gold": 3,
                "pending_options": [
                    {"name_zh": "伊特努丝"},
                    {"name_zh": "不存在的英雄"},
                ],
            },
            "after": {},
            "decision": {"kind": "hero_select", "slot": 0, "card_name_zh": "伊特努丝"},
            "adjacent_action": True,
            "missing": ["lobby_races"],
        },
        matcher,
        source="local.mp4",
        recording_id="rec-1",
        patch="37.2",
        split="train",
    )
    assert row["before"]["pending_choice"]["options"] == [{"card_id": "BG37_HERO_301"}]
    assert row["decision"]["card_id"] == "BG37_HERO_301"
    assert "lobby_races" in row["missing"]
    assert any("unmatched" in m for m in row["missing"])


def test_seed_pool_multi_snapshot_pfsp_observability_and_resume(tmp_path):
    """Verify --seed-pool pinned heterogeneous opponents, multi-seat distinct PFSP sampling, and exact resume."""
    cards = tmp_path / "cards.pt"
    seed_paths: list[str] = []
    for idx in range(3):
        c_seed = get_preset("smoke")
        c_seed.device = "cpu"
        c_seed.ppo.seed = 100 + idx
        c_seed.ppo.run_dir = str(tmp_path / f"seed_src_{idx}")
        t_seed = PPOTrainer(c_seed, card_cache_path=cards)
        p_out = tmp_path / f"seed_{idx}.pt"
        save_checkpoint(p_out, t_seed.model, train_cfg=c_seed, iteration=idx + 1, total_steps=(idx + 1) * 100)
        seed_paths.append(str(p_out))

    def make_trainer(run_name: str, extra_seeds: list[str]) -> PPOTrainer:
        c = get_preset("smoke")
        c.device = "cpu"
        c.ppo.run_dir = str(tmp_path / run_name)
        c.ppo.n_games = 1
        c.ppo.threads = 2
        c.ppo.controlled_seats = 8
        c.ppo.learner_seats = 2
        c.ppo.rollout_steps = 2048
        c.ppo.complete_episode_batches = True
        c.ppo.target_batch_steps = 300
        c.ppo.opponent_mix = "mixed_strong"
        c.ppo.gamma = 1.0
        c.ppo.gae_lambda = 0.995
        c.ppo.ppo_epochs = 1
        c.ppo.kl_anchor_coef = 0.0
        c.ppo.total_iterations = 2
        c.ppo.eval_interval = 0
        c.ppo.save_interval = 1
        c.ppo.snapshot_interval = 1
        c.ppo.max_pool_size = 4
        c.ppo.seed_pool = list(extra_seeds)
        return PPOTrainer(c, card_cache_path=cards, kl_anchor_ckpt=seed_paths[0])

    # Include duplicate seed_paths[0] to verify SHA-256 deduplication in PFSPPool
    full = make_trainer("full_hetero", [seed_paths[0], seed_paths[1], seed_paths[2], seed_paths[0]])
    records: list[dict] = []
    full.on_metric = records.append
    summary = full.train(resume=None)
    assert len(records) == 2

    # Pinned seeds must survive eviction even when max_pool_size=4 and new self-play snapshots arrive
    pinned_snaps = [s for s in full.league.snapshots if s.pinned]
    assert len(pinned_snaps) == 3

    # Multi-seat PFSP must sample 2 distinct opponents per cohort when pool has >= 2 snapshots
    for rec in records:
        assert rec["pfsp_pool_size"] >= 4
        sampled = rec["pfsp_opponents_sampled"]
        assert len(sampled) >= 2
        assert all(entry["sha256"] and entry["draws"] >= 1 and entry["games"] >= 1 for entry in sampled)
        opp_parts = rec["opponent_id"].removeprefix("mixed_strong:").split(",")
        assert len(opp_parts) == 2
        assert opp_parts[0] != opp_parts[1]
    assert sum(s.games_played for s in full.league.snapshots) >= 2

    # Exact interrupted resume determinism with seed_pool
    stage = make_trainer("resumed_hetero", [seed_paths[0], seed_paths[1], seed_paths[2], seed_paths[0]])
    stage.train(max_iterations=1, resume=None)
    resumed = make_trainer("resumed_hetero", [seed_paths[0], seed_paths[1], seed_paths[2], seed_paths[0]])
    res_summary = resumed.train(resume="auto")
    assert res_summary["total_steps"] == summary["total_steps"]
    for k, tensor in resumed.model.state_dict().items():
        torch.testing.assert_close(tensor, full.model.state_dict()[k], rtol=0, atol=0)

    # Guard: resuming with a different seed_pool path list must fail fast
    bad = make_trainer("resumed_hetero", [seed_paths[0], seed_paths[1]])
    with pytest.raises(RuntimeError, match="seed_pool"):
        bad.resume_if_available("auto")

    # Guard: resuming with tampered bytes at the SAME seed_pool path must fail digest check
    orig_bytes = Path(seed_paths[2]).read_bytes()
    try:
        Path(seed_paths[2]).write_bytes(Path(seed_paths[1]).read_bytes())
        tampered = make_trainer("resumed_hetero", [seed_paths[0], seed_paths[1], seed_paths[2], seed_paths[0]])
        with pytest.raises(RuntimeError, match="original seed_pool"):
            tampered.resume_if_available("auto")
    finally:
        Path(seed_paths[2]).write_bytes(orig_bytes)

    # Guard: max_size=1 with 0 pinned seeds must respect max_size=1
    from training.rl.league import PFSPPool

    tiny = PFSPPool(max_size=1)
    lin = torch.nn.Linear(1, 1, bias=False)
    tiny.add_snapshot(lin, 0)
    tiny.add_snapshot(lin, 1)
    assert len(tiny.snapshots) == 1


def test_champion_weighted_health_conditioned_calibration_and_modal_normalizer(tmp_path):
    """Verify champion weighting, leakage guards, unbiased health-conditioned curves, and modal extraction."""
    from scripts.deepseek_video_annotate import CatalogMatcher
    from scripts.extract_modal_choices_37_2 import build_modal_atlas, normalize_modal_record
    from training.rl.pressure import _target_upgrade_turn, assign_deterministic_split

    # Find one deterministic-holdout BVID dynamically to prove BV* hash holdout is never calibrated
    det_holdout_bvid = next(
        f"BV1detHoldout{i:03d}"
        for i in range(200)
        if assign_deterministic_split(f"BV1detHoldout{i:03d}") == "holdout"
    )

    vid = tmp_path / "champ_health.jsonl"
    rows = [
        # Permanent holdout BVID (including -m1 match_id suffix) & deterministic-holdout BVID must be skipped
        {"split": "train", "match_id": "BV1BekYz7EXC-m1", "turn": 19, "tier_before": 4, "health": 30},
        {"split": "train", "bvid": det_holdout_bvid, "turn": 19, "tier_before": 4, "health": 30},
        # 3 high_mmr matches that genuinely FIRST reached tier 4 while low HP (turn 8)
        {"split": "train", "recording_id": "r1", "roster_tier": "high_mmr", "turn": 8, "tier_before": 4, "health": 10, "armor": 2, "board_total_stats": 80},
        {"split": "train", "recording_id": "r2", "roster_tier": "high_mmr", "turn": 8, "tier_before": 4, "health": 12, "armor": 0, "board_total_stats": 90},
        {"split": "train", "recording_id": "r3", "roster_tier": "high_mmr", "turn": 8, "tier_before": 4, "health": 14, "armor": 0, "board_total_stats": 100},
        # 3 champion matches upgrading to tier 4 at turn 6 while healthy; c1 later drops to low HP on turn 9
        # while still tier 4 -> MUST NOT contaminate low_hp bucket!
        {"split": "train", "recording_id": "c1", "roster_tier": "champion", "turn": 6, "tier_before": 4, "health": 26, "armor": 5, "board_total_stats": 50},
        {"split": "train", "recording_id": "c1", "roster_tier": "champion", "turn": 9, "tier_before": 4, "health": 8, "armor": 0, "board_total_stats": 120},
        {"split": "train", "recording_id": "c2", "roster_tier": "champion", "turn": 6, "tier_before": 4, "health": 28, "armor": 4, "board_total_stats": 60},
        {"split": "train", "recording_id": "c3", "roster_tier": "champion", "turn": 6, "tier_before": 4, "health": 30, "armor": 0, "board_total_stats": 70},
    ]
    vid.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_path = tmp_path / "cal_h.json"
    summary = build_calibration_from_sources([vid], [], out_path, min_matches_per_tier=3, champion_weight=2.0)
    assert summary["provenance"]["video_non_train_rows_skipped"] == 2
    assert summary["provenance"]["champion_rows_used"] == 4
    assert summary["tiers"]["economy"]["4"] == 6  # champion 2x weight shifts weighted median to turn 6
    assert summary["tiers_by_health"]["healthy"]["4"] == 6
    assert summary["tiers_by_health"]["low_hp"]["4"] == 8
    # Same-match survivorship guard: c1@T9 low_hp must NOT inflate low_hp match count above 3
    assert summary["health_match_counts"]["healthy"]["4"] == 3
    assert summary["health_match_counts"]["low_hp"]["4"] == 3
    assert summary["turn_board_stats_quantiles"]["6"]["p50"] == pytest.approx(60.0)
    assert summary["turn_board_stats_quantiles"]["8"]["p90"] >= 90.0

    with pytest.raises(ValueError, match="champion_weight"):
        build_calibration_from_sources([vid], [], champion_weight=0.5)

    loaded = load_opponent_calibration(out_path)
    assert loaded["healthy"][4] == 6
    assert loaded["low_hp"][4] == 8
    assert _target_upgrade_turn("economy", 4, health=12, tiers=loaded) == 8
    assert _target_upgrade_turn("economy", 4, health=25, tiers=loaded) == 6

    # Deterministic bvid holdout split guard (including -m1 suffix)
    assert assign_deterministic_split("BV1BekYz7EXC-m1") == "holdout"
    assert assign_deterministic_split("BV1kZCczeEjG") == "holdout"
    assert assign_deterministic_split("BV1test123456") == assign_deterministic_split("BV1test123456")

    # Modal choice normalizer: accept true hero_select, reject bool chosen_slot, align slot on deduped raw_opts,
    # recover misclassified minion discover, and keep rejected frames rejected
    matcher = CatalogMatcher()
    good_hero = normalize_modal_record(
        {"bvid": "BV1sampleAAA", "roster_tier": "champion", "before_ms": 12000, "after_ms": 18000},
        {
            "is_true_modal": True,
            "modal_kind": "hero_select",
            "options_zh": ["伊特努丝", "伊特努丝", "钩牙船长"],
            "chosen_zh": None,
            "chosen_slot": 2,  # raw_opts[2] == 钩牙船长 (must NOT fail or misalign after dedup)
            "reject_reason": None,
        },
        matcher,
    )
    assert good_hero["status"] == "verified_choice"
    assert good_hero["chosen_zh"] == "钩牙船长"
    assert good_hero["chosen_card_id"] != "BG37_HERO_301"

    bool_slot_hero = normalize_modal_record(
        {"bvid": "BV1sampleAAB", "roster_tier": "champion", "before_ms": 12000, "after_ms": 18000},
        {
            "is_true_modal": True,
            "modal_kind": "hero_select",
            "options_zh": ["伊特努丝", "钩牙船长"],
            "chosen_zh": None,
            "chosen_slot": False,  # bool must NOT be treated as int 0
            "reject_reason": None,
        },
        matcher,
    )
    assert bool_slot_hero["status"] == "verified_options_only"
    assert bool_slot_hero["chosen_card_id"] is None

    recovered_disc = normalize_modal_record(
        {"bvid": "BV1sampleAAC", "roster_tier": "champion", "before_ms": 90000, "after_ms": 95000},
        {
            "is_true_modal": True,
            "modal_kind": "hero_select",
            "options_zh": ["自动装配机", "古墓捣蛋鬼"],
            "chosen_zh": "自动装配机",
            "chosen_slot": 0,
            "reject_reason": None,
        },
        matcher,
    )
    assert recovered_disc["modal_kind"] == "discover"
    assert recovered_disc["status"] == "verified_choice"

    false_pos = normalize_modal_record(
        {"bvid": "BV1sampleAAA", "roster_tier": "champion", "before_ms": 52000, "after_ms": 56000},
        {
            "is_true_modal": False,
            "modal_kind": "hero_select",
            "options_zh": ["自动装配机", "古墓捣蛋鬼"],
            "chosen_zh": None,
            "reject_reason": "opponent_hover",
        },
        matcher,
    )
    assert false_pos["status"] == "rejected"
    assert false_pos["modal_kind"] == "hero_select"  # must NOT recover rejected frame into discover

    atlas = build_modal_atlas([good_hero, bool_slot_hero, recovered_disc, false_pos], model_path=None)
    assert atlas["status_counts"]["verified_choice"] == 2
    assert atlas["status_counts"]["verified_options_only"] == 1
    assert atlas["status_counts"]["rejected"] == 1
    # pick_rate denominator must use offered_with_choice (excluding bool_slot_hero verified_options_only!)
    hero_rows = {r["name_zh"]: r for r in atlas["pick_rates"]["hero_select"]}
    assert hero_rows["钩牙船长"]["offered_total"] == 2
    assert hero_rows["钩牙船长"]["offered_with_choice"] == 1
    assert hero_rows["钩牙船长"]["picked"] == 1
    assert hero_rows["钩牙船长"]["pick_rate"] == pytest.approx(1.0)
    assert hero_rows["伊特努丝"]["offered_with_choice"] == 1
    assert hero_rows["伊特努丝"]["pick_rate"] == pytest.approx(0.0)





