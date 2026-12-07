"""Tests for Patch 37.2 Dedicated Evaluation Benchmark (bench_37_2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.config import get_preset
from training.models.checkpoint import save_checkpoint
from training.rl.ppo_trainer import PPOTrainer
from training.scripts.bench_37_2 import (
    compare_reports,
    generate_simulator_cases,
    ingest_curated_holdout_video_cases,
    score_benchmark,
)


def test_bench_37_2_rejects_non_eval_seeds():
    with pytest.raises(ValueError, match="base_seed"):
        generate_simulator_cases(n_hero=1, n_timewarp=0, n_opening=0, n_recruit=0, base_seed=1041)
    with pytest.raises(ValueError, match="base_seed"):
        generate_simulator_cases(n_hero=1, n_timewarp=0, n_opening=0, n_recruit=0, base_seed=946100)


def test_bench_37_2_enforces_video_train_exclusion(tmp_path: Path):
    train_dir = tmp_path / "train_annotations"
    train_dir.mkdir()
    (train_dir / "guo_compiled.jsonl").write_text(
        json.dumps({
            "split": "train",
            "recording_id": "rec-train-001",
            "match_id": "match-train-001",
            "source": "https://www.bilibili.com/video/BV1TRAIN001/",
        }) + "\n",
        encoding="utf-8",
    )

    leaked = tmp_path / "leaked.jsonl"
    leaked.write_text(
        json.dumps({
            "split": "holdout",
            "recording_id": "rec-train-001",
            "match_id": "other-match",
            "source": "https://www.bilibili.com/video/BV1OTHER/",
            "snapshot": {
                "phase": "hero_select",
                "turn": 1,
                "pending_choice": {
                    "type": "MULLIGAN",
                    "complete": True,
                    "count_min": 1,
                    "count_max": 1,
                    "options": [{"card_id": "BG37_HERO_301"}, {"card_id": "TB_BaconShop_HERO_34"}],
                },
            },
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leakage"):
        ingest_curated_holdout_video_cases([leaked], exclude_train_dir=train_dir, trials=2)

    clean = tmp_path / "clean_holdout.json"
    clean.write_text(
        json.dumps({
            "split": "holdout",
            "recording_id": "rec-holdout-999",
            "match_id": "match-holdout-999",
            "source": "https://www.bilibili.com/video/BV1HOLDOUT/",
            "player": "TestPro",
            "observed_pick": "BG37_HERO_301",
            "snapshot": {
                "phase": "hero_select",
                "turn": 1,
                "pending_choice": {
                    "type": "MULLIGAN",
                    "complete": True,
                    "count_min": 1,
                    "count_max": 1,
                    "options": [
                        {"card_id": "BG37_HERO_301"},
                        {"card_id": "TB_BaconShop_HERO_34"},
                    ],
                },
            },
        }),
        encoding="utf-8",
    )
    cases = ingest_curated_holdout_video_cases([clean], exclude_train_dir=train_dir, trials=2)
    assert len(cases) == 1
    assert cases[0]["category"] == "hero_select"
    assert cases[0]["split"] == "eval_37_2"
    assert cases[0]["human_action"] == cases[0]["allowed_actions"][0]


def test_bench_37_2_generate_score_and_compare_e2e(tmp_path: Path):
    cases = generate_simulator_cases(
        n_hero=1, n_timewarp=0, n_opening=1, n_recruit=0,
        trials=2, base_seed=996_000,
    )
    assert len(cases) == 2
    assert {c["category"] for c in cases} == {"hero_select", "recruit_opening"}
    bench_path = tmp_path / "bench_smoke.jsonl"
    bench_path.write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")

    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(tmp_path / "smoke_model")
    trainer = PPOTrainer(cfg, card_cache_path=tmp_path / "cards.pt")
    ckpt = tmp_path / "smoke.pt"
    save_checkpoint(ckpt, trainer.model, train_cfg=cfg, iteration=1, total_steps=10)

    rep_raw = score_benchmark(bench_path, ckpt, device="cpu", search_budget_ms=0)
    rep_search = score_benchmark(bench_path, ckpt, device="cpu", search_budget_ms=150)
    assert rep_raw["overall"]["n"] == 2
    assert rep_raw["safety"]["passed"] is True
    assert rep_search["safety"]["passed"] is True

    cmp = compare_reports(rep_raw, rep_search, bootstrap_iters=200)
    assert cmp["n_paired"] == 2
    assert "regret_delta_ci95" in cmp
    assert "acceptable_delta_ci95" in cmp
    assert set(cmp["by_category"]) == {"hero_select", "recruit_opening"}


def test_bench_37_2_youtube_url_canonicalization_and_no_regression_verdict():
    from training.scripts.bench_37_2 import _norm_source

    # Distinct YouTube videos must NOT collide; same video with different timestamps MUST match.
    assert _norm_source("https://www.youtube.com/watch?v=FaviTdnn5qE&t=3s") == "youtube:FaviTdnn5qE"
    assert _norm_source("https://youtu.be/FaviTdnn5qE?t=45") == "youtube:FaviTdnn5qE"
    assert _norm_source("https://www.youtube.com/watch?v=OTHERVIDEO1") != _norm_source("https://www.youtube.com/watch?v=FaviTdnn5qE")

    # Statistically significantly worse candidate (CI [+0.15, +0.25]) must fail no_regression.
    base_rep = {
        "model": "base.pt", "model_sha256": "a", "overall": {"n": 20, "acceptable_rate": 1.0, "mean_regret": 0.1},
        "by_category": {"recruit_fork": {"n": 20, "acceptable_rate": 1.0, "mean_regret": 0.1}},
        "safety": {"passed": True},
        "items": [{"id": f"i{k}", "regret": 0.1, "acceptable": 1} for k in range(20)],
    }
    worse_rep = {
        "model": "worse.pt", "model_sha256": "b", "overall": {"n": 20, "acceptable_rate": 0.8, "mean_regret": 0.3},
        "by_category": {"recruit_fork": {"n": 20, "acceptable_rate": 0.8, "mean_regret": 0.3}},
        "safety": {"passed": True},
        "items": [{"id": f"i{k}", "regret": 0.3, "acceptable": 1} for k in range(20)],
    }
    cmp_worse = compare_reports(base_rep, worse_rep, bootstrap_iters=300)
    assert cmp_worse["verdict"]["no_regression"] is False
