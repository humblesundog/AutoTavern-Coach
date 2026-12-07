"""Tests for sequential 64->256 paired evaluation gate, safety caps, and audit_replay transitions."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import taverngym
import torch

from training.config import ModelConfig
from training.data.card_features import prepare_card_table
from training.data.obs_parser import ObsLayout
from training.eval.arena import (
    CONFIRM_SEEDS,
    SCREEN_SEEDS,
    evaluate_gate,
    evaluate_head_to_head,
    evaluate_vs_bots,
    summarize_gate_verdict,
)
from training.models.entity_transformer import EntityTransformer
from training.scripts.audit_replay import audit_replay


class _StochasticTinyModel(EntityTransformer):
    """Real EntityTransformer that samples actions during unit tests so untrained weights don't deterministic-loop."""

    def act(self, features, cards, action_mask, deterministic=False):
        return super().act(features, cards, action_mask, deterministic=False)


def _tiny_model(tmp_path: Path) -> EntityTransformer:
    layout = ObsLayout.from_engine()
    table = prepare_card_table(cache_path=tmp_path / "cards.pt", text_encoder="none")
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, card_id_dim=16, dropout=0.0)
    model = _StochasticTinyModel(cfg=cfg, layout=layout, card_static=table["static"])
    model.eval()
    return model


def test_screen_and_confirm_seeds_are_disjoint():
    assert set(SCREEN_SEEDS.values()).isdisjoint(set(CONFIRM_SEEDS.values()))
    assert set(SCREEN_SEEDS.keys()) == {"standard", "heldout_pressure"}
    assert set(CONFIRM_SEEDS.keys()) == {"standard", "heldout_pressure", "mixed_pool"}


def test_step_safety_cap_prevents_hang_and_reports_stalled_games(tmp_path: Path):
    m1 = _tiny_model(tmp_path)
    m2 = _tiny_model(tmp_path)
    bots_res = evaluate_vs_bots(m1, n_games=2, seed=910_001, threads=1, max_loop_steps=2)
    assert bots_res["stalled_games"] > 0

    h2h_res = evaluate_head_to_head(
        m1, m2, n_games=1, seed=910_002, threads=1, coach_recruit_mask=True, max_loop_steps=2
    )
    assert h2h_res["stalled_games"] > 0
    assert h2h_res["valid_seed_pairs"] == 0


def test_evaluate_gate_screen_and_confirm_structure(tmp_path: Path):
    cand = _tiny_model(tmp_path)
    base = _tiny_model(tmp_path)
    pool = [_tiny_model(tmp_path)]

    screen = evaluate_gate(
        cand, base, stage="screen", n_games=1, threads=1, coach_recruit_mask=True
    )
    assert screen["stage"] == "screen"
    assert set(screen["arenas"].keys()) == {"standard", "heldout_pressure"}
    for rep in screen["arenas"].values():
        assert rep["seed_pairs"] == 1
        assert rep["valid_seed_pairs"] == 1
        assert rep["stalled_games"] == 0
        assert "top4_rate_delta" in rep
    assert screen["verdict"]["stage"] == "screen"
    assert screen["verdict"]["stalled_games"] == 0

    confirm = evaluate_gate(
        cand, base, stage="confirm", n_games=1, threads=1, coach_recruit_mask=True, pool_models=pool
    )
    assert confirm["stage"] == "confirm"
    assert set(confirm["arenas"].keys()) == {"standard", "heldout_pressure", "mixed_pool"}
    for rep in confirm["arenas"].values():
        assert rep["seed_pairs"] == 1
        assert rep["valid_seed_pairs"] == 1
        assert rep["stalled_games"] == 0
    assert confirm["verdict"]["stage"] == "confirm"
    assert isinstance(confirm["verdict"]["promoted"], bool)


def test_summarize_gate_verdict_promotion_rules():
    good_arenas = {
        "standard": {
            "seed_pairs": 256,
            "valid_seed_pairs": 256,
            "stalled_games": 0,
            "delta_place": 0.08,
            "delta_place_ci95": [-0.02, 0.18],
            "top4_rate_delta": -0.015,
        },
        "heldout_pressure": {
            "seed_pairs": 256,
            "valid_seed_pairs": 256,
            "stalled_games": 0,
            "delta_place": 0.21,
            "delta_place_ci95": [0.09, 0.33],
            "top4_rate_delta": 0.04,
        },
        "mixed_pool": {
            "seed_pairs": 256,
            "valid_seed_pairs": 256,
            "stalled_games": 0,
            "delta_place": 0.14,
            "delta_place_ci95": [0.03, 0.25],
            "top4_rate_delta": 0.03,
        },
    }
    v_ok = summarize_gate_verdict("confirm", good_arenas)
    assert v_ok["promoted"] is True
    assert v_ok["reasons"] == []

    # Reject if heldout_pressure delta < 0.15
    weak = {k: dict(v) for k, v in good_arenas.items()}
    weak["heldout_pressure"]["delta_place"] = 0.12
    v_weak = summarize_gate_verdict("confirm", weak)
    assert v_weak["promoted"] is False
    assert any("< 0.15" in r for r in v_weak["reasons"])

    # Reject if standard top4 drops > 3%
    drop = {k: dict(v) for k, v in good_arenas.items()}
    drop["standard"]["top4_rate_delta"] = -0.04
    v_drop = summarize_gate_verdict("confirm", drop)
    assert v_drop["promoted"] is False
    assert any("top4_rate_delta" in r for r in v_drop["reasons"])

    # Reject if stalled_games > 0
    stalled = {k: dict(v) for k, v in good_arenas.items()}
    stalled["mixed_pool"]["stalled_games"] = 1
    v_stalled = summarize_gate_verdict("confirm", stalled)
    assert v_stalled["promoted"] is False
    assert any("stalled_games" in r for r in v_stalled["reasons"])

    # Reject if required arena is missing
    missing_pool = {k: dict(v) for k, v in good_arenas.items() if k != "mixed_pool"}
    v_missing = summarize_gate_verdict("confirm", missing_pool)
    assert v_missing["promoted"] is False
    assert any("missing required arena: mixed_pool" in r for r in v_missing["reasons"])

    # Screen rejects confirmed regression
    screen_reg = {
        "standard": {
            "seed_pairs": 64,
            "valid_seed_pairs": 64,
            "stalled_games": 0,
            "delta_place": -0.25,
            "delta_place_ci95": [-0.40, -0.10],
        },
        "heldout_pressure": {
            "seed_pairs": 64,
            "valid_seed_pairs": 64,
            "stalled_games": 0,
            "delta_place": 0.10,
            "delta_place_ci95": [-0.05, 0.25],
        },
    }
    v_screen = summarize_gate_verdict("screen", screen_reg)
    assert v_screen["passed"] is False
    assert any("confirmed regression" in r for r in v_screen["reasons"])


def test_audit_replay_verify_transitions_smoke(tmp_path: Path):
    log_path = tmp_path / "mini_power.log"
    log_path.write_text(
        "\n".join([
            "D 01:00:00.0000000 GameState.DebugPrintPower() - CREATE_GAME",
            "D 01:00:00.0000001 GameState.DebugPrintPower() -     Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]",
            "D 01:00:00.0000002 GameState.DebugPrintPower() -     TAG_CHANGE Entity=GameEntity tag=TURN value=1",
            "D 01:00:00.0000003 GameState.DebugPrintPower() -     TAG_CHANGE Entity=Player1 tag=RESOURCES value=3",
        ]) + "\n",
        encoding="utf-8",
    )
    report = audit_replay(log_path, verify_transitions=True)
    assert report["gate_l1"]["evaluated"] is False
    assert report["gate_l1"]["passed"] is None
    assert report["gate_l1"]["illegal_recommendations"] == 0
    assert report["gate_l1"]["locked_hand_recommendations"] == 0
    assert report["gate_l1"]["empty_shop_refresh_recommendations"] == 0
    assert report["transition_verification"] is not None
    assert report["transition_verification"]["checked"] == 0


def test_deepseek_video_annotate_helpers(tmp_path: Path):
    import json
    from scripts.deepseek_video_annotate import _find_frame, _normalize_draft_phases

    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "frame_000120000.jpg").write_bytes(b"fake")
    # Must NOT match substring 20000 inside 000120000
    assert _find_frame(frames, 20000) is None
    assert _find_frame(frames, 120000) == frames / "frame_000120000.jpg"

    draft = tmp_path / "draft.jsonl"
    draft.write_text(
        json.dumps({"match_id": "m1", "before_ms": 1000, "after_ms": 2000, "before": {"phase": "combat"}, "missing": []}) + "\n",
        encoding="utf-8",
    )
    assert _normalize_draft_phases(draft) is True
    cleaned = json.loads(draft.read_text(encoding="utf-8").strip())
    assert cleaned["before"]["phase"] == "recruit"
    assert "non_decision_phase:combat" in cleaned["missing"]


def test_build_calibration_recency_weighting(tmp_path: Path):
    import json
    from training.rl.pressure import build_calibration_from_sources

    vid = tmp_path / "train_curves.jsonl"
    # 3 old matches (Dec 1) upgrade to tier 4 on turn 8; 3 brand-new matches (Dec 8) upgrade on turn 6
    rows = []
    for i in range(3):
        rows.append({"split": "train", "recording_id": f"old_{i}", "pubdate": "2026-12-01 12:00", "turn": 8, "tier_before": 4})
    for i in range(3):
        rows.append({"split": "train", "recording_id": f"new_{i}", "pubdate": "2026-12-08 12:00", "turn": 6, "tier_before": 4})
    vid.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    unweighted = build_calibration_from_sources(video_jsonl_paths=[vid], min_matches_per_tier=3, recency_half_life_days=0.0)
    weighted = build_calibration_from_sources(video_jsonl_paths=[vid], min_matches_per_tier=3, recency_half_life_days=2.0)
    assert unweighted["tiers"]["economy"]["4"] == 7
    assert weighted["tiers"]["economy"]["4"] == 6
    assert weighted["provenance"]["recency_half_life_days"] == 2.0
    assert weighted["provenance"]["latest_pubdate"] == "2026-12-08 12:00"
