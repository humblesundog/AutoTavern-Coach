import json

import pytest
import taverngym

from training.scripts.search_warmstart import _read_demonstrations
from training.scripts.video_decisions import (
    compile_video, draft_annotations, observation, prioritize_windows, read_rows, review_annotations,
)


def test_compile_video_infers_a_hero_pick_and_keeps_incomplete_samples_out_of_training(tmp_path):
    heroes = ["BG37_HERO_300", "BG37_HERO_301"]
    before = {
        "phase": "hero_select", "turn": 1,
        "lobby_races": ["DRAGON", "BEAST", "MURLOC", "UNDEAD", "QUILBOAR"],
        "pending_choice": {"type": "MULLIGAN", "complete": True, "count_min": 1,
                           "count_max": 1, "options": [{"card_id": hero} for hero in heroes]},
    }
    record = {"source": "local-test.mp4", "match_id": "m1", "patch": "37.2", "split": "train",
              "before_ms": 500, "after_ms": 800, "before": before,
              "after": {"phase": "recruit", "hero_card_id": heroes[1]}}
    incomplete = {**record, "match_id": "m2", "before": {**before, "lobby_races": before["lobby_races"][:-1]}}
    holdout = {**record, "source": "other-session.mp4", "match_id": "m3", "split": "holdout"}
    validation = {**record, "source": "validation-session.mp4", "match_id": "m4", "split": "validation"}
    source, compiled = tmp_path / "annotations.jsonl", tmp_path / "compiled.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in (record, incomplete, holdout, validation)), encoding="utf-8")

    assert compile_video(source, compiled, "37.2") == {"verified": 3, "incomplete": 1}
    rows = [row for _, row in read_rows(compiled)]
    assert rows[0]["observed_action"] == dict(taverngym.layout())["A_CHOOSE"] + 1
    assert len(rows[0]["compared_actions"]) == 2
    assert rows[1]["decision"] == {"kind": "choose", "card_id": heroes[1]}
    assert rows[1]["missing"] == ["all_five_lobby_races"]
    assert "state" not in rows[1]
    assert [row["match_id"] for row, _ in _read_demonstrations(compiled)] == ["m1"]
    review = review_annotations(compiled)
    assert review["totals"] == {"training_eligible": 1, "incomplete": 1, "evaluation_only": 2}
    assert review["missing_counts"] == {"all_five_lobby_races": 1}

    duplicate = {**holdout, "match_id": "m1", "before_ms": 600}
    with source.open("a", encoding="utf-8") as file:
        file.write("\n" + json.dumps(duplicate))
    with pytest.raises(ValueError, match="same split"):
        compile_video(source, tmp_path / "rejected.jsonl", "37.2")


def test_discover_infers_choice_only_from_adjacent_single_card_gain():
    card = {"card_id": "BG28_300"}
    before = {"phase": "recruit", "turn": 1, "hand": [],
              "pending_choice": {"complete": True, "options": [card]}}
    after = {"phase": "recruit", "turn": 1, "hand": [card]}
    assert observation(before, after) is None
    assert observation(before, {**after, "adjacent_action": True}) == {"kind": "choose", **card}
    assert observation(before, {**after, "adjacent_action": True, "hand": [card, card]}) is None


def test_purchase_inference_requires_an_unambiguous_removed_shop_slot():
    card = {"card_id": "BG28_300"}
    before = {"phase": "recruit", "turn": 1, "gold": 3, "hand": [], "shop": [card]}
    after = {**before, "adjacent_action": True, "gold": 0, "hand": [card], "shop": []}
    assert observation(before, after) == {"kind": "buy", "slot": 0, **card}
    assert observation({**before, "shop": [card, card]}, {**after, "shop": [card]}) is None


def test_priority_keeps_economy_special_decisions_and_only_one_combo_loop():
    def window(kind, turn, timestamp, **extra):
        return {"kind": kind, "turn": turn, "match_id": "m1", "before_ms": timestamp, **extra}

    windows = [window("buy", 1, 110, tier_before=1), window("refresh", 1, 100, tier_before=1),
               window("upgrade", 2, 200, tier_before=1, tier_after=2),
               window("timewarp", 6, 600), window("timewarp", 9, 900),
               window("hero_power_timing", 3, 310), window("final_adjustment", 15, 1540),
               window("combo_start", 13, 1300), window("combo_loop", 13, 1310),
               window("combo_loop", 13, 1320, representative=True), window("combo_exit", 13, 1340),
               window("buy", 13, 1330, combo_active=True)]
    times = [row["before_ms"] for row in prioritize_windows(windows)]
    assert times == [110, 200, 310, 600, 900, 1300, 1320, 1340, 1540]
    assert [row["before_ms"] for row in prioritize_windows(windows, max_per_match=2)] == [600, 900]


def test_priority_extends_development_to_first_tier_five():
    def window(match_id, kind, turn, timestamp, before, after=None):
        return {"kind": kind, "turn": turn, "match_id": match_id, "before_ms": timestamp,
                "before": {"tier": before}, "after": {"tier": after}}

    windows = [
        window("slow", "buy", 11, 1140, 5),
        window("slow", "buy", 6, 620, 3),
        window("slow", "opening", 11, 1110, 4, 5),
        {**window("slow", "upgrade", 11, 1120, 4, 5), "tier_before": None, "tier_after": None},
        window("slow", "buy", 9, 920, 4),
        window("slow", "positioning", 12, 1220, 5),
        window("low", "buy", 12, 1230, 3),
        window("low", "buy", 13, 1320, None),
        window("fast", "upgrade", 7, 730, 4, 5),
        window("fast", "buy", 8, 820, 5),
        window("fast", "timewarp", 9, 930, 5),
    ]
    selected = prioritize_windows(windows)
    assert [(row["match_id"], row["before_ms"]) for row in selected] == [
        ("slow", 620), ("slow", 920), ("slow", 1120), ("slow", 1220),
        ("low", 1230), ("fast", 730), ("fast", 930),
    ]


def test_draft_to_review_keeps_unknown_fields_and_existing_observations(tmp_path):
    source = tmp_path / "windows.jsonl"
    output = tmp_path / "annotations.jsonl"
    source.write_text(json.dumps({"match_id": "m1", "kind": "upgrade", "turn": 8,
                                  "before_ms": 300, "after_ms": 450, "tier_before": 4,
                                  "tier_after": 5, "before": {"gold": 8}}), encoding="utf-8")
    assert draft_annotations(source, output, "match.mp4", "session-1", "37.2", "validation")["drafts"] == 1
    [(_, row)] = read_rows(output)
    assert row["before"] == {"phase": "recruit", "turn": 8, "gold": 8, "tier": 4}
    assert row["after"] == {"tier": 5}
    assert row["split"] == "validation" and row["decision"] is None
    assert "observed_action" in review_annotations(output)["pending"][0]["missing"]
    with pytest.raises(FileExistsError):
        draft_annotations(source, output, "match.mp4", "session-1", "37.2", "validation")
    source.write_text(json.dumps({**row, "split": "train"}), encoding="utf-8")
    with pytest.raises(ValueError, match="split conflicts"):
        draft_annotations(source, tmp_path / "conflict.jsonl", "match.mp4", "session-1", "37.2", "validation")
    source.write_text(json.dumps({**row, "schema_version": 1, "status": "verified", "state": {},
                                  "missing": ["old_derived_gap"]}), encoding="utf-8")
    redraft = tmp_path / "redraft.jsonl"
    draft_annotations(source, redraft, "match.mp4", "session-1", "37.2", "validation")
    [(_, refreshed)] = read_rows(redraft)
    assert "state" not in refreshed and "status" not in refreshed and refreshed["missing"] == []
    source.write_text(json.dumps({**row, "before": {**row["before"], "turn": 9}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Observed turn conflicts"):
        draft_annotations(source, tmp_path / "conflict_turn.jsonl", "match.mp4", "session-1", "37.2", "validation")
