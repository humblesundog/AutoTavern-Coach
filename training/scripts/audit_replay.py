"""Measure live decision coverage and support using a local Power.log replay."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import re
import time

import numpy as np
from pathlib import Path

import taverngym

from training.coach.advisor import (
    CoachAdvisor,
    _confirmed_live_actions,
    analyze_snapshot_state,
    snapshot_to_game_with_slot_map,
)
from training.data.obs_parser import ObsLayout
from training.data.powerlog_parser import PowerLogParser


_SUBMITTED = re.compile(
    r"GameState\.SendOption\(\) - selectedOption=(\d+) "
    r"selectedSubOption=(-?\d+) selectedTarget=(\d+) selectedPosition=(\d+)"
)
_TARGETED_SUBMISSIONS = ("targeted_play", "targeted_activate", "targeted_hero_power")
_CHOICE_SUBMISSION = re.compile(r"GameState\.SendChoices\(\) - id=(\d+) ChoiceType=")
_CHOSEN_ENTITY = re.compile(r"GameState\.SendChoices\(\) -\s+m_chosenEntities\[\d+\]=\[.*?\bid=(\d+)\b")


def _submitted_action(match: re.Match, data: dict, slots: dict, layout: ObsLayout) -> tuple[str, int | None]:
    """Translate a player's submitted option by its logged button and target."""
    index, sub, target, position = map(int, match.groups())
    option = next((o for o in data["client_options"] if o["index"] == index), None)
    if option is None or option["error"] != "NONE":
        return "unverified", None
    subject = option
    if sub >= 0:
        subject = next((item for item in option.get("sub_options", []) if item["index"] == sub), None)
        if subject is None or subject["error"] != "NONE" or not target:
            return "unverified", None
    if target and not any(t.get("entity_id") == target and t["error"] == "NONE" for t in subject["targets"]):
        return "unverified", None

    def slot(zone: str, entity: int) -> int | None:
        return next((
            sim for sim, raw in enumerate(slots[zone]) if data[zone][raw].get("entity_id") == entity
        ), None)

    card = option.get("card_id") or ""
    eid = option.get("entity_id", 0)
    if card.startswith("TB_BaconShop_DragBuy"):
        i = slot("shop", target)
        return "buy", None if i is None else layout.a_buy + i
    if card == "TB_BaconShop_DragSell":
        i = slot("board", target)
        return "sell", None if i is None else layout.a_sell + i
    if card == "TB_BaconShop_8p_Reroll_Button":
        return "refresh", layout.a_refresh
    if card == "TB_BaconShopLockAll_Button":
        return "freeze", layout.a_freeze
    if card.startswith("TB_BaconShopTechUp") and card.endswith("_Button"):
        return "upgrade", layout.a_upgrade
    if option["type"] == "END_TURN":
        return "end_turn", layout.a_end
    original_board = slot("board", eid)
    if original_board is not None and option["type"] == "POWER" and position == 0:
        return ("targeted_activate" if target else "activate"), layout.a_activate + original_board
    if original_board is not None and target == 0 and 0 < position <= len(data["board"]):
        source = data["board"][slots["board"][original_board]]
        if source.get("zone_pos") == position:
            return "board_noop", None
        i = next((
            sim for sim, raw in enumerate(slots["board"]) if data["board"][raw].get("zone_pos") == position
        ), None)
        return "move", None if i is None else layout.a_move + original_board * layout.n_board + i
    if slot("shop", eid) is not None and target == 0 and position > 0:
        return "shop_reorder", None
    i = slot("hand", eid)
    if sub >= 0 and i is None:
        return "unverified", None
    if i is not None:
        hand = data["hand"][slots["hand"][i]]
        if hand.get("card_type") == "MINION" and position > 0:
            position -= 1
            if not target and position < len(data["board"]) and "MAGNETIC" in hand.get("keywords", []):
                recipient = data["board"][position]
                if recipient.get("race") in ("MECH", "MECHANICAL", "ALL"):
                    board_slot = slot("board", recipient["entity_id"])
                    if board_slot is not None:
                        return "magnetize", layout.a_magnetize + i * layout.n_board + board_slot
        if position < layout.n_pos:
            if sub >= 0:
                return "compound_play", layout.a_play + i * layout.n_pos + position
            return ("targeted_play" if target else "play"), layout.a_play + i * layout.n_pos + position
    for i, power in enumerate(slots["hero_powers"]):
        if power["entity_id"] == eid:
            return ("targeted_hero_power" if target else "hero_power"), layout.a_hero_power + i
    return "unverified", None

def _matches_submission(rec: dict, action: int, sub_option: int, target: int) -> bool:
    if rec["action"] != action:
        return False
    metadata = rec.get("target") or {}
    return (
        (sub_option < 0 or metadata.get("sub_option", {}).get("index") == sub_option)
        and (not target or metadata.get("cast_target", {}).get("entity_id") == target)
    )


_VERIFY_TRANSITION_KINDS = frozenset({
    "buy", "sell", "upgrade", "refresh", "freeze", "play", "magnetize", "hero_power", "activate",
})


def _rec_uses_locked_hand(action: int, data: dict, slots: dict, layout: ObsLayout) -> bool:
    hand_slot = None
    if layout.a_play <= action < layout.a_play + layout.n_hand * layout.n_pos:
        hand_slot = (action - layout.a_play) // layout.n_pos
    elif layout.a_magnetize <= action < layout.a_magnetize + layout.n_hand * layout.n_board:
        hand_slot = (action - layout.a_magnetize) // layout.n_board
    if hand_slot is None or hand_slot >= len(slots.get("hand", [])):
        return False
    raw_idx = slots["hand"][hand_slot]
    return bool(data["hand"][raw_idx].get("unplayable"))


def audit_replay(
    path: Path, model: Path | None = None, *, max_requests: int | None = None,
    full_analysis: bool = False, no_positioning: bool = False, compare_player: bool = False,
    verify_transitions: bool = False, search_budget_ms: int = 0,
) -> dict:
    parser = PowerLogParser()
    advisor = CoachAdvisor(model)
    if compare_player and not advisor.has_model:
        raise ValueError("Player comparison requires a loaded model")
    counts: Counter = Counter()
    phases: dict[str, Counter] = {}
    errors: list[dict] = []
    last_request = None
    action_context = None
    choice_context = None
    choice_submission = None
    pending_transition: dict | None = None
    transition_stats: Counter = Counter()
    transition_field_matches: Counter = Counter()
    transition_mismatches: list[dict] = []
    layout = ObsLayout.from_engine()
    submitted: dict[str, Counter] = {}
    misses: list[dict] = []
    latency_ms: list[float] = []
    comparisons: dict[str, Counter] = {}
    submitted_choices: dict[str, Counter] = {}

    with path.open(encoding="utf-8-sig", errors="replace") as log:
        for line_number, line in enumerate(log, start=1):
            choice_start = _CHOICE_SUBMISSION.search(line)
            chosen = _CHOSEN_ENTITY.search(line)
            if choice_start:
                choice_submission = choice_context if choice_context and choice_context[0] == int(choice_start[1]) else None
                choice_context = None
            elif chosen and choice_submission:
                _, kind, entity_actions, allowed, recs = choice_submission
                group = submitted_choices.setdefault(kind, Counter())
                group["submitted"] += 1
                action = entity_actions.get(int(chosen[1]))
                if action is not None:
                    group["translated"] += 1
                    group["confirmed"] += action in allowed
                    if compare_player and action in allowed and recs:
                        group["with_recommendations"] += 1
                        group["top1_agreement"] += recs[0]["action"] == action
                        group["top5_agreement"] += any(rec["action"] == action for rec in recs)
                choice_submission = None
            else:
                choice_submission = None
            actual = _SUBMITTED.search(line)
            if actual and action_context is not None:
                data, slots, allowed, recs, sim_game = action_context
                kind, action = _submitted_action(actual, data, slots, layout)
                group = submitted.setdefault(kind, Counter())
                group["submitted"] += 1
                if action is not None:
                    group["translated"] += 1
                    target_status = slots.get("target_choices", {}).get(action)
                    confirmed = action in allowed
                    if kind in _TARGETED_SUBMISSIONS:
                        confirmed &= bool(target_status and any(
                            choice["entity_id"] == int(actual[3]) for choice in target_status[1].values()
                        ))
                    if kind == "compound_play":
                        compound = slots.get("compound_choices", {}).get(action)
                        confirmed &= bool(compound and any(
                            sub["index"] == int(actual[2]) and any(
                                choice["entity_id"] == int(actual[3]) for choice in targets.values()
                            )
                            for sub, (_, targets) in compound[1].values()
                        ))
                    group["confirmed"] += confirmed
                    if verify_transitions and confirmed and sim_game is not None and kind in _VERIFY_TRANSITION_KINDS:
                        if sim_game.legal_mask(0)[action]:
                            try:
                                stepped = sim_game.copy()
                                stepped.step(0, action)
                                me_after = json.loads(stepped.view(0))["me"]
                                pending_transition = {
                                    "match": last_request[0] if last_request is not None else None,
                                    "line": line_number,
                                    "turn": data["turn"],
                                    "kind": kind,
                                    "action": action,
                                    "expected": {
                                        "gold": int(me_after["gold"]),
                                        "tier": int(me_after["tier"]),
                                        "hand_count": len(me_after["hand"]),
                                        "board_count": len(me_after["board"]),
                                        "locked_hand_count": sum(1 for c in me_after["hand"] if c.get("locked", 0) != 0),
                                        "chronum": int(me_after.get("chronum_balance", 0)),
                                    },
                                }
                            except RuntimeError:
                                transition_stats["sim_step_errors"] += 1
                    if compare_player and confirmed and kind != "move":
                        agreement = comparisons.setdefault(kind, Counter())
                        agreement["confirmed_player_actions"] += 1
                        if recs:
                            # Buy/sell use the client target field as the action's own entity slot.
                            target = int(actual[3]) if kind in (*_TARGETED_SUBMISSIONS, "compound_play") else 0
                            matches = [_matches_submission(rec, action, int(actual[2]), target) for rec in recs]
                            agreement["with_recommendations"] += 1
                            agreement["top1_agreement"] += matches[0]
                            agreement["top5_agreement"] += any(matches)
                    if not confirmed and len(misses) < 20:
                        misses.append({"line": line_number, "turn": data["turn"], "kind": kind})
            parser.feed_line(line)
            key = parser.decision_marker()
            if key is None or key == last_request:
                last_request = key
                if key is None:
                    action_context = None
                continue
            last_request = key
            action_context = None
            choice_context = None
            snapshot = parser.current_snapshot()
            if snapshot is None:
                continue
            request_type = key[2]
            if verify_transitions and pending_transition is not None:
                same_match = pending_transition.get("match") == key[0]
                if same_match and request_type == "actions" and snapshot.turn == pending_transition["turn"]:
                    actual_state = {
                        "gold": int(snapshot.gold),
                        "tier": int(snapshot.tier),
                        "hand_count": len(snapshot.hand),
                        "board_count": len(snapshot.board),
                        "locked_hand_count": sum(1 for c in snapshot.hand if c.unplayable),
                        "chronum": int(snapshot.chronum),
                    }
                    expected = pending_transition["expected"]
                    transition_stats["checked"] += 1
                    diffs = {}
                    for field, exp_val in expected.items():
                        act_val = actual_state[field]
                        if exp_val == act_val:
                            transition_field_matches[field] += 1
                        else:
                            diffs[field] = {"expected": exp_val, "actual": act_val}
                    if not diffs:
                        transition_stats["exact_match"] += 1
                    else:
                        transition_stats["mismatched"] += 1
                        if len(transition_mismatches) < 20:
                            transition_mismatches.append({
                                "line": pending_transition["line"],
                                "turn": pending_transition["turn"],
                                "kind": pending_transition["kind"],
                                "diffs": diffs,
                            })
                else:
                    transition_stats["skipped_phase_change"] += 1
                pending_transition = None
            choice = snapshot.pending_choice
            category = snapshot.phase if request_type == "choice" else "recruit"
            counts["requests"] += 1
            phase = phases.setdefault(category, Counter())
            phase["requests"] += 1
            try:
                data = asdict(snapshot)
                analysis = None
                if full_analysis or compare_player:
                    start = time.perf_counter()
                    analysis = analyze_snapshot_state(
                        advisor, data, positioning_sink=(lambda _: None) if no_positioning or not full_analysis else None,
                        search_budget_ms=search_budget_ms,
                    )
                if full_analysis:
                    latency_ms.append((time.perf_counter() - start) * 1000)
                    counts["full_with_advice"] += bool(analysis["advice"]["recommendations"])
                    counts["full_with_positioning"] += analysis["positioning"] is not None
                    if analysis["advice"].get("search_used"):
                        counts["search_used_windows"] += 1
                game, slots = snapshot_to_game_with_slot_map(data)
                if request_type == "choice" and slots["choice_kind"]:
                    modeled = slots["choice_kind"]
                    counts[f"mapped_choice_{modeled}"] += 1
                    start = dict(taverngym.layout())["A_CHOOSE"]
                    allowed = set(range(start, start + len(choice["options"])))
                    mask = game.legal_mask(0)
                    allowed = {action for action in allowed if mask[action]}
                elif request_type == "actions":
                    allowed = _confirmed_live_actions(advisor, game, data, json.loads(game.view(0)), slots)
                    action_context = (
                        data, slots, allowed,
                        analysis["advice"]["recommendations"] if analysis else [],
                        game if verify_transitions else None,
                    )
                else:
                    allowed = set()
                if request_type == "choice" and choice["count_min"] == choice["count_max"] == 1:
                    choice_context = (
                        choice["id"], slots["choice_kind"] or "unmodeled",
                        {option["entity_id"]: layout.a_choose + index for index, option in enumerate(choice["options"])
                         if "entity_id" in option and slots["choice_kind"]},
                        allowed, analysis["advice"]["recommendations"] if analysis else [],
                    )
                if allowed:
                    phase["mapped"] += 1
                    counts["mapped"] += 1
                    if model is not None:
                        if analysis is not None:
                            result = analysis["advice"]
                        elif slots.get("choice_kind") == "detective":
                            result = analyze_snapshot_state(advisor, data, positioning_sink=lambda _: None)["advice"]
                        else:
                            result = advisor.recommend(
                                game, allowed_actions=allowed, include_combat=False,
                                client_only_actions=slots.get("client_only_actions"),
                            )
                        recs = result["recommendations"]
                        if recs:
                            phase["with_model_advice"] += 1
                            counts["with_model_advice"] += 1
                        illegal = sum(rec["action"] not in allowed for rec in recs)
                        counts["outside_confirmed_set"] += illegal
                        locked_recs = sum(_rec_uses_locked_hand(rec["action"], data, slots, layout) for rec in recs)
                        counts["locked_hand_recommendations"] += locked_recs
                        empty_refresh = sum(
                            rec["action"] == layout.a_refresh and len(data["shop"]) == 0 for rec in recs
                        )
                        counts["empty_shop_refresh_recommendations"] += empty_refresh
                        if data.get("turn") == 1:
                            counts["turn1_empty_shop_refresh_recommendations"] += empty_refresh
                    if any(op.player_id == snapshot.next_opponent_id and op.observed_turn for op in snapshot.opponents):
                        counts["known_opponent_requests"] += 1
            except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
                counts["errors"] += 1
                if len(errors) < 20:
                    errors.append({"line": line_number, "phase": category, "error_type": type(exc).__name__})
            if max_requests is not None and counts["requests"] >= max_requests:
                break

    gate_l1 = {
        "evaluated": bool(model is not None and counts.get("requests", 0) > 0),
        "illegal_recommendations": int(counts.get("outside_confirmed_set", 0)),
        "locked_hand_recommendations": int(counts.get("locked_hand_recommendations", 0)),
        "empty_shop_refresh_recommendations": int(counts.get("empty_shop_refresh_recommendations", 0)),
        "turn1_empty_shop_refresh_recommendations": int(counts.get("turn1_empty_shop_refresh_recommendations", 0)),
        "errors": int(counts.get("errors", 0)),
    }
    if gate_l1["evaluated"]:
        gate_l1["passed"] = (
            gate_l1["illegal_recommendations"] == 0
            and gate_l1["locked_hand_recommendations"] == 0
            and gate_l1["turn1_empty_shop_refresh_recommendations"] == 0
            and gate_l1["errors"] == 0
        )
    else:
        gate_l1["passed"] = None

    checked = int(transition_stats.get("checked", 0))
    transition_report = None
    if verify_transitions:
        transition_report = {
            "checked": checked,
            "exact_match": int(transition_stats.get("exact_match", 0)),
            "mismatched": int(transition_stats.get("mismatched", 0)),
            "skipped_phase_change": int(transition_stats.get("skipped_phase_change", 0)),
            "sim_step_errors": int(transition_stats.get("sim_step_errors", 0)),
            "field_match_rate": {
                field: round(transition_field_matches[field] / checked, 4) if checked else None
                for field in ("gold", "tier", "hand_count", "board_count", "locked_hand_count", "chronum")
            },
            "mismatch_samples": transition_mismatches,
        }

    return {
        "engine": taverngym.build_info()["source_hash"],
        "search_budget_ms": int(search_budget_ms),
        "counts": dict(counts),
        "by_phase": {phase: dict(values) for phase, values in phases.items()},
        "gate_l1": gate_l1,
        "transition_verification": transition_report,
        "error_samples": errors,
        "submitted_actions": {kind: dict(values) for kind, values in submitted.items()},
        "submitted_choices": {kind: dict(values) for kind, values in submitted_choices.items()},
        "unmapped_submissions": misses,
        "recruit_player_agreement": {kind: dict(metrics) for kind, metrics in comparisons.items()} if compare_player else None,
        "full_latency_ms": {
            "p50": round(float(np.percentile(latency_ms, 50)), 1),
            "p95": round(float(np.percentile(latency_ms, 95)), 1),
            "max": round(max(latency_ms), 1),
        } if latency_ms else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?", default=None)
    parser.add_argument("--log", dest="log_flag", type=Path, default=None, help="Path to Power.log (alias for positional log)")
    parser.add_argument("--model", "--ckpt", dest="model", type=Path, default=None)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--full-analysis", action="store_true")
    parser.add_argument("--no-positioning", action="store_true", help="Time the foreground recommendation path")
    parser.add_argument("--compare-player", action="store_true",
                        help="Measure coach recommendation overlap with the logged player's confirmed recruit actions")
    parser.add_argument("--verify-transitions", action="store_true",
                        help="Step confirmed player actions in taverngym and compare post-step state with next log frame")
    parser.add_argument("--search-budget-ms", type=int, default=0,
                        help="Pass inference-time search_rerank budget in ms (0=pure policy, 450=desktop live default)")
    args = parser.parse_args()
    log_path = args.log_flag or args.log
    if log_path is None:
        parser.error("Provide a Power.log path either positionally or via --log")
    if args.compare_player and args.model is None:
        parser.error("--compare-player requires --model/--ckpt")
    report = audit_replay(
        log_path, args.model, max_requests=args.max_requests,
        full_analysis=args.full_analysis, no_positioning=args.no_positioning, compare_player=args.compare_player,
        verify_transitions=args.verify_transitions, search_budget_ms=args.search_budget_ms,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
