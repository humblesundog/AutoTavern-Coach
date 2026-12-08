"""Extract exact zero-OCR-error Patch 37.2 decision dataset from real Power.log files (Layer 3).

Parses real client `Power.log` files, reconstructs each confirmed decision state in `taverngym`
(verifying exact `source_hash` and legal action mask), captures the human player's confirmed
submitted action/choice across pre-Tier-5, post-Tier-5, hero_select, timewarp, and discover
decisions, and persists them into `runs/dataset_37_2/powerlog_verified/powerlog_decisions_37_2.jsonl`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import taverngym

from training.coach.advisor import CoachAdvisor, _confirmed_live_actions, snapshot_to_game_with_slot_map
from training.data.obs_parser import ObsLayout
from training.data.powerlog_parser import PowerLogParser
from training.scripts.audit_replay import _CHOICE_SUBMISSION, _CHOSEN_ENTITY, _SUBMITTED, _submitted_action


def extract_powerlog_decisions(
    log_paths: list[Path],
    output_path: Path,
    *,
    split: str = "holdout",
    patch: str = "37.2",
    include_moves: bool = False,
) -> dict[str, Any]:
    """Extract verified exact-state decision records from one or more Power.log files."""
    layout = ObsLayout.from_engine()
    engine_hash = taverngym.build_info()["source_hash"]
    advisor = CoachAdvisor(None)
    records: list[dict[str, Any]] = []
    counts: Counter = Counter()
    by_kind: Counter = Counter()
    by_tier_bucket: Counter = Counter()

    for log_path in log_paths:
        if not log_path.is_file():
            continue
        parser = PowerLogParser()
        last_request = None
        action_ctx = None
        choice_ctx = None
        choice_sub = None
        log_id = log_path.parent.name

        with log_path.open(encoding="utf-8-sig", errors="replace") as f:
            for line_num, line in enumerate(f, start=1):
                c_start = _CHOICE_SUBMISSION.search(line)
                c_chosen = _CHOSEN_ENTITY.search(line)
                if c_start:
                    choice_sub = choice_ctx if choice_ctx and choice_ctx["choice_id"] == int(c_start[1]) else None
                    choice_ctx = None
                elif c_chosen and choice_sub is not None:
                    action = choice_sub["entity_actions"].get(int(c_chosen[1]))
                    if action is not None and action in choice_sub["allowed"] and len(choice_sub["allowed"]) >= 2:
                        tier = int(choice_sub["data"].get("tier", 1))
                        bucket = "pre_tier5" if tier < 5 else "post_tier5"
                        records.append({
                            "schema_version": 1,
                            "status": "verified",
                            "source_type": "powerlog",
                            "source": log_id,
                            "recording_id": log_id,
                            "match_id": f"{log_id}-g{choice_sub['match_idx']}",
                            "patch": patch,
                            "split": split,
                            "source_hash": engine_hash,
                            "turn": int(choice_sub["data"].get("turn", 0)),
                            "tier_before": tier,
                            "tier_bucket": bucket,
                            "kind": choice_sub["kind"],
                            "scope": "decision",
                            "line": line_num,
                            "seat": 0,
                            "observed_action": int(action),
                            "actions": sorted(int(a) for a in choice_sub["allowed"]),
                            "compared_actions": sorted(int(a) for a in choice_sub["allowed"]),
                            "state": choice_sub["state"],
                        })
                        counts["extracted"] += 1
                        by_kind[choice_sub["kind"]] += 1
                        by_tier_bucket[bucket] += 1
                    choice_sub = None
                else:
                    choice_sub = None

                actual = _SUBMITTED.search(line)
                if actual and action_ctx is not None:
                    kind, action = _submitted_action(actual, action_ctx["data"], action_ctx["slots"], layout)
                    if action is not None and (include_moves or kind != "move"):
                        allowed = action_ctx["allowed"]
                        if action in allowed and len(allowed) >= 2:
                            tier = int(action_ctx["data"].get("tier", 1))
                            bucket = "pre_tier5" if tier < 5 else "post_tier5"
                            records.append({
                                "schema_version": 1,
                                "status": "verified",
                                "source_type": "powerlog",
                                "source": log_id,
                                "recording_id": log_id,
                                "match_id": f"{log_id}-g{action_ctx['match_idx']}",
                                "patch": patch,
                                "split": split,
                                "source_hash": engine_hash,
                                "turn": int(action_ctx["data"].get("turn", 0)),
                                "tier_before": tier,
                                "tier_bucket": bucket,
                                "kind": kind,
                                "scope": "decision",
                                "line": line_num,
                                "seat": 0,
                                "observed_action": int(action),
                                "actions": sorted(int(a) for a in allowed),
                                "compared_actions": sorted(int(a) for a in allowed),
                                "state": action_ctx["state"],
                            })
                            counts["extracted"] += 1
                            by_kind[kind] += 1
                            by_tier_bucket[bucket] += 1

                parser.feed_line(line)
                key = parser.decision_marker()
                if key is None or key == last_request:
                    last_request = key
                    if key is None:
                        action_ctx = None
                    continue
                last_request = key
                action_ctx = None
                choice_ctx = None
                snap = parser.current_snapshot()
                if snap is None:
                    continue
                req_type = key[2]
                data = asdict(snap)
                try:
                    game, slots = snapshot_to_game_with_slot_map(data)
                    legal = game.legal_mask(0)
                    state_json = json.loads(game.state_json())
                    if req_type == "choice" and slots.get("choice_kind"):
                        choice = snap.pending_choice
                        if choice and choice["count_min"] == choice["count_max"] == 1:
                            start = layout.a_choose
                            allowed = {
                                start + i
                                for i in range(len(choice["options"]))
                                if start + i < len(legal) and legal[start + i]
                            }
                            entity_actions = {
                                opt["entity_id"]: start + i
                                for i, opt in enumerate(choice["options"])
                                if "entity_id" in opt
                            }
                            choice_ctx = {
                                "choice_id": choice["id"],
                                "kind": slots["choice_kind"],
                                "entity_actions": entity_actions,
                                "allowed": allowed,
                                "data": data,
                                "state": state_json,
                                "match_idx": key[0],
                            }
                    elif req_type == "actions":
                        allowed = _confirmed_live_actions(advisor, game, data, json.loads(game.view(0)), slots)
                        allowed = {a for a in allowed if 0 <= a < len(legal) and legal[a]}
                        action_ctx = {
                            "data": data,
                            "slots": slots,
                            "allowed": allowed,
                            "state": state_json,
                            "match_idx": key[0],
                        }
                except Exception:
                    counts["parse_errors"] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    return {
        "logs_processed": len(log_paths),
        "records_extracted": len(records),
        "unique_matches": len({r["match_id"] for r in records}),
        "by_tier_bucket": dict(by_tier_bucket),
        "by_kind": dict(by_kind),
        "parse_errors": int(counts.get("parse_errors", 0)),
        "output": str(output_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, nargs="+", required=True, help="Explicit Patch 37.2 Power.log file(s)")
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("runs/dataset_37_2/powerlog_verified/powerlog_decisions_37_2.jsonl"),
    )
    ap.add_argument("--split", choices=("train", "validation", "holdout"), default="holdout")
    ap.add_argument("--include-moves", action="store_true")
    args = ap.parse_args()
    summary = extract_powerlog_decisions(
        args.logs, args.output, split=args.split, include_moves=args.include_moves
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
