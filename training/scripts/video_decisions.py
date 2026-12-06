"""Extract sparse frames and compile annotated Battlegrounds footage into decision records."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import taverngym

from training.coach.advisor import CoachAdvisor, _catalog_by_id, snapshot_to_game_with_slot_map


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: {exc.msg}") from exc


def time_ms(value: str) -> int:
    """Parse seconds or a video time such as 02:55.500."""
    fields = value.split(":")
    if not 1 <= len(fields) <= 3:
        raise ValueError(f"Invalid video time {value!r}")
    prefix = [int(x) for x in fields[:-1]]
    seconds = float(fields[-1])
    if any(x < 0 for x in prefix) or (len(prefix) == 2 and prefix[1] >= 60) or not isfinite(seconds) or seconds < 0 or (prefix and seconds >= 60):
        raise ValueError(f"Invalid video time {value!r}")
    return round((sum(x * 60 ** (len(prefix) - i) for i, x in enumerate(prefix)) + seconds) * 1000)


def _ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError("Install imageio-ffmpeg or put FFmpeg on PATH to extract local frames") from exc
    return get_ffmpeg_exe()


DEFAULT_WINDOWS_PER_MATCH = 18
DATASET_SPLITS = ("train", "validation", "holdout")
COMPILED_FIELDS = {"schema_version", "status", "source_hash", "state", "seat", "observed_action",
                   "actions", "scope", "compared_actions", "declared_missing"}


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as destination:
        for row in rows:
            destination.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _annotation_fields(row: dict) -> dict:
    annotation = {key: value for key, value in row.items() if key not in COMPILED_FIELDS}
    if "schema_version" in row:
        annotation["missing"] = row.get("declared_missing", [])
    return annotation


def _window_tier(window: dict, frame: str) -> int | None:
    tier = window.get(f"tier_{frame}")
    if tier is None:
        tier = (window.get(frame) or {}).get("tier")
    return tier if type(tier) is int and 1 <= tier <= 7 else None


def prioritize_windows(windows: list[dict], max_per_match: int = DEFAULT_WINDOWS_PER_MATCH) -> list[dict]:
    """Keep pivotal windows and cap repeated decisions within each game."""
    if max_per_match < 1:
        raise ValueError("max_per_match must be positive")
    games = {}
    for window in windows:
        games.setdefault(window["match_id"], []).append(window)
    selected = []
    core = {"hero_select": 100, "timewarp": 96, "final_adjustment": 95,
            "hero_power_timing": 90, "pivot": 85, "key_choice": 83, "positioning": 82}
    combo = {"combo_start": 79, "combo_exit": 75, "combo_loop": 66}
    routine = {"opening": 4, "upgrade": 3, "buy": 2, "refresh": 1, "freeze": 0}
    for events in games.values():
        best = {}
        reached_five = False
        for event in sorted(events, key=lambda item: item["before_ms"]):
            kind, turn = event["kind"], event["turn"]
            tier = _window_tier(event, "before")
            tier_after = _window_tier(event, "after")
            upgrading_to_five = kind == "upgrade" and tier == 4 and tier_after == 5
            developing = not reached_five and tier in (1, 2, 3, 4)
            reached_five = reached_five or (tier or 0) >= 5 or upgrading_to_five
            if kind in core:
                key = (kind, turn) if kind in ("timewarp", "hero_power_timing") else (kind,)
                priority = core[kind]
            elif kind in combo:
                key, priority = (kind,), combo[kind]
            elif developing and kind in routine and (upgrading_to_five or not event.get("combo_active")):
                key = ("development", turn)
                priority = 89 if upgrading_to_five else 78 + routine[kind]
            else:
                continue
            rank = priority, bool(event.get("representative")), -event["before_ms"]
            if key not in best or rank > best[key][0]:
                best[key] = (rank, {**event, "priority": priority, "selection_group": key[0]})
        ordered = sorted(best.values(), key=lambda entry: entry[0], reverse=True)
        limited = []
        power_windows = 0
        for _, item in ordered:
            if item["kind"] == "hero_power_timing":
                if power_windows >= 2:
                    continue
                power_windows += 1
            limited.append(item)
            if len(limited) == max_per_match:
                break
        selected.extend(sorted(limited, key=lambda item: item["before_ms"]))
    return selected


def extract_frames(video: Path, output: Path, timestamps: list[int], width: int = 1080) -> dict:
    if not video.is_file():
        raise ValueError("Frame extraction uses a local video file")
    if width < 320 or not timestamps or min(timestamps) < 0:
        raise ValueError("Provide nonnegative timestamps and an output width of at least 320")
    ffmpeg = _ffmpeg()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "frames.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    frames = []
    with TemporaryDirectory(dir=output) as staging:
        for timestamp in sorted(set(timestamps)):
            name = f"frame_{timestamp:09d}.jpg"
            if (output / name).exists():
                raise FileExistsError(output / name)
            result = subprocess.run(
                [ffmpeg, "-nostdin", "-v", "error", "-ss", f"{timestamp / 1000:.3f}", "-i", str(video),
                 "-frames:v", "1", "-an", "-vf", f"scale=min({width}\\,iw):-2", "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"],
                capture_output=True, check=False,
            )
            if result.returncode or not result.stdout:
                raise ValueError(f"No frame at {timestamp} ms: {result.stderr.decode(errors='replace').strip()}")
            (Path(staging) / name).write_bytes(result.stdout)
            frames.append({"timestamp_ms": timestamp, "file": name})
        manifest = {"video": str(video.resolve()), "frames": frames}
        with manifest_path.open("x", encoding="utf-8") as file:
            for item in frames:
                name = item["file"]
                (Path(staging) / name).rename(output / name)
            json.dump(manifest, file, ensure_ascii=False, indent=2)
    return manifest


def observation(before: dict, after: dict) -> dict | None:
    """Recognize confirmed transitions from two consecutive annotated frames."""
    pending = before.get("pending_choice") or {}
    if before.get("phase") == "hero_select" and after.get("phase") == "recruit":
        hero = after.get("hero_card_id")
        if hero and any(option["card_id"] == hero for option in pending.get("options", [])):
            return {"kind": "choose", "card_id": hero}

    after_pending = after.get("pending_choice") or {}
    if after.get("turn") != before.get("turn") or before.get("phase") != "recruit":
        return None
    if after.get("phase") != "recruit" or not after.get("adjacent_action"):
        return None
    if not pending and after_pending.get("source"):
        powers = [slot for slot, power in enumerate(before.get("hero_powers", []))
                  if power.get("card_id") == after_pending["source"]]
        if len(powers) == 1:
            return {"kind": "hero_power", "slot": powers[0]}
    if all(isinstance(frame.get("hand"), list) for frame in (before, after)):
        gained = Counter(item["card_id"] for item in after["hand"])
        gained.subtract(item["card_id"] for item in before["hand"])
        if sum(gained.values()) == 1 and all(count >= 0 for count in gained.values()):
            (card,) = [card for card, count in gained.items() if count > 0]
            if pending.get("complete") and not after_pending and any(option["card_id"] == card for option in pending["options"]):
                return {"kind": "choose", "card_id": card}
            if pending or after_pending or not all(isinstance(frame.get("shop"), list) for frame in (before, after)):
                return None
            if not isinstance(before.get("gold"), int) or not isinstance(after.get("gold"), int) or before["gold"] <= after["gold"]:
                return None
            original = [item["card_id"] for item in before["shop"]]
            remaining = [item["card_id"] for item in after["shop"]]
            matching = [slot for slot, offer in enumerate(original)
                        if offer == card and original[:slot] + original[slot + 1:] == remaining]
            if len(matching) == 1:
                return {"kind": "buy", "slot": matching[0], "card_id": card}
    return None


def _missing_snapshot(snapshot: dict) -> list[str]:
    phase = snapshot.get("phase")
    if phase not in ("hero_select", "recruit", "timewarp"):
        raise ValueError(f"Unsupported decision phase {phase!r}")
    needed = {"turn", "lobby_races"}
    if phase != "hero_select":
        needed.update(("hero_card_id", "hero_powers", "gold", "tier", "health", "armor", "board", "hand", "shop"))
    if phase in ("hero_select", "timewarp"):
        needed.add("pending_choice")
    if phase == "timewarp":
        needed.add("chronum")
    if phase == "recruit" and not snapshot.get("pending_choice"):
        needed.update(("upgrade_price", "refresh_price"))
    missing = [field for field in sorted(needed) if snapshot.get(field) is None]
    if len(set(snapshot.get("lobby_races") or ())) != 5:
        missing.append("all_five_lobby_races")
    if snapshot.get("pending_choice") and not snapshot["pending_choice"].get("complete"):
        missing.append("complete_pending_choice")
    return missing


def draft_annotations(path: Path, output: Path, source: str, recording_id: str, patch: str, split: str) -> dict:
    """Expand selected windows into editable records with unknown observations left blank."""
    rows = []
    for number, window in read_rows(path):
        try:
            if window["before_ms"] < 0 or window["after_ms"] <= window["before_ms"]:
                raise ValueError("The after frame must follow the before frame")
            metadata = {"source": source, "recording_id": recording_id, "patch": patch, "split": split}
            for key, value in metadata.items():
                if window.get(key) and window[key] != value:
                    raise ValueError(f"Selected window's {key} conflicts with the draft arguments")
            kind = window["kind"]
            phase = kind if kind in ("hero_select", "timewarp") else "recruit"
            observations = window.get("before") or {}
            if observations.get("turn") not in (None, window["turn"]):
                raise ValueError("Observed turn conflicts with the selected window")
            before = {**observations, "phase": observations.get("phase") or phase, "turn": window["turn"]}
            after = dict(window.get("after") or {})
            for frame, snapshot in (("before", before), ("after", after)):
                tier = _window_tier(window, frame)
                if tier is not None and snapshot.get("tier") is None:
                    snapshot["tier"] = tier
            rows.append({**_annotation_fields(window), **metadata,
                         "before": before, "after": after, "decision": window.get("decision")})
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if not rows:
        raise ValueError("No selected video windows found")
    write_rows(output, rows)
    return {"drafts": len(rows), "output": str(output)}


def review_annotations(path: Path) -> dict:
    """Report incomplete records and the evidence available for training or evaluation."""
    totals: Counter = Counter()
    gaps: Counter = Counter()
    groups: dict[str, Counter] = {}
    pending = []
    for number, row in read_rows(path):
        group = row.get("kind") or (row.get("before") or {}).get("phase") or "unknown"
        split_counts = groups.setdefault(group, Counter())
        if row.get("status") == "verified":
            if row["scope"] == "positioning":
                category = "positioning"
            elif row["split"] != "train":
                category = "evaluation_only"
            elif len(row["compared_actions"]) >= 2:
                category = "training_eligible"
            else:
                category = "needs_visible_alternative"
        else:
            before = row.get("before") or {}
            issues = row.get("missing") or _missing_snapshot(before)
            if not row.get("decision") and observation(before, row.get("after") or {}) is None:
                issues = [*issues, "observed_action"]
            issues = list(dict.fromkeys(issues))
            gaps.update(issues)
            category = "incomplete" if issues else "awaiting_compile"
            if issues:
                pending.append({"line": number, "match_id": row.get("match_id"), "before_ms": row.get("before_ms"),
                                "missing": issues})
        totals[category] += 1
        split_counts[category] += 1
    return {"totals": dict(totals), "by_kind": {key: dict(counts) for key, counts in groups.items()},
            "missing_counts": dict(gaps), "pending": pending}


def _split_groups(splits: dict, row: dict) -> None:
    for key in (("match", row["match_id"]), ("recording", row.get("recording_id") or row["source"])):
        if splits.setdefault(key, row["split"]) != row["split"]:
            raise ValueError("All frames from a match or recording must use the same split")


def _resolve_record(row: dict, advisor: CoachAdvisor, catalog: dict) -> dict:
    row = _annotation_fields(row)
    before = row["before"]
    if row.get("turn") is not None and before.get("turn") not in (None, row["turn"]):
        raise ValueError("Observed turn conflicts with the selected window")
    after = row.get("after") or {}
    if row["before_ms"] < 0 or row["after_ms"] <= row["before_ms"]:
        raise ValueError("The after frame must follow the before frame")
    if not row["source"] or not row["match_id"] or not row["patch"] or row["split"] not in DATASET_SPLITS:
        raise ValueError("Record requires source, match_id, patch and a train, validation or holdout split")
    decision = row.get("decision") or observation(before, after)
    if decision is not None and not decision.get("kind"):
        raise ValueError("An observed action requires its kind")
    missing = list(dict.fromkeys([*row.get("missing", []), *_missing_snapshot(before)]))
    pending = before.get("pending_choice") or {}
    cards = [item["card_id"] for zone in ("board", "hand", "shop", "hero_powers") for item in (before.get(zone) or [])]
    cards.extend(item["card_id"] for item in pending.get("options", []))
    if before.get("hero_card_id"):
        cards.append(before["hero_card_id"])
    if unknown := sorted(set(cards).difference(catalog)):
        missing.extend(f"card:{card}" for card in unknown)
    if decision is None:
        missing.append("observed_action")
    result = {**row, "schema_version": 1, "decision": decision, "missing": missing,
              "declared_missing": row.get("missing", []), "status": "incomplete"}
    if missing:
        return result

    game, slots = snapshot_to_game_with_slot_map({**before, "live_options_required": True})
    if any(slots[zone] != list(range(len(before.get(zone, [])))) for zone in ("board", "hand", "shop")):
        raise ValueError("Engine could not preserve every visible card slot")
    if pending and not slots["choice_kind"]:
        raise ValueError("Engine did not reconstruct the pending menu")
    state = json.loads(game.state_json())
    opponents = before.get("opponents") or []
    for index, player in enumerate(state["players"][1:]):
        if index >= len(opponents) or not opponents[index].get("hero_card_id"):
            player["hero"] = None
    game = taverngym.Game.from_json(json.dumps(state))
    view = json.loads(game.view(0))
    legal = [action for action, enabled in enumerate(game.legal_mask(0)) if enabled]
    targets = {action: advisor._describe_action(action, view)[1] for action in legal}

    def resolve(selector: dict) -> int:
        if not selector.get("kind"):
            raise ValueError("Every action selector requires its kind")
        matches = [action for action, target in targets.items()
                   if all(target.get(key) == value for key, value in selector.items())]
        if len(matches) != 1:
            raise ValueError(f"Action {selector} has {len(matches)} matching legal actions. Check card and slot.")
        return matches[0]

    observed = resolve(decision)
    compared = {observed, *(resolve(selector) for selector in row.get("visible_alternatives", []))}
    if pending:
        visible_cards = {option["card_id"] for option in pending["options"]}
        compared.update(action for action, target in targets.items()
                        if target.get("kind") == "choose" and target.get("card_id") in visible_cards)
    move_start = dict(taverngym.layout())["A_MOVE"]
    positioning = observed >= move_start
    if not positioning:
        legal = [action for action in legal if action < move_start]
        compared.intersection_update(legal)
    return {**result, "status": "verified", "source_hash": taverngym.build_info()["source_hash"],
            "state": state, "seat": 0, "observed_action": observed, "actions": legal,
            "scope": "positioning" if positioning else "decision", "compared_actions": sorted(compared)}


def compile_video(path: Path, output: Path, engine_patch: str) -> dict:
    advisor = CoachAdvisor()
    catalog = _catalog_by_id()
    splits = {}
    seen = set()
    records = []
    for number, row in read_rows(path):
        try:
            if row["patch"].split(".")[:2] != engine_patch.split(".")[:2]:
                raise ValueError(f"Footage patch {row['patch']} differs from expected {engine_patch}")
            _split_groups(splits, row)
            timestamp = (row["source"], row["match_id"], row["before_ms"])
            if timestamp in seen:
                raise ValueError("Duplicate decision timestamp")
            seen.add(timestamp)
            records.append(_resolve_record(row, advisor, catalog))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if not records:
        raise ValueError("No video annotations found")
    write_rows(output, records)
    return dict(Counter(row["status"] for row in records))


def compare_video(path: Path, checkpoint: Path, split: str, mask: str = "visible") -> dict:
    advisor = CoachAdvisor(checkpoint)
    if not advisor.has_model:
        raise ValueError(f"Cannot load checkpoint {checkpoint}")
    counts: Counter = Counter()
    comparisons = []
    for _, row in read_rows(path):
        if row["split"] != split:
            continue
        if row["status"] != "verified":
            counts["incomplete"] += 1
            continue
        if row["scope"] == "positioning":
            counts["positioning_for_separate_evaluation"] += 1
            continue
        if row["source_hash"] != taverngym.build_info()["source_hash"]:
            raise ValueError("Video records need recompiling for the current simulator build")
        allowed = row["compared_actions"] if mask == "visible" else row["actions"]
        if len(allowed) < 2:
            counts["insufficient_comparable_actions"] += 1
            continue
        game = taverngym.Game.from_json(json.dumps(row["state"]))
        recommendations = advisor.recommend(game, top_k=5, allowed_actions=set(allowed),
                                            include_combat=False)["recommendations"]
        rank = next((i for i, rec in enumerate(recommendations, 1) if rec["action"] == row["observed_action"]), None)
        counts["compared"] += 1
        counts["agreed_top_1"] += rank == 1
        if len(allowed) > 5:
            counts["top_5_eligible"] += 1
            counts["agreed_top_5"] += rank is not None
        comparisons.append({"source": row["source"], "match_id": row["match_id"], "timestamp_ms": row["before_ms"], "rank": rank,
                            "candidate_count": len(allowed),
                            "model_first": recommendations[0]["target"] if recommendations else None})
    return {"mask": mask, "counts": dict(counts), "decisions": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    sample = subcommands.add_parser("sample", help="Select pivotal windows from a compact timeline")
    sample.add_argument("timeline", type=Path)
    sample.add_argument("output", type=Path)
    sample.add_argument("--max-per-match", type=int, default=DEFAULT_WINDOWS_PER_MATCH)
    draft = subcommands.add_parser("draft", help="Create editable annotation records from selected windows")
    draft.add_argument("selected", type=Path)
    draft.add_argument("output", type=Path)
    draft.add_argument("--source", required=True)
    draft.add_argument("--recording-id", required=True)
    draft.add_argument("--patch", default="37.2")
    draft.add_argument("--split", choices=DATASET_SPLITS, required=True)
    review = subcommands.add_parser("review", help="List gaps and count records eligible for training")
    review.add_argument("annotations", type=Path)
    review.add_argument("--output", type=Path)
    frames = subcommands.add_parser("frames", help="Extract only the specified local video frames")
    frames.add_argument("video", type=Path)
    frames.add_argument("output", type=Path)
    frames.add_argument("--at", type=time_ms, action="append", default=[])
    frames.add_argument("--annotations", type=Path)
    frames.add_argument("--width", type=int, default=1080)
    prep = subcommands.add_parser("compile", help="Resolve annotations against the running simulator")
    prep.add_argument("annotations", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--patch", default="37.2")
    compare = subcommands.add_parser("compare", help="Measure observed player agreement with one checkpoint")
    compare.add_argument("records", type=Path)
    compare.add_argument("checkpoint", type=Path)
    compare.add_argument("--split", choices=DATASET_SPLITS, default="holdout")
    compare.add_argument("--mask", choices=("visible", "simulator"), default="visible")
    args = parser.parse_args()
    if args.command == "sample":
        windows = [row for _, row in read_rows(args.timeline)]
        selected = prioritize_windows(windows, args.max_per_match)
        write_rows(args.output, selected)
        result = {"candidates": len(windows), "selected": len(selected),
                  "selection_groups": dict(Counter(row["selection_group"] for row in selected))}
    elif args.command == "draft":
        result = draft_annotations(args.selected, args.output, args.source, args.recording_id, args.patch, args.split)
    elif args.command == "review":
        result = review_annotations(args.annotations)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as file:
                json.dump(result, file, ensure_ascii=False, indent=2)
    elif args.command == "frames":
        timestamps = list(args.at)
        if args.annotations:
            for _, row in read_rows(args.annotations):
                timestamps.extend((row["before_ms"], row["after_ms"]))
        result = extract_frames(args.video, args.output, timestamps, args.width)
    elif args.command == "compile":
        result = compile_video(args.annotations, args.output, args.patch)
    else:
        result = compare_video(args.records, args.checkpoint, args.split, args.mask)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
