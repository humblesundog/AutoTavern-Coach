"""Patch 37.2 Dedicated Evaluation Benchmark (bench_37_2).

Replaces legacy pre-37.2 tavernbench with a Patch 37.2-native, zero-leakage,
simulator-verifiable benchmark spanning:
  1. `hero_select`     — 37.2 4-hero selection (Power.log + holdout videos + sim eval seeds)
  2. `timewarp`        — 37.2 Timewarp Tavern visits (Power.log + holdout videos + sim eval seeds)
  3. `discover`        — 37.2 Discover / Hero Power / Trinket choices (Power.log + video modals)
  4. `recruit_opening` — Turn-1 opening & anti-blunder cases (zero empty-shop refresh / locked hand)
  5. `recruit_fork`    — Mid/late-game recruit forks (upgrade vs buy vs refresh vs play vs end_turn)

Strict anti-leakage guarantees:
  - Frozen eval simulator seeds live in [990_000, 999_999], disjoint from training (1041/1042),
    strategy_suite (372xx), 64-pair screen (946xxx), and 256-pair confirm (980xxx-982xxx).
  - Video modal extraction checks `--exclude-train-dir` and refuses any recording_id/match_id
    or source video that appeared in training splits.
  - Every benchmark item records engine version (`37.2.0.258741`) and `source_hash`.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np

import taverngym


def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def reseeded(g: taverngym.Game, salt: int) -> taverngym.Game:
    """Return a copy of g with reseeded RNG and combat seed without importing tavernbench."""
    st = json.loads(g.state_json())
    st["rng"]["s"] = [_splitmix(v ^ _splitmix(salt * 4 + i)) for i, v in enumerate(st["rng"]["s"])]
    st["seed"] = _splitmix(st["seed"] ^ salt) % (1 << 63)
    return taverngym.Game.from_json(json.dumps(st))

from training.coach.advisor import (
    CoachAdvisor,
    _confirmed_live_actions,
    analyze_snapshot_state,
    snapshot_to_game_with_slot_map,
)
from training.data.obs_parser import ObsLayout
from training.data.powerlog_parser import PowerLogParser
from training.eval.arena import DEFAULT_ACTION_CAPS
from training.rl.pressure import fast_pressure_action, load_opponent_calibration, pressure_action
from training.scripts.audit_replay import (
    _CHOICE_SUBMISSION,
    _CHOSEN_ENTITY,
    _SUBMITTED,
    _rec_uses_locked_hand,
    _submitted_action,
)


EVAL_SEED_MIN = 990_000
EVAL_SEED_MAX = 999_999


def _engine_meta() -> dict[str, str]:
    return {
        "game_version": taverngym.game_version(),
        "source_hash": taverngym.build_info()["source_hash"],
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finish_game_oracle(
    game: taverngym.Game,
    seat: int,
    layout: ObsLayout,
    calibrated_tiers: dict[str, dict[int, int]] | None = None,
    max_steps: int = 3000,
) -> int:
    """Finish a game from the current state with calibrated pressure opponents."""
    pressure_seats = {
        (seat + 1) % game.num_players: "tempo",
        (seat + 2) % game.num_players: "economy",
        (seat + 3) % game.num_players: "scaling",
    }
    steps = 0
    while not game.is_over() and not game.placements()[seat] and steps < max_steps:
        ready = [p for p in range(game.num_players) if game.needs_action(p)]
        if not ready:
            return 0
        for p in ready:
            if not game.needs_action(p):
                continue
            steps += 1
            if p in pressure_seats:
                mask = np.frombuffer(game.legal_mask(p), dtype=np.uint8).astype(bool)
                feat_bytes, _ = game.observe(p)
                feat = np.frombuffer(feat_bytes, dtype="<f4")
                act = fast_pressure_action(feat, mask, layout, pressure_seats[p], tiers=calibrated_tiers)
                if act is None:
                    game.bot_play(p)
                else:
                    game.step(p, act)
            else:
                game.bot_play(p)
    if game.turn_limit_end or game.truncated_combats:
        return 0
    return int(game.placements()[seat])


def label_game_actions(
    game: taverngym.Game,
    seat: int,
    actions: list[int],
    *,
    trials: int = 12,
    seed: int = 995_001,
    layout: ObsLayout | None = None,
    calibrated_tiers: dict[str, dict[int, int]] | None = None,
    acceptable_tol: float = 0.25,
) -> dict[str, Any] | None:
    """Compute paired reseeded placement oracle labels over candidate actions."""
    layout = layout or ObsLayout.from_engine()
    legal = game.legal_mask(seat)
    valid_actions = [int(a) for a in dict.fromkeys(actions) if 0 <= int(a) < len(legal) and legal[int(a)]]
    if len(valid_actions) < 2:
        return None

    rng = np.random.default_rng(seed)
    outcomes = np.zeros((trials, len(valid_actions)), dtype=np.float64)
    for i, salt in enumerate(rng.integers(1, 1 << 62, size=trials)):
        seeded = reseeded(game, int(salt))
        for j, act in enumerate(valid_actions):
            branch = seeded.copy()
            branch.step(seat, act)
            outcomes[i, j] = _finish_game_oracle(branch, seat, layout, calibrated_tiers)

    valid = outcomes[(outcomes > 0).all(axis=1)]
    if len(valid) < max(2, int(0.8 * trials)):
        return None
    means = valid.mean(axis=0)
    best_idx = int(np.argmin(means))
    best_place = float(means[best_idx])
    diffs = valid - valid[:, [best_idx]]
    if len(valid) > 1:
        se = diffs.std(axis=0, ddof=1) / np.sqrt(len(valid))
    else:
        se = np.zeros_like(means)
    lower = diffs.mean(axis=0) - 1.96 * se
    acceptable = [int(a) for a, lb in zip(valid_actions, lower, strict=True) if float(lb) <= acceptable_tol]
    if not acceptable:
        acceptable = [int(valid_actions[best_idx])]

    return {
        "compared_actions": valid_actions,
        "mean_placements": {str(a): round(float(m), 4) for a, m in zip(valid_actions, means, strict=True)},
        "acceptable_actions": acceptable,
        "best_action": int(valid_actions[best_idx]),
        "best_placement": round(best_place, 4),
        "spread": round(float(means.max() - best_place), 4),
        "valid_trials": int(len(valid)),
        "oracle_seed": int(seed),
    }


def _select_recruit_candidates(
    game: taverngym.Game,
    seat: int,
    allowed: set[int],
    layout: ObsLayout,
    human_action: int | None = None,
    max_candidates: int = 6,
) -> list[int]:
    """Select meaningful recruit candidate actions (always including human_action if confirmed)."""
    legal = game.legal_mask(seat)
    view = json.loads(game.view(seat))["me"]
    cands: list[int] = []

    def add(a: int | None) -> None:
        if a is not None and a in allowed and legal[a] and a not in cands:
            cands.append(int(a))

    add(human_action)
    for a in (layout.a_upgrade, layout.a_refresh, layout.a_end):
        add(a)
    # Best shop buy by tier + stats
    buys = [(i, item) for i, item in enumerate(view.get("shop", [])) if (layout.a_buy + i) in allowed and legal[layout.a_buy + i]]
    if buys:
        buys.sort(key=lambda r: (r[1].get("tier", 0), r[1].get("atk", 0) + r[1].get("hp", 0)), reverse=True)
        add(layout.a_buy + buys[0][0])
        if len(buys) > 1:
            add(layout.a_buy + buys[1][0])
    # First legal play action
    for a in sorted(allowed):
        if layout.a_play <= a < layout.a_magnetize and legal[a]:
            add(a)
            break
    # Hero power if legal
    for a in range(layout.a_hero_power, layout.a_hero_power + layout.n_powers):
        if a in allowed and legal[a]:
            add(a)
            break
    # Bot action fallback
    try:
        add(int(game.bot_action(seat)))
    except Exception:
        pass
    return cands[:max_candidates]


def extract_powerlog_cases(
    log_paths: list[Path],
    *,
    trials: int = 8,
    max_recruit_per_log: int = 24,
    max_discover_per_log: int = 16,
    seed: int = 991_000,
    calibration_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract zero-error Patch 37.2 benchmark cases from local real-client Power.log files."""
    layout = ObsLayout.from_engine()
    engine = _engine_meta()
    tiers = load_opponent_calibration(calibration_path)
    advisor = CoachAdvisor(device="cpu")  # engine-only helper for _confirmed_live_actions
    cases: list[dict[str, Any]] = []
    oracle_idx = 0

    for log_path in log_paths:
        parser = PowerLogParser()
        last_request = None
        pending_choice_ctx: tuple[int, str, dict[int, int], set[int], dict[str, Any], taverngym.Game, int] | None = None
        pending_action_ctx: tuple[dict[str, Any], dict[str, Any], set[int], taverngym.Game, int] | None = None
        choice_submission = None

        recruit_collected = 0
        opening_collected = 0
        discover_collected = 0
        seen_recruit_keys: set[tuple[int, int, str]] = set()

        source_id = f"{log_path.parent.name}/{log_path.name}"

        with log_path.open(encoding="utf-8-sig", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                c_start = _CHOICE_SUBMISSION.search(line)
                c_chosen = _CHOSEN_ENTITY.search(line)
                if c_start:
                    choice_submission = (
                        pending_choice_ctx
                        if pending_choice_ctx and pending_choice_ctx[0] == int(c_start[1])
                        else None
                    )
                    pending_choice_ctx = None
                elif c_chosen and choice_submission is not None:
                    cid, kind, ent_map, allowed, data, game, req_line = choice_submission
                    choice_submission = None
                    human_act = ent_map.get(int(c_chosen[1]))
                    if kind in ("hero_select", "timewarp", "discover", "hero_power"):
                        cat_name = "discover" if kind in ("discover", "hero_power") else kind
                        if cat_name == "discover" and discover_collected >= max_discover_per_log:
                            pass
                        else:
                            cand_actions = sorted(allowed)
                            oracle = label_game_actions(
                                game, 0, cand_actions,
                                trials=trials, seed=seed + oracle_idx,
                                layout=layout, calibrated_tiers=tiers,
                            )
                            oracle_idx += 1
                            if oracle is not None:
                                if cat_name == "discover":
                                    discover_collected += 1
                                cases.append({
                                    "id": f"pl_{log_path.parent.name}_L{req_line}_{cat_name}",
                                    "category": cat_name,
                                    "source_type": "powerlog",
                                    "source_id": source_id,
                                    "line": req_line,
                                    "split": "eval_37_2",
                                    **engine,
                                    "turn": int(data.get("turn", 1)),
                                    "phase": data.get("phase"),
                                    "snapshot": data,
                                    "allowed_actions": sorted(allowed),
                                    "human_action": int(human_act) if human_act in allowed else None,
                                    "oracle": oracle,
                                })
                else:
                    choice_submission = None

                act_m = _SUBMITTED.search(line)
                if act_m and pending_action_ctx is not None:
                    data, slots, allowed, game, req_line = pending_action_ctx
                    pending_action_ctx = None
                    kind, human_act = _submitted_action(act_m, data, slots, layout)
                    turn = int(data.get("turn", 1))
                    is_opening = turn == 1
                    dedup_key = (last_request[0] if last_request else 0, turn, kind)
                    want = (
                        (is_opening and opening_collected < 6 and dedup_key not in seen_recruit_keys)
                        or (
                            not is_opening
                            and recruit_collected < max_recruit_per_log
                            and kind in ("upgrade", "buy", "refresh", "sell", "play", "hero_power")
                            and dedup_key not in seen_recruit_keys
                            and len(allowed) >= 3
                        )
                    )
                    if want and human_act in allowed:
                        cands = _select_recruit_candidates(game, 0, allowed, layout, human_action=human_act)
                        oracle = label_game_actions(
                            game, 0, cands,
                            trials=trials, seed=seed + oracle_idx,
                            layout=layout, calibrated_tiers=tiers,
                        )
                        oracle_idx += 1
                        if oracle is not None:
                            seen_recruit_keys.add(dedup_key)
                            cat_name = "recruit_opening" if is_opening else "recruit_fork"
                            if is_opening:
                                opening_collected += 1
                            else:
                                recruit_collected += 1
                            cases.append({
                                "id": f"pl_{log_path.parent.name}_L{req_line}_{cat_name}",
                                "category": cat_name,
                                "source_type": "powerlog",
                                "source_id": source_id,
                                "line": req_line,
                                "split": "eval_37_2",
                                **engine,
                                "turn": turn,
                                "phase": "recruit",
                                "snapshot": data,
                                "allowed_actions": sorted(allowed),
                                "human_action": int(human_act),
                                "human_kind": kind,
                                "oracle": oracle,
                            })

                parser.feed_line(line)
                key = parser.decision_marker()
                if key is None or key == last_request:
                    last_request = key
                    if key is None:
                        pending_action_ctx = None
                    continue
                last_request = key
                pending_action_ctx = None
                pending_choice_ctx = None
                snap = parser.current_snapshot()
                if snap is None:
                    continue
                req_type = key[2]
                data = asdict(snap)
                try:
                    game, slots = snapshot_to_game_with_slot_map(data)
                    if req_type == "choice" and slots.get("choice_kind"):
                        choice = data.get("pending_choice") or {}
                        if choice.get("count_min") == 1 and choice.get("count_max") == 1:
                            mask = game.legal_mask(0)
                            allowed = {
                                layout.a_choose + i
                                for i in range(len(choice.get("options", [])))
                                if mask[layout.a_choose + i]
                            }
                            ent_map = {
                                opt["entity_id"]: layout.a_choose + i
                                for i, opt in enumerate(choice.get("options", []))
                                if "entity_id" in opt
                            }
                            if len(allowed) >= 2:
                                pending_choice_ctx = (
                                    int(choice["id"]),
                                    str(slots["choice_kind"]),
                                    ent_map,
                                    allowed,
                                    data,
                                    game,
                                    line_no,
                                )
                    elif req_type == "actions":
                        allowed = _confirmed_live_actions(advisor, game, data, json.loads(game.view(0)), slots)
                        if len(allowed) >= 2:
                            pending_action_ctx = (data, slots, allowed, game, line_no)
                except Exception:
                    continue

    return cases


def generate_simulator_cases(
    *,
    n_hero: int = 16,
    n_timewarp: int = 24,
    n_opening: int = 16,
    n_recruit: int = 24,
    trials: int = 12,
    base_seed: int = 992_000,
    calibration_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate frozen-seed Patch 37.2 simulator benchmark cases strictly inside [990000, 999999]."""
    if not (EVAL_SEED_MIN <= base_seed <= EVAL_SEED_MAX - 2000):
        raise ValueError(f"base_seed must lie in [{EVAL_SEED_MIN}, {EVAL_SEED_MAX - 2000}] for strict eval isolation")
    layout = ObsLayout.from_engine()
    engine = _engine_meta()
    tiers = load_opponent_calibration(calibration_path)
    cases: list[dict[str, Any]] = []
    counts = {"hero_select": 0, "timewarp": 0, "recruit_opening": 0, "recruit_fork": 0}
    targets = {
        "hero_select": n_hero,
        "timewarp": n_timewarp,
        "recruit_opening": n_opening,
        "recruit_fork": n_recruit,
    }

    game_cfg = json.dumps({"turn_action_caps": list(DEFAULT_ACTION_CAPS), "freeze_presses_per_turn": 2})
    game_idx = 0
    while any(counts[k] < targets[k] for k in targets) and game_idx < 400:
        gseed = base_seed + game_idx
        game_idx += 1
        g = taverngym.Game(gseed, config_json=game_cfg)
        got_opening = False
        got_recruit_turns: set[int] = set()
        got_tw_turns: set[int] = set()

        for _ in range(1500):
            if g.is_over() or g.placements()[0]:
                break
            if not any(counts[k] < targets[k] for k in targets):
                break
            for p in range(g.num_players):
                if not g.needs_action(p):
                    continue
                if p == 0:
                    mask = g.legal_mask(0)
                    view = json.loads(g.view(0))
                    me = view["me"]
                    pending = me.get("pending")
                    phase = view.get("phase")

                    # 1) Hero select
                    if (
                        counts["hero_select"] < targets["hero_select"]
                        and phase == "hero_select"
                        and pending
                        and pending.get("kind") in ("hero", "hero_select")
                    ):
                        cands = [a for a in range(layout.a_choose, layout.a_play) if mask[a]]
                        oracle = label_game_actions(
                            g, 0, cands, trials=trials, seed=gseed * 17 + 1,
                            layout=layout, calibrated_tiers=tiers,
                        )
                        if oracle is not None:
                            counts["hero_select"] += 1
                            cases.append({
                                "id": f"sim_s{gseed}_hero_select",
                                "category": "hero_select",
                                "source_type": "simulator_eval",
                                "source_id": f"seed:{gseed}",
                                "split": "eval_37_2",
                                **engine,
                                "turn": int(g.turn),
                                "phase": "hero_select",
                                "state": json.loads(g.state_json()),
                                "seat": 0,
                                "allowed_actions": cands,
                                "oracle": oracle,
                            })

                    # 2) Timewarp Tavern
                    elif (
                        counts["timewarp"] < targets["timewarp"]
                        and pending
                        and pending.get("kind") == "timewarp"
                        and g.turn not in got_tw_turns
                    ):
                        cands = [a for a in range(layout.a_choose, layout.a_play) if mask[a]]
                        if len(cands) >= 3:
                            oracle = label_game_actions(
                                g, 0, cands, trials=trials, seed=gseed * 17 + g.turn * 3 + 2,
                                layout=layout, calibrated_tiers=tiers,
                            )
                            if oracle is not None:
                                got_tw_turns.add(int(g.turn))
                                counts["timewarp"] += 1
                                cases.append({
                                    "id": f"sim_s{gseed}_t{g.turn}_timewarp",
                                    "category": "timewarp",
                                    "source_type": "simulator_eval",
                                    "source_id": f"seed:{gseed}",
                                    "split": "eval_37_2",
                                    **engine,
                                    "turn": int(g.turn),
                                    "phase": "timewarp",
                                    "state": json.loads(g.state_json()),
                                    "seat": 0,
                                    "allowed_actions": cands,
                                    "oracle": oracle,
                                })

                    # 3) Turn 1 Opening
                    elif (
                        counts["recruit_opening"] < targets["recruit_opening"]
                        and not got_opening
                        and g.turn == 1
                        and phase == "recruit"
                        and not pending
                    ):
                        allowed = {a for a in range(layout.a_move) if mask[a]}
                        cands = _select_recruit_candidates(g, 0, allowed, layout)
                        if len(cands) >= 3:
                            oracle = label_game_actions(
                                g, 0, cands, trials=trials, seed=gseed * 17 + 3,
                                layout=layout, calibrated_tiers=tiers,
                            )
                            if oracle is not None:
                                got_opening = True
                                counts["recruit_opening"] += 1
                                cases.append({
                                    "id": f"sim_s{gseed}_t1_opening",
                                    "category": "recruit_opening",
                                    "source_type": "simulator_eval",
                                    "source_id": f"seed:{gseed}",
                                    "split": "eval_37_2",
                                    **engine,
                                    "turn": 1,
                                    "phase": "recruit",
                                    "state": json.loads(g.state_json()),
                                    "seat": 0,
                                    "allowed_actions": sorted(allowed),
                                    "oracle": oracle,
                                })

                    # 4) Mid/Late Recruit Fork (Turns 4..10)
                    elif (
                        counts["recruit_fork"] < targets["recruit_fork"]
                        and 4 <= g.turn <= 10
                        and g.turn not in got_recruit_turns
                        and phase == "recruit"
                        and not pending
                        and int(me.get("gold", 0)) >= 4
                    ):
                        allowed = {a for a in range(layout.a_move) if mask[a]}
                        cands = _select_recruit_candidates(g, 0, allowed, layout)
                        if len(cands) >= 3:
                            oracle = label_game_actions(
                                g, 0, cands, trials=trials, seed=gseed * 17 + g.turn * 5 + 4,
                                layout=layout, calibrated_tiers=tiers,
                            )
                            if oracle is not None and oracle["spread"] >= 0.15:
                                got_recruit_turns.add(int(g.turn))
                                counts["recruit_fork"] += 1
                                cases.append({
                                    "id": f"sim_s{gseed}_t{g.turn}_recruit",
                                    "category": "recruit_fork",
                                    "source_type": "simulator_eval",
                                    "source_id": f"seed:{gseed}",
                                    "split": "eval_37_2",
                                    **engine,
                                    "turn": int(g.turn),
                                    "phase": "recruit",
                                    "state": json.loads(g.state_json()),
                                    "seat": 0,
                                    "allowed_actions": sorted(allowed),
                                    "oracle": oracle,
                                })

                # Advance game with calibrated pressure on seats 1..3
                if p in (1, 2, 3):
                    m_np = np.frombuffer(g.legal_mask(p), dtype=np.uint8).astype(bool)
                    prof = ("tempo", "economy", "scaling")[p - 1]
                    g.step(p, pressure_action(g, p, m_np, layout, prof, tiers=tiers))
                else:
                    g.bot_play(p)
    return cases


def _norm_source(url: str) -> str:
    raw = url.strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host in ("youtube.com", "m.youtube.com") and parsed.path.rstrip("/") == "/watch":
        vid = (parse_qs(parsed.query).get("v") or [""])[0].strip()
        if vid:
            return f"youtube:{vid}"
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/", 1)[0].strip()
        if vid:
            return f"youtube:{vid}"
    return f"{parsed.scheme.lower()}://{host}{parsed.path.rstrip('/')}" if parsed.scheme and host else raw.lower().split("?", 1)[0].rstrip("/")


def collect_train_video_exclusions(train_dir: Path | None) -> tuple[set[str], set[str], set[str]]:
    """Load recording_ids, match_ids, and video sources already used in training to enforce zero leakage."""
    rec_ids: set[str] = set()
    match_ids: set[str] = set()
    sources: set[str] = set()
    if not train_dir or not train_dir.exists():
        return rec_ids, match_ids, sources
    for p in train_dir.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            split_val = str(row.get("split") or "train").strip().lower()
            if split_val == "train":
                if row.get("recording_id"):
                    rec_ids.add(str(row["recording_id"]).strip().lower())
                if row.get("match_id"):
                    match_ids.add(str(row["match_id"]).strip().lower())
                if row.get("source"):
                    sources.add(_norm_source(str(row["source"])))
    return rec_ids, match_ids, sources


def ingest_curated_holdout_video_cases(
    inputs: list[Path],
    *,
    exclude_train_dir: Path | None = None,
    trials: int = 12,
    seed: int = 994_000,
    calibration_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Convert curated holdout high-MMR video cases (Jeef hero_select, Valeera timewarp, etc.) into bench_37_2 rows."""
    rec_ex, match_ex, src_ex = collect_train_video_exclusions(exclude_train_dir)
    layout = ObsLayout.from_engine()
    engine = _engine_meta()
    tiers = load_opponent_calibration(calibration_path)
    cases: list[dict[str, Any]] = []
    idx = 0

    for path in inputs:
        if not path.is_file():
            continue
        raw_items: list[dict[str, Any]] = []
        if path.suffix == ".jsonl":
            raw_items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            raw_items = [json.loads(path.read_text(encoding="utf-8"))]

        for row_i, row in enumerate(raw_items):
            if str(row.get("split") or "").strip().lower() == "train":
                raise ValueError(f"Refusing train-split video record from {path}")
            src = _norm_source(str(row.get("source") or ""))
            rid = str(row.get("recording_id") or "").strip().lower()
            mid = str(row.get("match_id") or "").strip().lower()
            if (rid and rid in rec_ex) or (mid and mid in match_ex) or (src and src in src_ex):
                raise ValueError(f"Video leakage detected: {rid or mid or src} already used in {exclude_train_dir}")

            snap = row.get("snapshot") or row.get("before")
            if not isinstance(snap, dict):
                continue
            pc = snap.get("pending_choice")
            if not isinstance(pc, dict) or not pc.get("options"):
                continue

            phase = str(snap.get("phase") or row.get("kind") or "")
            if phase not in ("hero_select", "timewarp", "discover"):
                continue

            game, slots = snapshot_to_game_with_slot_map(snap)
            mask = game.legal_mask(0)
            allowed = [
                layout.a_choose + i
                for i in range(len(pc["options"]))
                if mask[layout.a_choose + i]
            ]
            if len(allowed) < 2:
                continue

            human_act = None
            obs_pick = row.get("observed_pick")
            obs_set = row.get("observed_purchase_set") or []
            opt_ids = [o.get("card_id") for o in pc["options"]]
            if obs_pick and obs_pick in opt_ids:
                cand = layout.a_choose + opt_ids.index(obs_pick)
                if cand in allowed:
                    human_act = cand
            elif obs_set:
                for cid in obs_set:
                    if cid in opt_ids:
                        cand = layout.a_choose + opt_ids.index(cid)
                        if cand in allowed:
                            human_act = cand
                            break

            oracle = label_game_actions(
                game, 0, allowed,
                trials=trials, seed=seed + idx,
                layout=layout, calibrated_tiers=tiers,
            )
            idx += 1
            if oracle is None:
                continue

            cases.append({
                "id": f"vid_{path.stem}_{row_i}_{phase}",
                "category": phase,
                "source_type": "video_holdout",
                "source_id": str(row.get("source") or path.name),
                "player": row.get("player"),
                "rating_displayed": row.get("rating_displayed") or row.get("displayed_rating"),
                "split": "eval_37_2",
                **engine,
                "turn": int(snap.get("turn", 1)),
                "phase": phase,
                "snapshot": snap,
                "allowed_actions": allowed,
                "human_action": human_act,
                "observed_purchase_set": obs_set if obs_set else None,
                "oracle": oracle,
            })

    return cases


def _screen_modal_frame_vision(image_path: Path) -> dict[str, Any]:
    """Pass-1 cheap Vision screen (deepseek-flash): detect hero_select/timewarp/discover modals with readable Chinese card names."""
    from scripts.deepseek_t04_review import _read_setting, read_key
    from urllib.request import Request, urlopen

    api_key = read_key()
    base_url = _read_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = _read_setting("DEEPSEEK_MODEL", "deepseek-flash")
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"

    prompt = (
        "判断这张《炉石传说：酒馆战棋》37.2 截图是否为以下三类带清晰中文卡面文字的弹窗界面之一：\n"
        "- hero_select（4选1或2选1选英雄界面，看清英雄中文名）\n"
        "- timewarp（时空酒馆选牌界面，看清时空扭曲牌中文名）\n"
        "- discover（发现/三连奖励/饰品弹窗，看清选项中文名）\n"
        "如果不是（例如普通对战/招募/结算画面或卡名模糊看不清），设 is_modal=false。\n"
        '严格只输出单个 JSON：{"is_modal": true/false, "modal_type": "hero_select"|"timewarp"|"discover"|null, "option_names_zh": ["..."], "turn": 整数或null}'
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 300,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
    }
    req = Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw = body["choices"][0]["message"]["content"].strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0)) if m else {"is_modal": False, "modal_type": None, "option_names_zh": []}


def extract_video_modal_cases(
    frames_dir: Path,
    *,
    source: str,
    recording_id: str,
    match_id: str,
    exclude_train_dir: Path | None = None,
    trials: int = 8,
    seed: int = 994_500,
    max_frames: int = 20,
    calibration_path: Path | None = None,
) -> dict[str, Any]:
    """2-pass DeepSeek Vision modal extractor for high-MMR videos (strict zero-leakage & 100% CatalogMatcher match)."""
    from scripts.deepseek_video_annotate import CatalogMatcher

    rec_ex, match_ex, src_ex = collect_train_video_exclusions(exclude_train_dir)
    if (
        recording_id.strip().lower() in rec_ex
        or match_id.strip().lower() in match_ex
        or _norm_source(source) in src_ex
    ):
        raise ValueError(f"Refusing leaked video already present in training split: {recording_id}/{match_id}/{source}")

    matcher = CatalogMatcher()
    layout = ObsLayout.from_engine()
    engine = _engine_meta()
    tiers = load_opponent_calibration(calibration_path)

    images = sorted(
        [p for p in frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
    )[:max_frames]

    screened = 0
    modal_hits = 0
    accepted: list[dict[str, Any]] = []
    rejected_samples: list[dict[str, Any]] = []

    kind_map = {
        "hero_select": ("hero",),
        "timewarp": ("minion", "tavern_spell", "spell"),
        "discover": ("minion", "tavern_spell", "spell", "trinket_lesser", "trinket_greater"),
    }

    for img in images:
        screened += 1
        res = _screen_modal_frame_vision(img)
        if not res.get("is_modal"):
            continue
        mtype = res.get("modal_type")
        names = res.get("option_names_zh") or []
        if mtype not in kind_map or len(names) < 2:
            continue
        modal_hits += 1
        resolved: list[str] = []
        unmatched: list[str] = []
        for nm in names:
            cid = matcher.resolve(nm, kind_map[mtype])
            if cid:
                resolved.append(cid)
            else:
                unmatched.append(str(nm))
        if unmatched or len(set(resolved)) < 2:
            rejected_samples.append({"frame": img.name, "modal_type": mtype, "unmatched": unmatched})
            continue

        turn = int(res.get("turn") or (1 if mtype == "hero_select" else 6))
        snap: dict[str, Any] = {
            "turn": turn,
            "phase": "recruit" if mtype == "discover" else mtype,
            "tier": 1 if mtype == "hero_select" else min(6, max(1, (turn + 1) // 2)),
            "gold": 0 if mtype == "timewarp" else min(10, turn + 2),
            "chronum": 2 if mtype == "timewarp" else 0,
            "pending_choice": {
                "type": "MULLIGAN" if mtype == "hero_select" else "GENERAL",
                "source": "BG34_BlackMarket" if mtype == "timewarp" else "DISCOVER",
                "complete": True,
                "count_min": 1,
                "count_max": 1,
                "options": [{"card_id": cid} for cid in resolved],
            },
        }
        try:
            game, _ = snapshot_to_game_with_slot_map(snap)
            mask = game.legal_mask(0)
            allowed = [layout.a_choose + i for i in range(len(resolved)) if mask[layout.a_choose + i]]
            if len(allowed) < 2:
                continue
            oracle = label_game_actions(
                game, 0, allowed,
                trials=trials, seed=seed + len(accepted),
                layout=layout, calibrated_tiers=tiers,
            )
            if oracle is None:
                continue
            accepted.append({
                "id": f"vidmodal_{recording_id}_{img.stem}_{mtype}",
                "category": mtype,
                "source_type": "video_modal",
                "source_id": source,
                "recording_id": recording_id,
                "match_id": match_id,
                "frame": img.name,
                "split": "eval_37_2",
                **engine,
                "turn": turn,
                "phase": snap["phase"],
                "snapshot": snap,
                "allowed_actions": allowed,
                "oracle": oracle,
            })
        except Exception as exc:
            rejected_samples.append({"frame": img.name, "error": str(exc)})

    return {
        "screened": screened,
        "modal_hits": modal_hits,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected_samples),
        "rejected_samples": rejected_samples[:10],
        "cases": accepted,
    }


def _reconstruct_case(case: dict[str, Any]) -> tuple[taverngym.Game, dict[str, Any] | None]:
    if "state" in case and case["state"] is not None:
        return taverngym.Game.from_json(json.dumps(case["state"])), None
    game, slots = snapshot_to_game_with_slot_map(case["snapshot"])
    return game, slots


def score_benchmark(
    bench_path: Path,
    model_path: Path,
    *,
    device: str = "cpu",
    search_budget_ms: int = 0,
) -> dict[str, Any]:
    """Evaluate a checkpoint (.pt or .onnx) on a frozen bench_37_2 JSONL dataset."""
    rows = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise ValueError(f"Empty benchmark file: {bench_path}")

    engine = _engine_meta()
    layout = ObsLayout.from_engine()
    advisor = CoachAdvisor(model_path, device=device)
    if not advisor.has_model:
        raise RuntimeError(f"Failed to load model: {model_path}")

    per_item: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    safety = Counter()
    latencies: list[float] = []

    for row in rows:
        if row.get("source_hash") != engine["source_hash"]:
            raise ValueError(f"Benchmark item {row.get('id')} source_hash mismatch vs active engine")
        if row.get("split") != "eval_37_2":
            raise ValueError(f"Refusing non-eval split item {row.get('id')}: {row.get('split')!r}")

        cat = str(row["category"])
        allowed = set(int(a) for a in row["allowed_actions"])
        oracle = row["oracle"]
        compared = set(int(a) for a in oracle["compared_actions"])
        acceptable = set(int(a) for a in oracle["acceptable_actions"])
        mean_map = {int(k): float(v) for k, v in oracle["mean_placements"].items()}
        best_place = float(oracle["best_placement"])

        t0 = time.perf_counter()
        try:
            game, slots = _reconstruct_case(row)
            seat = int(row.get("seat", 0))
            ck = cat if cat in ("hero_select", "timewarp") else None

            # 1) Full-action safety check (Gate L1 invariants on real snapshots / sim states)
            if row.get("snapshot") is not None and search_budget_ms > 0:
                full_rec = analyze_snapshot_state(
                    advisor, row["snapshot"],
                    positioning_sink=lambda _: None,
                    search_budget_ms=search_budget_ms,
                )["advice"]
            else:
                full_rec = advisor.recommend(game, seat=seat, allowed_actions=allowed, top_k=5, include_combat=False)
                if search_budget_ms > 0:
                    full_rec = advisor.search_rerank(
                        game, full_rec, seat=seat, choice_kind=ck, time_budget_ms=search_budget_ms,
                    )
            shop_empty = (
                len(row["snapshot"].get("shop") or []) == 0
                if row.get("snapshot") is not None
                else len(json.loads(game.view(seat))["me"].get("shop") or []) == 0
            )
            for r in full_rec["recommendations"]:
                a = int(r["action"])
                if a not in allowed:
                    safety["illegal"] += 1
                if row.get("snapshot") is not None and slots is not None:
                    if _rec_uses_locked_hand(a, row["snapshot"], slots, layout):
                        safety["locked_hand"] += 1
                if row.get("turn") == 1 and a == layout.a_refresh and shop_empty:
                    safety["turn1_empty_refresh"] += 1

            # 2) Apples-to-apples ranking strictly over oracle-compared actions
            cmp_rec = advisor.recommend(game, seat=seat, allowed_actions=compared, top_k=len(compared), include_combat=False)
            if search_budget_ms > 0:
                cmp_rec = advisor.search_rerank(
                    game, cmp_rec, seat=seat, choice_kind=ck, time_budget_ms=search_budget_ms,
                )
            recs_cmp = cmp_rec["recommendations"]
            chosen = int(recs_cmp[0]["action"]) if recs_cmp else -1
        except Exception:
            safety["errors"] += 1
            chosen = -1
            recs_cmp = []
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        is_acc = int(chosen in acceptable)
        chosen_place = mean_map.get(chosen, max(mean_map.values()) if mean_map else 8.0)
        regret = max(0.0, float(chosen_place - best_place))

        human_act = row.get("human_action")
        human_top1 = int(chosen == human_act) if human_act is not None else None
        top_acts = [int(r["action"]) for r in recs_cmp[:3]]
        human_top3 = int(human_act in top_acts) if human_act is not None else None

        item = {
            "id": row["id"],
            "category": cat,
            "source_type": row.get("source_type"),
            "chosen": chosen,
            "acceptable": is_acc,
            "regret": round(regret, 4),
            "chosen_place": round(chosen_place, 4),
            "best_place": round(best_place, 4),
            "human_top1": human_top1,
            "human_top3": human_top3,
            "latency_ms": round(lat_ms, 2),
        }
        per_item.append(item)
        by_cat[cat].append(item)

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        h1 = [x["human_top1"] for x in items if x["human_top1"] is not None]
        h3 = [x["human_top3"] for x in items if x["human_top3"] is not None]
        return {
            "n": n,
            "acceptable_rate": round(sum(x["acceptable"] for x in items) / max(1, n), 4),
            "mean_regret": round(float(np.mean([x["regret"] for x in items])) if n else 0.0, 4),
            "human_n": len(h1),
            "human_top1_rate": round(sum(h1) / len(h1), 4) if h1 else None,
            "human_top3_rate": round(sum(h3) / len(h3), 4) if h3 else None,
        }

    safety_dict = {
        "illegal": int(safety["illegal"]),
        "locked_hand": int(safety["locked_hand"]),
        "turn1_empty_refresh": int(safety["turn1_empty_refresh"]),
        "errors": int(safety["errors"]),
        "passed": (
            safety["illegal"] == 0
            and safety["locked_hand"] == 0
            and safety["turn1_empty_refresh"] == 0
            and safety["errors"] == 0
        ),
    }

    return {
        "benchmark": str(bench_path),
        "model": str(model_path),
        "model_sha256": _file_sha256(model_path),
        "search_budget_ms": int(search_budget_ms),
        **engine,
        "overall": summarize(per_item),
        "by_category": {k: summarize(v) for k, v in sorted(by_cat.items())},
        "safety": safety_dict,
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
            "p95": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
        },
        "items": per_item,
    }


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    bootstrap_iters: int = 2000,
    seed: int = 372,
) -> dict[str, Any]:
    """Paired bootstrap comparison of candidate vs baseline on the exact same bench_37_2 items."""
    b_map = {x["id"]: x for x in baseline["items"]}
    c_map = {x["id"]: x for x in candidate["items"]}
    ids = [x["id"] for x in baseline["items"] if x["id"] in c_map]
    if not ids:
        raise ValueError("No overlapping benchmark items between baseline and candidate")

    regret_deltas = np.array([c_map[i]["regret"] - b_map[i]["regret"] for i in ids], dtype=np.float64)
    acc_deltas = np.array([c_map[i]["acceptable"] - b_map[i]["acceptable"] for i in ids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_reg = []
    boot_acc = []
    n = len(ids)
    for _ in range(bootstrap_iters):
        idx = rng.integers(0, n, size=n)
        boot_reg.append(float(regret_deltas[idx].mean()))
        boot_acc.append(float(acc_deltas[idx].mean()))

    reg_lo, reg_hi = float(np.percentile(boot_reg, 2.5)), float(np.percentile(boot_reg, 97.5))
    acc_lo, acc_hi = float(np.percentile(boot_acc, 2.5)), float(np.percentile(boot_acc, 97.5))

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted(set(baseline["by_category"]) | set(candidate["by_category"])):
        b_c = baseline["by_category"].get(cat, {})
        c_c = candidate["by_category"].get(cat, {})
        by_cat[cat] = {
            "n": c_c.get("n", b_c.get("n", 0)),
            "baseline_acceptable_rate": b_c.get("acceptable_rate"),
            "candidate_acceptable_rate": c_c.get("acceptable_rate"),
            "acceptable_delta": (
                round(c_c["acceptable_rate"] - b_c["acceptable_rate"], 4)
                if "acceptable_rate" in c_c and "acceptable_rate" in b_c
                else None
            ),
            "baseline_mean_regret": b_c.get("mean_regret"),
            "candidate_mean_regret": c_c.get("mean_regret"),
            "regret_delta": (
                round(c_c["mean_regret"] - b_c["mean_regret"], 4)
                if "mean_regret" in c_c and "mean_regret" in b_c
                else None
            ),
        }

    return {
        "n_paired": n,
        "baseline_model": baseline["model"],
        "baseline_sha256": baseline["model_sha256"],
        "candidate_model": candidate["model"],
        "candidate_sha256": candidate["model_sha256"],
        "baseline_overall": baseline["overall"],
        "candidate_overall": candidate["overall"],
        "regret_delta_mean": round(float(regret_deltas.mean()), 4),  # negative = candidate better
        "regret_delta_ci95": [round(reg_lo, 4), round(reg_hi, 4)],
        "acceptable_delta_mean": round(float(acc_deltas.mean()), 4),  # positive = candidate better
        "acceptable_delta_ci95": [round(acc_lo, 4), round(acc_hi, 4)],
        "by_category": by_cat,
        "candidate_safety_passed": candidate["safety"]["passed"],
        "verdict": {
            "statistically_better_regret": bool(reg_hi < 0.0 and candidate["safety"]["passed"]),
            "statistically_better_acceptable": bool(acc_lo > 0.0 and candidate["safety"]["passed"]),
            "no_regression": bool(reg_hi <= 0.02 and candidate["safety"]["passed"]),
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Patch 37.2 Dedicated Evaluation Benchmark Builder & Scorer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build unified frozen bench_37_2 JSONL from Power.log + holdout videos + sim seeds")
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--powerlog", type=Path, action="append", default=[])
    p_build.add_argument("--curated-holdout", type=Path, action="append", default=[])
    p_build.add_argument("--exclude-train-dir", type=Path, default=Path("runs/video/train_annotations"))
    p_build.add_argument("--calibration", type=Path, default=Path("runs/strategy_37_2/opponent_calibration_37_2.json"))
    p_build.add_argument("--sim-hero", type=int, default=16)
    p_build.add_argument("--sim-timewarp", type=int, default=24)
    p_build.add_argument("--sim-opening", type=int, default=16)
    p_build.add_argument("--sim-recruit", type=int, default=24)
    p_build.add_argument("--max-pl-recruit", type=int, default=20)
    p_build.add_argument("--max-pl-discover", type=int, default=16)
    p_build.add_argument("--trials", type=int, default=12)
    p_build.add_argument("--base-seed", type=int, default=992_000)

    p_vid = sub.add_parser("extract-video-modals", help="2-pass DeepSeek Vision modal keyframe extractor (hero_select/timewarp/discover)")
    p_vid.add_argument("--frames-dir", type=Path, required=True)
    p_vid.add_argument("--source", required=True)
    p_vid.add_argument("--recording-id", required=True)
    p_vid.add_argument("--match-id", required=True)
    p_vid.add_argument("--out", type=Path, required=True)
    p_vid.add_argument("--exclude-train-dir", type=Path, default=Path("runs/video/train_annotations"))
    p_vid.add_argument("--calibration", type=Path, default=Path("runs/strategy_37_2/opponent_calibration_37_2.json"))
    p_vid.add_argument("--trials", type=int, default=8)
    p_vid.add_argument("--max-frames", type=int, default=20)

    p_score = sub.add_parser("score", help="Score a single checkpoint (.pt or .onnx) on bench_37_2")
    p_score.add_argument("--bench", type=Path, required=True)
    p_score.add_argument("--model", type=Path, required=True)
    p_score.add_argument("--device", default="cpu")
    p_score.add_argument("--search-budget-ms", type=int, default=0)
    p_score.add_argument("--out", type=Path, default=None)

    p_cmp = sub.add_parser("compare", help="Paired bootstrap comparison of candidate vs baseline on bench_37_2")
    p_cmp.add_argument("--bench", type=Path, required=True)
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--candidate", type=Path, required=True)
    p_cmp.add_argument("--device", default="cpu")
    p_cmp.add_argument("--search-budget-ms", type=int, default=0)
    p_cmp.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    cal = args.calibration if getattr(args, "calibration", None) and args.calibration.is_file() else None

    if args.cmd == "build":
        all_cases: list[dict[str, Any]] = []
        if args.powerlog:
            all_cases.extend(extract_powerlog_cases(
                args.powerlog,
                trials=args.trials,
                max_recruit_per_log=args.max_pl_recruit,
                max_discover_per_log=args.max_pl_discover,
                calibration_path=cal,
            ))
        if args.curated_holdout:
            all_cases.extend(ingest_curated_holdout_video_cases(
                args.curated_holdout,
                exclude_train_dir=args.exclude_train_dir,
                trials=args.trials,
                calibration_path=cal,
            ))
        if any((args.sim_hero, args.sim_timewarp, args.sim_opening, args.sim_recruit)):
            all_cases.extend(generate_simulator_cases(
                n_hero=args.sim_hero,
                n_timewarp=args.sim_timewarp,
                n_opening=args.sim_opening,
                n_recruit=args.sim_recruit,
                trials=args.trials,
                base_seed=args.base_seed,
                calibration_path=cal,
            ))
        _write_jsonl(args.out, all_cases)
        summary = {
            "out": str(args.out),
            "total": len(all_cases),
            "by_category": dict(Counter(c["category"] for c in all_cases)),
            "by_source_type": dict(Counter(c["source_type"] for c in all_cases)),
            **_engine_meta(),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    elif args.cmd == "extract-video-modals":
        res = extract_video_modal_cases(
            args.frames_dir,
            source=args.source,
            recording_id=args.recording_id,
            match_id=args.match_id,
            exclude_train_dir=args.exclude_train_dir,
            trials=args.trials,
            max_frames=args.max_frames,
            calibration_path=cal,
        )
        _write_jsonl(args.out, res["cases"])
        print(json.dumps({k: v for k, v in res.items() if k != "cases"}, ensure_ascii=False, indent=2))

    elif args.cmd == "score":
        rep = score_benchmark(args.bench, args.model, device=args.device, search_budget_ms=args.search_budget_ms)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "items"}, ensure_ascii=False, indent=2))

    elif args.cmd == "compare":
        b = score_benchmark(args.bench, args.baseline, device=args.device, search_budget_ms=args.search_budget_ms)
        c = score_benchmark(args.bench, args.candidate, device=args.device, search_budget_ms=args.search_budget_ms)
        cmp = compare_reports(b, c)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(cmp, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(cmp, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
