"""Simulated opponents with distinct economy curves and high-MMR calibration support."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from training.data.obs_parser import ObsLayout

# Permanent held-out BVIDs that must never leak into training calibration curves.
HOLDOUT_RECORDING_IDS: frozenset[str] = frozenset({"BV1kZCczeEjG", "BV1BekYz7EXC"})


def assign_deterministic_split(recording_id: str, *, holdout_mod: int = 10) -> str:
    """Deterministically partition a recording_id into 'train' or 'holdout' without leakage."""
    rid = str(recording_id or "").strip()
    if not rid:
        return "train"
    rid = re.sub(r"-m\d+$", "", rid)
    if rid in HOLDOUT_RECORDING_IDS:
        return "holdout"
    if holdout_mod > 1:
        bucket = int(hashlib.sha256(rid.encode("utf-8")).hexdigest()[:8], 16) % holdout_mod
        if bucket == 0:
            return "holdout"
    return "train"


def _row_is_holdout_video(row: dict[str, Any], *, holdout_mod: int = 10) -> bool:
    """Return True if a video row is non-train or belongs to a permanent/deterministic holdout BVID."""
    if row.get("split") != "train":
        return True
    for field in ("bvid", "recording_id", "match_id"):
        raw = row.get(field)
        if not isinstance(raw, str) or not raw.strip():
            continue
        base_id = re.sub(r"-m\d+$", "", raw.strip())
        if base_id in HOLDOUT_RECORDING_IDS:
            return True
        if base_id.startswith("BV") and assign_deterministic_split(base_id, holdout_mod=holdout_mod) != "train":
            return True
    return False


# Default curves are explicit baselines until calibrated from verified high-MMR train-split
# video decisions and real combat-observed opponent logs.
DEFAULT_TIERS: dict[str, dict[int, int]] = {
    "tempo": {2: 3, 3: 6, 4: 8, 5: 10, 6: 13},
    "economy": {2: 2, 3: 5, 4: 7, 5: 9, 6: 11},
    "scaling": {2: 2, 3: 4, 4: 6, 5: 8, 6: 10},
}
_TIERS = DEFAULT_TIERS


def load_opponent_calibration(path: str | Path | None) -> dict[str, dict[int, int]]:
    """Load calibrated tier-upgrade turn curves (and optional health-conditioned overrides) from JSON."""
    tiers = {k: dict(v) for k, v in DEFAULT_TIERS.items()}
    if not path:
        return tiers
    p = Path(path)
    if not p.is_file():
        return tiers
    data = json.loads(p.read_text(encoding="utf-8"))
    raw_tiers = data.get("tiers") or {}
    for profile in ("tempo", "economy", "scaling"):
        if isinstance(raw_tiers.get(profile), dict):
            for t_str, turn_val in raw_tiers[profile].items():
                t_int = int(t_str)
                if 2 <= t_int <= 6:
                    tiers[profile][t_int] = max(1, int(round(float(turn_val))))
    raw_health = data.get("tiers_by_health") or {}
    for h_key in ("healthy", "low_hp"):
        if isinstance(raw_health.get(h_key), dict):
            parsed: dict[int, int] = dict(tiers["economy"])
            for t_str, turn_val in raw_health[h_key].items():
                t_int = int(t_str)
                if 2 <= t_int <= 6:
                    parsed[t_int] = max(1, int(round(float(turn_val))))
            tiers[h_key] = parsed
    return tiers


def _parse_pubdate_ts(val: Any) -> float | None:
    """Parse Unix timestamp or YYYY-MM-DD[ HH:MM[:SS]] / ISO string into epoch seconds."""
    if isinstance(val, (int, float)) and val > 1_000_000_000:
        return float(val)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt).timestamp()
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: tuple[float, ...]) -> tuple[float, ...]:
    """Compute weighted quantiles in [0, 1] using sorted cumulative weights."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    total = float(w.sum())
    if total <= 0.0:
        return tuple(float(np.quantile(v, p)) for p in probs)
    cdf = (np.cumsum(w) - 0.5 * w) / total
    return tuple(float(np.interp(p, cdf, v)) for p in probs)


def build_calibration_from_sources(
    video_jsonl_paths: list[str | Path] | None = None,
    opponent_library_paths: list[str | Path] | None = None,
    output_path: str | Path | None = None,
    *,
    min_matches_per_tier: int = 3,
    recency_half_life_days: float = 0.0,
    champion_weight: float = 2.0,
) -> dict[str, Any]:
    """Calibrate opponent tier-upgrade curves from train-split video records & combat-observed logs.

    Strictly ignores validation/holdout splits and permanent HOLDOUT_RECORDING_IDS so held-out
    evaluation never leaks into training opponent curves. Deduplicates per independent match
    using the earliest observed turn at each tier, supports exponential recency weighting
    (`recency_half_life_days`), roster-tier weighting (`champion_weight` for tournament
    champions vs 1.0 for high-MMR regulars), health-conditioned upgrade curves (`healthy` vs
    `low_hp`), and per-turn board stat quantiles (`p50/p75/p90`).
    """
    # Entry tuple: (turn, pub_ts, roster_weight, ehp_at_min_turn)
    tier_turns: dict[int, list[tuple[int, float | None, float, int | None]]] = {t: [] for t in range(2, 7)}
    tier_match_min_turn: dict[int, dict[str, tuple[int, float | None, float, int | None]]] = {t: {} for t in range(2, 7)}
    turn_board_stats: dict[int, list[tuple[float, float | None, float]]] = {}
    video_rows_used = 0
    video_rows_skipped_split = 0
    champion_rows_used = 0
    opp_rows_used = 0
    sources: list[str] = []
    all_ts: list[float] = []
    if float(champion_weight) < 1.0:
        raise ValueError(f"champion_weight must be >= 1.0, got {champion_weight!r}")
    champ_w = float(champion_weight)

    def _record_tier_turn(
        tier: int,
        turn: int,
        match_key: str | None,
        pub_ts: float | None,
        r_weight: float,
        ehp: int | None = None,
    ) -> None:
        if not (2 <= tier <= 6 and turn >= 1):
            return
        if pub_ts is not None:
            all_ts.append(pub_ts)
        norm_ehp = ehp if (ehp is not None and ehp > 0) else None
        if match_key:
            prev = tier_match_min_turn[tier].get(match_key)
            if prev is None or turn < prev[0]:
                tier_match_min_turn[tier][match_key] = (
                    turn,
                    pub_ts if pub_ts is not None else (prev[1] if prev else None),
                    max(r_weight, prev[2] if prev else 1.0),
                    norm_ehp,
                )
            else:
                new_ts = prev[1] if prev[1] is not None else pub_ts
                new_w = max(r_weight, prev[2])
                # Only backfill ehp from the SAME earliest turn; never let a later low-HP frame overwrite it
                new_ehp = prev[3] if (prev[3] is not None or turn != prev[0]) else norm_ehp
                if (new_ts, new_w, new_ehp) != (prev[1], prev[2], prev[3]):
                    tier_match_min_turn[tier][match_key] = (prev[0], new_ts, new_w, new_ehp)
        else:
            tier_turns[tier].append((turn, pub_ts, r_weight, norm_ehp))

    for raw_p in video_jsonl_paths or []:
        p = Path(raw_p)
        if not p.is_file():
            continue
        sources.append(str(p))
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if _row_is_holdout_video(row):
                video_rows_skipped_split += 1
                continue
            rec_id = row.get("bvid") or row.get("recording_id") or row.get("match_id")
            if isinstance(rec_id, str):
                rec_id = re.sub(r"-m\d+$", "", rec_id.strip())
            video_rows_used += 1
            is_champ = str(row.get("roster_tier") or "").lower() == "champion"
            if is_champ:
                champion_rows_used += 1
            r_weight = champ_w if is_champ else 1.0
            turn = row.get("turn")
            before = row.get("before") or {}
            after = row.get("after") or {}
            t_before = row.get("tier_before", before.get("tier"))
            t_after = row.get("tier_after", after.get("tier"))
            hp_val = before.get("health") if isinstance(before.get("health"), (int, float)) else row.get("health")
            arm_val = before.get("armor") if isinstance(before.get("armor"), (int, float)) else row.get("armor")
            ehp: int | None = None
            if isinstance(hp_val, (int, float)) and hp_val > 0:
                ehp = int(round(float(hp_val) + (float(arm_val) if isinstance(arm_val, (int, float)) and arm_val > 0 else 0.0)))
            match_key = f"vid:{rec_id}" if rec_id else None
            pub_ts = _parse_pubdate_ts(row.get("pubdate"))
            if isinstance(turn, int) and turn >= 1:
                if row.get("kind") == "upgrade" and isinstance(t_after, int) and 2 <= t_after <= 6:
                    _record_tier_turn(t_after, turn, match_key, pub_ts, r_weight, ehp=ehp)
                elif isinstance(t_before, int) and 2 <= t_before <= 6:
                    _record_tier_turn(t_before, turn, match_key, pub_ts, r_weight, ehp=ehp)
                board = before.get("board") or []
                if board:
                    total_stats = sum(int(m.get("atk", 0)) + int(m.get("hp", 0)) for m in board)
                    if total_stats > 0:
                        turn_board_stats.setdefault(turn, []).append((float(total_stats), pub_ts, r_weight))
                elif isinstance(row.get("board_total_stats"), (int, float)) and row["board_total_stats"] > 0:
                    turn_board_stats.setdefault(turn, []).append((float(row["board_total_stats"]), pub_ts, r_weight))

    for raw_p in opponent_library_paths or []:
        p = Path(raw_p)
        if not p.is_file():
            continue
        sources.append(str(p))
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "split" in rec and rec.get("split") != "train":
                continue
            turn = int(rec.get("turn", 0))
            if rec.get("observation_source") != "combat_log" or rec.get("observed_turn") != turn:
                continue
            opp_rows_used += 1
            tier = int(rec.get("tier", 0))
            m_id = rec.get("match_id") or rec.get("game_id")
            o_id = rec.get("opponent_id") or rec.get("player_id")
            match_key = f"opp:{m_id}:{o_id}" if m_id else None
            pub_ts = _parse_pubdate_ts(rec.get("pubdate") or rec.get("timestamp"))
            _record_tier_turn(tier, turn, match_key, pub_ts, 1.0)
            board = rec.get("board") or []
            if board and turn >= 1:
                total_stats = sum(int(m.get("atk", 0)) + int(m.get("hp", 0)) for m in board)
                if total_stats > 0:
                    turn_board_stats.setdefault(turn, []).append((float(total_stats), pub_ts, 1.0))

    ref_ts = max(all_ts) if all_ts else None
    use_recency = recency_half_life_days > 0.0 and ref_ts is not None
    use_weights = use_recency or (champion_rows_used > 0 and champ_w != 1.0)

    def _weight_for(ts: float | None, r_weight: float = 1.0) -> float:
        base = float(r_weight)
        if not use_recency:
            return base
        if ts is None:
            return base * 0.5
        age_days = max(0.0, (ref_ts - ts) / 86400.0)
        return float(base * (0.5 ** (age_days / recency_half_life_days)))

    min_req = max(1, int(min_matches_per_tier))
    calibrated: dict[str, dict[int, int]] = {k: dict(v) for k, v in DEFAULT_TIERS.items()}
    tier_sample_counts: dict[str, int] = {}
    independent_matches_per_tier: dict[str, int] = {}
    calibrated_tiers: dict[str, bool] = {}
    for tier in range(2, 7):
        match_entries = list(tier_match_min_turn[tier].values())
        entries = tier_turns[tier] + match_entries
        tier_sample_counts[str(tier)] = len(entries)
        independent_matches_per_tier[str(tier)] = len(match_entries)
        if len(entries) >= min_req:
            arr = np.asarray([e[0] for e in entries], dtype=np.float64)
            wts = np.asarray([_weight_for(e[1], e[2]) for e in entries], dtype=np.float64)
            # Fast-leveling (scaling) = 25th pct, balanced (economy) = median, tempo = 75th pct
            if use_weights:
                q25, q50, q75 = _weighted_quantiles(arr, wts, (0.25, 0.50, 0.75))
            else:
                q25, q50, q75 = np.quantile(arr, (0.25, 0.50, 0.75))
            calibrated["scaling"][tier] = max(tier, int(round(q25)))
            calibrated["economy"][tier] = max(calibrated["scaling"][tier], int(round(q50)))
            calibrated["tempo"][tier] = max(calibrated["economy"][tier], int(round(q75)))
            calibrated_tiers[str(tier)] = True
        else:
            calibrated_tiers[str(tier)] = False

    # Enforce monotone upgrade turns across tiers 2..6
    for profile in ("scaling", "economy", "tempo"):
        prev = 1
        for tier in range(2, 7):
            calibrated[profile][tier] = max(prev + 1, calibrated[profile][tier])
            prev = calibrated[profile][tier]

    # Health-conditioned tier curves partitioned strictly by EHP at each match's earliest turn at that tier
    tiers_by_health: dict[str, dict[int, int]] = {}
    health_match_counts: dict[str, dict[str, int]] = {}
    for h_bucket in ("healthy", "low_hp"):
        h_curve = dict(calibrated["economy"])
        h_counts: dict[str, int] = {}
        any_calibrated = False
        for tier in range(2, 7):
            all_entries = tier_turns[tier] + list(tier_match_min_turn[tier].values())
            if h_bucket == "healthy":
                h_entries = [e for e in all_entries if e[3] is not None and e[3] >= 22]
            else:
                h_entries = [e for e in all_entries if e[3] is not None and e[3] <= 16]
            h_counts[str(tier)] = len(h_entries)
            if len(h_entries) >= min_req:
                arr = np.asarray([e[0] for e in h_entries], dtype=np.float64)
                wts = np.asarray([_weight_for(e[1], e[2]) for e in h_entries], dtype=np.float64)
                med = _weighted_quantiles(arr, wts, (0.50,))[0] if use_weights else float(np.median(arr))
                h_curve[tier] = max(tier, int(round(med)))
                any_calibrated = True
        prev = 1
        for tier in range(2, 7):
            h_curve[tier] = max(prev + 1, h_curve[tier])
            prev = h_curve[tier]
        health_match_counts[h_bucket] = h_counts
        if any_calibrated:
            tiers_by_health[h_bucket] = h_curve

    turn_median_stats: dict[str, float] = {}
    turn_stats_quantiles: dict[str, dict[str, float | int]] = {}
    for t, vals in sorted(turn_board_stats.items()):
        arr = np.asarray([v[0] for v in vals], dtype=np.float64)
        if use_weights:
            wts = np.asarray([_weight_for(v[1], v[2]) for v in vals], dtype=np.float64)
            q50, q75, q90 = _weighted_quantiles(arr, wts, (0.50, 0.75, 0.90))
        else:
            q50, q75, q90 = np.quantile(arr, (0.50, 0.75, 0.90))
        turn_median_stats[str(t)] = round(float(q50), 1)
        turn_stats_quantiles[str(t)] = {
            "n": int(len(vals)),
            "p50": round(float(q50), 1),
            "p75": round(float(q75), 1),
            "p90": round(float(q90), 1),
        }

    summary = {
        "tiers": {p: {str(k): v for k, v in d.items()} for p, d in calibrated.items()},
        "tiers_by_health": {
            hb: {str(k): v for k, v in d.items()} for hb, d in tiers_by_health.items()
        },
        "health_match_counts": health_match_counts,
        "tier_sample_counts": tier_sample_counts,
        "independent_matches_per_tier": independent_matches_per_tier,
        "calibrated_tiers": calibrated_tiers,
        "min_matches_per_tier": min_req,
        "turn_median_board_stats": turn_median_stats,
        "turn_board_stats_quantiles": turn_stats_quantiles,
        "provenance": {
            "sources": sources,
            "video_train_rows_used": video_rows_used,
            "champion_rows_used": champion_rows_used,
            "champion_weight": champ_w,
            "video_non_train_rows_skipped": video_rows_skipped_split,
            "opponent_combat_rows_used": opp_rows_used,
            "recency_half_life_days": recency_half_life_days if use_recency else 0.0,
            "latest_pubdate": datetime.fromtimestamp(ref_ts).strftime("%Y-%m-%d %H:%M") if ref_ts else None,
        },
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _target_upgrade_turn(
    profile: str,
    next_tier: int,
    health: int,
    tiers: dict[str, dict[int, int]] | None,
) -> int:
    """Compute target upgrade turn for `next_tier`, incorporating calibrated health overrides when present."""
    active = tiers or DEFAULT_TIERS
    curve = active.get(profile, DEFAULT_TIERS["tempo"])
    target_turn = curve[next_tier]
    if tiers is not None:
        if health <= 16 and "low_hp" in tiers and next_tier in tiers["low_hp"]:
            target_turn = max(target_turn, tiers["low_hp"][next_tier])
        elif health >= 22 and profile != "tempo" and "healthy" in tiers and next_tier in tiers["healthy"]:
            target_turn = min(target_turn, tiers["healthy"][next_tier])
    return target_turn


def fast_pressure_action(
    features: np.ndarray,
    mask: np.ndarray,
    layout: ObsLayout,
    profile: str,
    tiers: dict[str, dict[int, int]] | None = None,
) -> int | None:
    """Zero-JSON vectorized heuristic action directly from BatchEnv observation row.

    Returns an integer legal action index, or None when a pending choice / non-recruit phase
    requires delegating to the native bot or policy.
    """
    # Global offsets from crates/taverngym/src/obs.rs
    if layout.global_f < 42:
        return None
    if features[1] > 0.5 or features[2] > 0.5:
        return None
    pending_none_idx = layout.global_f + layout.n_quests * layout.quest_f
    if features[pending_none_idx] < 0.5:
        return None

    curve = (tiers or DEFAULT_TIERS).get(profile, DEFAULT_TIERS["tempo"])
    turn = int(round(float(features[0]) * 20.0))
    health = int(round(float(features[5]) * 40.0 + float(features[6]) * 20.0))
    tier = max(1, min(6, int(round(float(features[10]) * 6.0))))
    board_len = int(round(float(features[33]) * float(layout.n_board)))
    hand_len = int(round(float(features[34]) * float(layout.n_hand)))

    # Play minions/spells from hand first before buying/refreshing
    plays = np.flatnonzero(mask[layout.a_play : layout.a_move])
    if plays.size > 0:
        # Prefer rightmost board placement or magnetize when available
        return int(layout.a_play + plays[0])

    # Calibrated tier upgrade schedule (dynamically health-conditioned when calibrated)
    if mask[layout.a_upgrade] and tier < 6:
        target_turn = _target_upgrade_turn(profile, tier + 1, health, tiers)
        hp_floor = 14 if profile == "tempo" else 8
        if turn >= target_turn and (health > hp_floor or tier <= 2):
            return int(layout.a_upgrade)

    # Parse board & shop minion features directly from observation slice
    board_start = layout.global_scalar_dim
    board_end = board_start + layout.n_board * layout.minion_f
    hand_end = board_end + layout.n_hand * layout.item_f
    shop_end = hand_end + layout.n_shop * layout.item_f

    board_mat = features[board_start:board_end].reshape(layout.n_board, layout.minion_f)
    shop_mat = features[hand_end:shop_end].reshape(layout.n_shop, layout.item_f)

    # Race bits live at the tail of each minion block (last 11 dims = Races::COUNT; exclude ALL if any)
    n_races = layout.global_f - 42
    race_start = layout.minion_f - n_races
    kw_slice = slice(8, race_start)

    board_present = board_mat[:, 0] > 0.5
    board_race_counts = board_mat[board_present, race_start:].sum(axis=0) if board_present.any() else np.zeros(n_races, dtype=np.float32)

    def _minion_strength(m_row: np.ndarray) -> float:
        atk = float(m_row[1]) * 10.0
        hp = float(m_row[2]) * 10.0
        mtier = float(m_row[4]) * 6.0
        kw_count = float(m_row[kw_slice].sum())
        r_vec = m_row[race_start:]
        synergy = float((r_vec * board_race_counts).max()) if r_vec.size > 0 else 0.0
        return 0.65 * atk + 0.55 * hp + 1.25 * mtier + 1.2 * synergy + 1.8 * kw_count

    best_buy: int | None = None
    best_buy_score = -1e9
    for i in range(layout.n_shop):
        a_buy = layout.a_buy + i
        if not mask[a_buy]:
            continue
        it = shop_mat[i]
        if it[0] < 0.5:
            continue
        if it[1] > 0.5:
            sc = _minion_strength(it[9:])
        else:
            # Tavern spell: value moderately relative to its cost when board is filling up
            sc = 2.0 + float(it[9 + 4]) * 6.0 - float(it[2]) * 1.5
        if sc > best_buy_score:
            best_buy_score = sc
            best_buy = a_buy

    if best_buy is not None:
        if board_len < layout.n_board:
            return int(best_buy)
        # Board is full: sell weakest minion if shop offer is clearly stronger
        if hand_len < layout.n_hand:
            weakest_sell: int | None = None
            weakest_score = 1e9
            for i in range(layout.n_board):
                a_sell = layout.a_sell + i
                if mask[a_sell] and board_mat[i, 0] > 0.5:
                    sc = _minion_strength(board_mat[i])
                    if sc < weakest_score:
                        weakest_score = sc
                        weakest_sell = a_sell
            margin = 2.0 if profile == "tempo" else 4.0
            if weakest_sell is not None and best_buy_score >= weakest_score + margin:
                return int(weakest_sell)

    # Use hero power if affordable and legal when we aren't buying
    if mask[layout.a_hero_power]:
        return int(layout.a_hero_power)
    # Refresh if gold >= 4 and we have room or need upgrades
    gold = int(round(float(features[7]) * 10.0))
    if mask[layout.a_refresh] and gold >= 4:
        return int(layout.a_refresh)
    if mask[layout.a_end]:
        return int(layout.a_end)
    legal = np.flatnonzero(mask)
    return int(legal[0]) if legal.size else 0


def pressure_action(
    game,
    seat: int,
    mask: np.ndarray,
    layout: ObsLayout,
    profile: str,
    tiers: dict[str, dict[int, int]] | None = None,
) -> int:
    view = json.loads(game.view(seat))
    me = view["me"]
    if view["phase"] != "recruit" or me.get("pending"):
        return int(game.bot_action(seat))

    board = me.get("board") or []
    hand = me.get("hand") or []
    shop = me.get("shop") or []
    races = Counter(
        race for item in board for race in item.get("races", [])
        if race not in ("ALL", "NONE")
    )

    def strength(item: dict) -> float:
        keywords = set(item.get("keywords") or [])
        synergy = max((races[race] for race in item.get("races", [])), default=0)
        return (
            0.65 * item.get("atk", 0) + 0.55 * item.get("hp", 0)
            + 1.25 * item.get("tier", 0) + 1.2 * synergy
            + 3.0 * len(keywords & {"DIVINE_SHIELD", "VENOMOUS", "REBORN", "RESILIENT"})
        )

    plays = np.flatnonzero(mask[layout.a_play:layout.a_move]) + layout.a_play
    if plays.size:
        # Existing native policy can decide targets and positions when it also
        # chooses to deploy. Otherwise spend the hand before refreshing.
        native = int(game.bot_action(seat))
        if layout.a_play <= native < layout.a_move:
            return native
        return int(plays[0])

    tier = int(me["tier"])
    turn = int(view["turn"])
    health = int(me["health"]) + int(me.get("armor", 0))
    if mask[layout.a_upgrade] and tier < 6:
        target_turn = _target_upgrade_turn(profile, tier + 1, health, tiers)
        if turn >= target_turn and (health > (14 if profile == "tempo" else 8) or tier <= 2):
            return layout.a_upgrade

    available = [
        (layout.a_buy + i, item) for i, item in enumerate(shop[:layout.n_shop])
        if mask[layout.a_buy + i] and item.get("type") == "minion"
    ]
    if available:
        best, incoming = max(available, key=lambda entry: strength(entry[1]))
        if len(board) < layout.n_board:
            return best
        sellable = [
            (layout.a_sell + i, item) for i, item in enumerate(board)
            if mask[layout.a_sell + i]
        ]
        if sellable and len(hand) < layout.n_hand:
            sell, weakest = min(sellable, key=lambda entry: strength(entry[1]))
            if strength(incoming) >= strength(weakest) + (2.0 if profile == "tempo" else 4.0):
                return sell

    native = int(game.bot_action(seat))
    if native == layout.a_upgrade and mask[layout.a_end]:
        return layout.a_end
    return native if mask[native] else int(np.flatnonzero(mask)[0])
