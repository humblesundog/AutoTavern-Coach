"""Simulated opponents with distinct economy curves and high-MMR calibration support."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from training.data.obs_parser import ObsLayout


# Default curves are explicit baselines until calibrated from verified high-MMR train-split
# video decisions and real combat-observed opponent logs.
DEFAULT_TIERS: dict[str, dict[int, int]] = {
    "tempo": {2: 3, 3: 6, 4: 8, 5: 10, 6: 13},
    "economy": {2: 2, 3: 5, 4: 7, 5: 9, 6: 11},
    "scaling": {2: 2, 3: 4, 4: 6, 5: 8, 6: 10},
}
_TIERS = DEFAULT_TIERS


def load_opponent_calibration(path: str | Path | None) -> dict[str, dict[int, int]]:
    """Load calibrated tier-upgrade turn curves from JSON, falling back safely to defaults."""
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
) -> dict[str, Any]:
    """Calibrate opponent tier-upgrade curves from train-split video records & combat-observed logs.

    Strictly ignores validation/holdout splits in video files so held-out evaluation never leaks
    into training opponent curves. When records carry `recording_id`/`match_id`, deduplicates per
    independent match using the earliest observed turn at each tier so multi-frame stays do not
    bias upgrade timing or inflate sample counts. When `recency_half_life_days > 0`, applies
    exponential recency weighting (`0.5 ** (age_days / half_life)`) so newer Patch 37.2 meta
    matches carry higher weight.
    """
    tier_turns: dict[int, list[tuple[int, float | None]]] = {t: [] for t in range(2, 7)}
    tier_match_min_turn: dict[int, dict[str, tuple[int, float | None]]] = {t: {} for t in range(2, 7)}
    turn_board_stats: dict[int, list[tuple[float, float | None]]] = {}
    video_rows_used = 0
    video_rows_skipped_split = 0
    opp_rows_used = 0
    sources: list[str] = []
    all_ts: list[float] = []

    def _record_tier_turn(tier: int, turn: int, match_key: str | None, pub_ts: float | None) -> None:
        if not (2 <= tier <= 6 and turn >= 1):
            return
        if pub_ts is not None:
            all_ts.append(pub_ts)
        if match_key:
            prev = tier_match_min_turn[tier].get(match_key)
            if prev is None or turn < prev[0]:
                tier_match_min_turn[tier][match_key] = (turn, pub_ts if pub_ts is not None else (prev[1] if prev else None))
            elif prev[1] is None and pub_ts is not None:
                tier_match_min_turn[tier][match_key] = (prev[0], pub_ts)
        else:
            tier_turns[tier].append((turn, pub_ts))

    for raw_p in video_jsonl_paths or []:
        p = Path(raw_p)
        if not p.is_file():
            continue
        sources.append(str(p))
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                video_rows_skipped_split += 1
                continue
            video_rows_used += 1
            turn = row.get("turn")
            before = row.get("before") or {}
            after = row.get("after") or {}
            t_before = row.get("tier_before", before.get("tier"))
            t_after = row.get("tier_after", after.get("tier"))
            rec_id = row.get("recording_id") or row.get("match_id")
            match_key = f"vid:{rec_id}" if rec_id else None
            pub_ts = _parse_pubdate_ts(row.get("pubdate"))
            if isinstance(turn, int) and turn >= 1:
                if row.get("kind") == "upgrade" and isinstance(t_after, int) and 2 <= t_after <= 6:
                    _record_tier_turn(t_after, turn, match_key, pub_ts)
                elif isinstance(t_before, int) and 2 <= t_before <= 6:
                    _record_tier_turn(t_before, turn, match_key, pub_ts)
                board = before.get("board") or []
                if board:
                    total_stats = sum(int(m.get("atk", 0)) + int(m.get("hp", 0)) for m in board)
                    if total_stats > 0:
                        turn_board_stats.setdefault(turn, []).append((float(total_stats), pub_ts))
                elif isinstance(row.get("board_total_stats"), (int, float)) and row["board_total_stats"] > 0:
                    turn_board_stats.setdefault(turn, []).append((float(row["board_total_stats"]), pub_ts))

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
            _record_tier_turn(tier, turn, match_key, pub_ts)
            board = rec.get("board") or []
            if board and turn >= 1:
                total_stats = sum(int(m.get("atk", 0)) + int(m.get("hp", 0)) for m in board)
                if total_stats > 0:
                    turn_board_stats.setdefault(turn, []).append((float(total_stats), pub_ts))

    ref_ts = max(all_ts) if all_ts else None
    use_recency = recency_half_life_days > 0.0 and ref_ts is not None

    def _weight_for(ts: float | None) -> float:
        if not use_recency:
            return 1.0
        if ts is None:
            return 0.5
        age_days = max(0.0, (ref_ts - ts) / 86400.0)
        return float(0.5 ** (age_days / recency_half_life_days))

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
            wts = np.asarray([_weight_for(e[1]) for e in entries], dtype=np.float64)
            # Fast-leveling (scaling) = 25th pct, balanced (economy) = median, tempo = 75th pct
            if use_recency:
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

    turn_median_stats: dict[str, float] = {}
    for t, vals in sorted(turn_board_stats.items()):
        arr = np.asarray([v[0] for v in vals], dtype=np.float64)
        if use_recency:
            wts = np.asarray([_weight_for(v[1]) for v in vals], dtype=np.float64)
            med = _weighted_quantiles(arr, wts, (0.50,))[0]
        else:
            med = float(np.median(arr))
        turn_median_stats[str(t)] = round(med, 1)

    summary = {
        "tiers": {p: {str(k): v for k, v in d.items()} for p, d in calibrated.items()},
        "tier_sample_counts": tier_sample_counts,
        "independent_matches_per_tier": independent_matches_per_tier,
        "calibrated_tiers": calibrated_tiers,
        "min_matches_per_tier": min_req,
        "turn_median_board_stats": turn_median_stats,
        "provenance": {
            "sources": sources,
            "video_train_rows_used": video_rows_used,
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

    # Calibrated tier upgrade schedule
    if mask[layout.a_upgrade] and tier < 6 and turn >= curve[tier + 1]:
        hp_floor = 14 if profile == "tempo" else 8
        if health > hp_floor or tier <= 2:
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
    curve = (tiers or _TIERS)[profile]
    if mask[layout.a_upgrade] and tier < 6 and turn >= curve[tier + 1]:
        if health > (14 if profile == "tempo" else 8) or tier <= 2:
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
