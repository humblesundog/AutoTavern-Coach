"""Hybrid Battlegrounds Coach Advisor.

Works immediately with ZERO trained weights via TavernGym's Rust engine:
1. Exact Monte-Carlo CombatPreview (win / tie / loss / avg damage / lethal risk).
2. Automatic Optimal Positioning Search (exact permutation <= 4 minions, greedy 2-opt swap for 5..7).
3. 1-Step Recruit Lookahead over legal shop/hand/board actions with instant combat delta scoring.
4. Hot-swappable 18M RL Policy/Value/Placement model (PyTorch or zero-VRAM CPU ONNX Runtime)
   once trained on the upcoming patch.
"""

from __future__ import annotations

import itertools
import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

import taverngym

if TYPE_CHECKING:
    from training.models.entity_transformer import EntityTransformer


_RAW_CARD_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:BG\d*[A-Z]?|BGS|TB_Bacon\w*|HERO|TRL|LOOT|EX1|CS2|GAME|CORE|DAL|ULD|DRG|BT|SCH|DMF|BAR|SW|AV|TSC|REV|RLK|ETC|TTN|WW|TOY|VAC|GDB|EDR)_[A-Za-z0-9_]+(?![A-Za-z0-9_])"
)

_DEBUG_NAME_RE = re.compile(r"\[DNT\]|\bDNT\b|\bVFX\s+Dummy\b|\bDebug\b", re.IGNORECASE)

PHASE_LABELS_ZH: dict[str, str] = {
    "recruit": "招募阶段",
    "combat": "战斗阶段",
    "hero_select": "选择英雄",
    "timewarp": "时空酒馆",
    "gameover": "对局结束",
    "game_over": "对局结束",
    "idle": "等待对局",
}

_KIND_FALLBACK_ZH: dict[str, str] = {
    "hero": "未知英雄",
    "hero_power": "英雄技能",
    "minion": "未知随从",
    "tavern_spell": "酒馆法术",
    "spell": "酒馆法术",
    "trinket_lesser": "小型饰品",
    "trinket_greater": "大型饰品",
    "quest": "任务",
    "quest_reward": "任务奖励",
    "buddy": "伙伴",
}


def current_engine_contract() -> dict[str, Any]:
    """Return active TavernGym binary contract without importing PyTorch."""
    info = taverngym.build_info()
    return {
        "source_hash": info["source_hash"],
        "game_version": taverngym.game_version(),
        "server_rules_version": taverngym.server_rules_version(),
        "n_actions": taverngym.N_ACTIONS,
        "obs_floats": taverngym.OBS_FLOATS,
        "obs_cards": taverngym.OBS_CARDS,
        "n_cards": taverngym.N_CARDS,
    }


def _has_cjk(text: str | None) -> bool:
    if not text:
        return False
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def is_raw_card_id(text: str | None) -> bool:
    """Return True if text is or embeds any Blizzard internal CardID token."""
    if not text:
        return False
    return bool(_RAW_CARD_ID_RE.search(text.strip()))


def is_valid_zh_name(text: str | None) -> bool:
    """Return True iff text is a clean localized Chinese name with no internal ID or debug tags."""
    if not text:
        return False
    s = str(text).strip()
    if not s or not _has_cjk(s):
        return False
    if _RAW_CARD_ID_RE.search(s) or _DEBUG_NAME_RE.search(s):
        return False
    return True


def phase_name_zh(phase: str | None) -> str:
    if not phase:
        return "等待对局"
    return PHASE_LABELS_ZH.get(str(phase).strip().lower(), "对局中")


def _dbg(g: taverngym.Game, **cmd: Any) -> dict[str, Any]:
    return json.loads(g.debug(json.dumps(cmd)))


def _odds_from_combat_trials(trials, seat: int, opponent: int) -> dict[str, Any]:
    n = len(trials)
    return {
        "seat": seat, "opp_seat": opponent, "sims": n,
        "win": round(sum(t["winner"] == 0 for t in trials) / n, 4),
        "tie": round(sum(t["winner"] == 2 for t in trials) / n, 4),
        "loss": round(sum(t["winner"] == 1 for t in trials) / n, 4),
        "avg_dmg_dealt": round(sum(t["damage_dealt"] for t in trials) / n, 2),
        "avg_dmg_taken": round(sum(t["damage_taken"] for t in trials) / n, 2),
        "lethal_risk_est": round(sum(t["lethal_loss"] for t in trials) / n, 4),
    }


def _catalog_by_id() -> dict[str, dict]:
    return {c["id"]: c for c in json.loads(taverngym.catalog_json())}


def _resolve_card_id(cid: str, cat: dict[str, dict]) -> str:
    if not cid:
        return ""
    if cid in cat:
        return cid
    base = re.sub(r"_SKIN_[A-Za-z0-9]+$", "", cid)
    if base in cat:
        return base
    if base.endswith("_G") and base[:-2] in cat:
        return base[:-2]
    if base.endswith("G") and base[:-1] in cat:
        return base[:-1]
    stripped = re.sub(r"(?:_G|[et]\d*|_[A-Z]\d*)$", "", base)
    if stripped and stripped in cat:
        return stripped
    return cid


def _base_recruit_game(seed: int = 1, snapshot: dict | None = None) -> taverngym.Game:
    races = list(dict.fromkeys("MECHANICAL" if race == "MECH" else race for race in (snapshot or {}).get("lobby_races", [])))
    config = {"lobby_types": races} if len(races) == 5 else {}
    g = taverngym.Game(seed, config_json=json.dumps(config))
    for _ in range(5000):
        v = json.loads(g.view(0))
        if g.turn >= 1 and v["phase"] == "recruit":
            return g
        for p in range(g.num_players):
            if g.needs_action(p):
                g.step(p, g.bot_action(p))
    return g


def snapshot_to_game_with_slot_map(snapshot: dict[str, Any]) -> tuple[taverngym.Game, dict[str, Any]]:
    """Reconstruct a TavernGym Game from a Power.log snapshot and return original slot-index mapping."""
    cat = _catalog_by_id()
    g = _base_recruit_game(seed=42, snapshot=snapshot)
    _dbg(g, cmd="set_turn", turn=max(1, int(snapshot.get("turn", 1))))

    # Configure local player (seat 0)
    my_hero = _resolve_card_id(snapshot.get("hero_card_id") or "TB_BaconShop_HERO_34", cat)
    if my_hero in cat and cat[my_hero].get("kind") == "hero":
        _dbg(g, cmd="set_hero", p=0, hero=my_hero)
    _dbg(
        g,
        cmd="set_player",
        p=0,
        tier=max(1, min(6, int(snapshot.get("tier", 1)))),
        gold=max(0, int(snapshot.get("gold", 3))),
        health=max(1, int(snapshot.get("health", 30))),
        armor=max(0, int(snapshot.get("armor", 0))),
        free_refreshes=1 if snapshot.get("refresh_price") == 0 else None,
    )
    for z in ("board", "hand", "shop"):
        _dbg(g, cmd="clear_zone", p=0, zone=z)

    layout_dims = dict(taverngym.layout())
    zone_caps = {
        "board": int(layout_dims["N_BOARD"]),
        "hand": int(layout_dims["N_HAND"]),
        "shop": int(layout_dims["N_SHOP"]),
    }

    def add_zone_items(seat: int, zone: str, items: list[dict]) -> tuple[list[int], int]:
        orig_indices: list[int] = []
        dropped = 0
        cap = zone_caps.get(zone, 99)
        for idx, it in enumerate(items):
            if len(orig_indices) >= cap:
                dropped += 1
                continue
            cid = _resolve_card_id(it.get("card_id", ""), cat)
            if cid not in cat:
                dropped += 1
                continue
            kind = cat[cid].get("kind")
            if kind == "minion":
                _dbg(
                    g,
                    cmd="add_minion",
                    p=seat,
                    zone=zone,
                    card=cid,
                    golden=bool(it.get("golden", False)),
                    atk=max(0, int(it.get("atk", cat[cid].get("atk", 1)))),
                    hp=max(1, int(it.get("hp", cat[cid].get("hp", 1)))),
                )
                attachments = [card for card in it.get("magnetic_attachments", []) if card in cat]
                for attachment in attachments:
                    _dbg(g, cmd="edit_minion", p=seat, zone=zone, index=len(orig_indices),
                         attach=attachment)
                if it.get("keywords") is not None or attachments:
                    _dbg(
                        g, cmd="edit_minion", p=seat, zone=zone, index=len(orig_indices),
                        atk=max(0, int(it.get("atk", cat[cid].get("atk", 1)))),
                        hp=max(1, int(it.get("hp", cat[cid].get("hp", 1)))),
                        keywords=it.get("keywords"),
                    )
                orig_indices.append(idx)
            elif kind in ("tavern_spell", "spell") and zone in ("hand", "shop"):
                _dbg(g, cmd="add_spell", p=seat, zone=zone, card=cid)
                orig_indices.append(idx)
            else:
                dropped += 1
        return orig_indices, dropped

    raw_board = snapshot.get("board") or []
    raw_hand = snapshot.get("hand") or []
    raw_shop = snapshot.get("shop") or []
    board_map, board_dropped = add_zone_items(0, "board", raw_board)
    hand_map, hand_dropped = add_zone_items(0, "hand", raw_hand)
    shop_map, shop_dropped = add_zone_items(0, "shop", raw_shop)

    observed_powers = [
        power for power in snapshot.get("hero_powers", [])
        if cat.get(power.get("card_id"), {}).get("kind") == "hero_power"
    ]
    for slot, power in enumerate(observed_powers[:dict(taverngym.layout())["N_POWERS"]]):
        _dbg(g, cmd="set_hero_power", p=0, slot=slot, card=power["card_id"])

    upgrade_price = snapshot.get("upgrade_price")
    if upgrade_price is not None:
        # Preserve the simulator's hero-specific surcharge while matching the displayed price.
        player_state = json.loads(g.state_json())["players"][0]
        displayed_price = json.loads(g.view(0))["me"]["upgrade_price"]
        surcharge = displayed_price - player_state["upgrade_cost"]
        _dbg(g, cmd="set_player", p=0, upgrade_cost=int(upgrade_price) - surcharge)

    # Configure opponents (seats 1..7)
    opps = snapshot.get("opponents") or []
    next_pid = int(snapshot.get("next_opponent_id", 0))
    next_seat = None if snapshot.get("live_options_required") else 1
    for idx, opp in enumerate(opps[:7], start=1):
        hero = _resolve_card_id(opp.get("hero_card_id") or "TB_BaconShop_HERO_34", cat)
        if hero in cat and cat[hero].get("kind") == "hero":
            _dbg(g, cmd="set_hero", p=idx, hero=hero)
        _dbg(
            g,
            cmd="set_player",
            p=idx,
            tier=max(1, min(6, int(opp.get("tier", 1)))),
            health=max(1, int(opp.get("health", 30))),
            armor=max(0, int(opp.get("armor", 0))),
        )
        _dbg(g, cmd="clear_zone", p=idx, zone="board")
        add_zone_items(idx, "board", opp.get("board") or [])
        if opp.get("player_id") == next_pid:
            next_seat = idx

    # Pin next_opponent and scouted board into serialized game state
    st = json.loads(g.state_json())
    player = st["players"][0]
    for hand_card, original in zip(player["hand"], hand_map, strict=True):
        if raw_hand[original].get("unplayable"):
            hand_card["locked"] = 1
    for modeled, observed in zip(player["powers"], observed_powers):
        if modeled and observed.get("exhausted"):
            modeled["cooldown"] = max(1, modeled.get("cooldown", 0))
        if observed.get("card_id") == "BG37_HERO_300p":
            tier = observed.get("discover_tier")
            if isinstance(tier, int) and 1 <= tier <= 6:
                player["stats"]["minions_bought_turn"] = tier - 1
    player["next_opponent"] = next_seat
    player["pending"] = []
    choice_kind = _restore_live_choice(g, st, snapshot, cat)
    sc = [{"board": [], "turn": 0} for _ in st["players"]]
    for idx in range(1, min(8, len(opps) + 1)):
        if st["players"][idx]["board"]:
            seen = opps[idx - 1].get("observed_turn")
            if seen is not None and seen == st["turn"] - 1:
                st["players"][idx]["seen_board"] = st["players"][idx]["board"]
            sc[idx] = {"board": st["players"][idx]["board"], "turn": seen or (
                st["turn"] if snapshot.get("phase") == "combat" else max(1, st["turn"] - 1)
            )}
    st["players"][0]["scouted"] = sc
    slot_map = {
        "choice_kind": choice_kind,
        "hero_powers": observed_powers[:dict(taverngym.layout())["N_POWERS"]],
        "board": board_map,
        "board_total": len(raw_board),
        "board_dropped": board_dropped,
        "hand": hand_map,
        "hand_total": len(raw_hand),
        "hand_dropped": hand_dropped,
        "shop": shop_map,
        "shop_total": len(raw_shop),
        "shop_dropped": shop_dropped,
    }
    return taverngym.Game.from_json(json.dumps(st)), slot_map


def _restore_live_choice(g: taverngym.Game, state: dict, snapshot: dict, catalog: dict) -> str | None:
    choice = snapshot.get("pending_choice")
    if not isinstance(choice, dict) or not choice.get("complete") or not choice.get("options"):
        return None
    if choice.get("count_min") != 1 or choice.get("count_max") != 1:
        return None
    card_ids = [_resolve_card_id(option["card_id"], catalog) for option in choice["options"]]
    if any(card not in catalog for card in card_ids):
        return None
    player = state["players"][0]
    if choice["type"] == "MULLIGAN" and all(catalog[card]["kind"] == "hero" for card in card_ids):
        state["phase"] = "HeroSelect"
        player["hero"] = None
        player["powers"] = []
        player["pending"] = [{"HeroSelect": {"options": [catalog[card]["cid"] for card in card_ids]}}]
        return "hero_select"

    source = choice.get("source") or ""
    source_def = catalog.get(_resolve_card_id(source, catalog), {})
    kinds = {catalog[card]["kind"] for card in card_ids}
    timewarp = source in ("BG34_BlackMarket", "BG37_HERO_301p")
    detective = source == "BG23_HERO_303p2"
    if source == "BG32_HERO_002p" and kinds == {"trinket_greater"}:
        player["pending"] = [{"Trinket": {
            "options": [catalog[card]["cid"] for card in card_ids], "free": False, "replace": None,
        }}]
        return "trinket"
    if source == "EBG_Spell_037" and kinds == {"hero_power"}:
        player["pending"] = [{"HeroPowerChoice": {
            "options": [catalog[card]["cid"] for card in card_ids], "slot": 0,
        }}]
        return "hero_power"
    if not kinds <= {"minion", "spell", "tavern_spell"}:
        return None
    if not timewarp and not detective and not re.search(r"\bDiscover\b", source_def.get("text", ""), re.I):
        return None

    # Build entity instances through existing engine commands, then keep the actual offer order.
    scratch = g.copy()
    _dbg(scratch, cmd="clear_zone", p=0, zone="shop")
    for card in card_ids:
        cmd = "add_minion" if catalog[card]["kind"] == "minion" else "add_spell"
        _dbg(scratch, cmd=cmd, p=0, zone="shop", card=card)
    scratch_state = json.loads(scratch.state_json())
    shop = scratch_state["players"][0]["shop"]
    if len(shop) != len(card_ids):
        return None
    state["next_eid"] = scratch_state["next_eid"]
    if not timewarp:
        player["pending"] = [{"Discover": {"options": [slot["item"] for slot in shop], "source": source_def["cid"]}}]
        return "detective" if detective else "discover"
    # The client represents Chronum as RESOURCES while this modal is open.
    # A replay may provide the separate recruit balance when it was observed.
    player["gold"] = max(0, int(snapshot.get("recruit_gold") or 0))
    chronum = snapshot.get("chronum")
    player["pending"] = [{"Timewarp": {
        "options": [[slot["item"], int(catalog[card]["cost"])] for slot, card in zip(shop, card_ids)],
        "chronum": max(0, int(chronum if chronum is not None else snapshot.get("gold") or 0)),
        "major": source == "BG37_HERO_301p" or int(snapshot.get("turn", 0)) >= 9,
        "lock_gold": 45 if source == "BG37_HERO_301p" else 0,
    }}]
    return "timewarp"


def snapshot_to_game(snapshot: dict[str, Any]) -> taverngym.Game:
    """Reconstruct a playable TavernGym Game from a Power.log TurnSnapshot dict."""
    g, _ = snapshot_to_game_with_slot_map(snapshot)
    return g


def _remap_recommendation_slots(recs: list[dict[str, Any]], slot_map: dict[str, Any]) -> list[dict[str, Any]]:
    """Remap simulator slot indices back to original Power.log screen positions when cards were skipped."""
    shop_map: list[int] = slot_map.get("shop") or []
    board_map: list[int] = slot_map.get("board") or []
    hand_map: list[int] = slot_map.get("hand") or []
    shop_total = int(slot_map.get("shop_total", len(shop_map)))
    board_total = int(slot_map.get("board_total", len(board_map)))
    hand_total = int(slot_map.get("hand_total", len(hand_map)))

    out: list[dict[str, Any]] = []
    for rec in recs:
        r = dict(rec)
        tgt = dict(r.get("target") or {})
        kind = tgt.get("kind", "")
        name = tgt.get("name_zh") or ""

        if kind == "buy":
            sim_idx = int(tgt.get("slot", 0))
            if 0 <= sim_idx < len(shop_map):
                orig = shop_map[sim_idx]
                tgt["slot"] = orig
                tgt["total"] = max(shop_total, orig + 1)
                if orig != sim_idx and name:
                    r["label_zh"] = f"购买酒馆 [{orig + 1}] {name}"
        elif kind in ("sell", "activate"):
            sim_idx = int(tgt.get("slot", 0))
            if 0 <= sim_idx < len(board_map):
                orig = board_map[sim_idx]
                tgt["slot"] = orig
                tgt["total"] = max(board_total, orig + 1)
                if orig != sim_idx and name:
                    verb = "出售场面" if kind == "sell" else "激活场面"
                    r["label_zh"] = f"{verb} [{orig + 1}] {name}"
        elif kind == "play":
            sim_h = int(tgt.get("hand_idx", 0))
            if 0 <= sim_h < len(hand_map):
                orig_h = hand_map[sim_h]
                tgt["hand_idx"] = orig_h
                tgt["hand_total"] = max(hand_total, orig_h + 1)
                tgt["board_total"] = max(board_total, int(tgt.get("board_total", 0)))
                if orig_h != sim_h and name:
                    pos = int(tgt.get("board_pos", 0))
                    r["label_zh"] = f"打出手牌 [{orig_h + 1}] {name} 到位置 {pos + 1}"
        elif kind == "magnetize":
            sim_h = int(tgt.get("hand_idx", 0))
            sim_b = int(tgt.get("board_idx", 0))
            if 0 <= sim_h < len(hand_map):
                tgt["hand_idx"] = hand_map[sim_h]
                tgt["hand_total"] = max(hand_total, tgt["hand_idx"] + 1)
            if 0 <= sim_b < len(board_map):
                tgt["board_idx"] = board_map[sim_b]
                tgt["board_total"] = max(board_total, tgt["board_idx"] + 1)
        elif kind == "move":
            sim_src = int(tgt.get("src", 0))
            sim_dst = int(tgt.get("dst", 0))
            if 0 <= sim_src < len(board_map):
                tgt["src"] = board_map[sim_src]
            if 0 <= sim_dst < len(board_map):
                tgt["dst"] = board_map[sim_dst]
            tgt["board_total"] = max(board_total, tgt.get("src", 0) + 1, tgt.get("dst", 0) + 1)
            if (tgt["src"] != sim_src or tgt["dst"] != sim_dst) and name:
                r["label_zh"] = f"移动 [{tgt['src'] + 1}] {name} 至位置 {tgt['dst'] + 1}"

        r["target"] = tgt
        out.append(r)
    return out


def analyze_snapshot_state(
    advisor: "CoachAdvisor",
    snapshot: dict[str, Any],
    combat_sims: int = 256,
    pos_sims: int = 192,
    positioning_sink: Callable[[Callable[[], dict]], None] | None = None,
    search_budget_ms: int = 0,
    search_sink: Callable[[Callable[[], dict]], None] | None = None,
    search_cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Phase-aware, slot-preserving live snapshot analysis shared by Desktop and FastAPI."""
    phase = str(snapshot.get("phase") or "recruit").strip().lower()
    g, slot_map = snapshot_to_game_with_slot_map(snapshot)
    game_view = json.loads(g.view(0))

    live = bool(snapshot.get("live_options_required"))
    observed_opponent = next((
        op for op in snapshot.get("opponents", [])
        if op.get("player_id") == snapshot.get("next_opponent_id") and op.get("board")
    ), None)
    seen_turn = observed_opponent.get("observed_turn") if observed_opponent else None
    can_simulate = not live or seen_turn is not None

    def paused(reason: str, odds: dict | None = None) -> dict:
        return {
            "game_view": game_view,
            "advice": {
                "mode": "rl_hybrid" if advisor.has_model else "engine_lookahead",
                "model_meta": advisor.checkpoint_meta or None,
                "expected_placement": None,
                "first_prob": None,
                "top4_prob": None,
                "state_value": None,
                "combat_odds": odds,
                "recommendations": [],
                "phase_suppressed": True,
                "suppressed_reason_zh": reason,
                "elapsed_ms": 0.0,
            },
            "positioning": None,
        }

    if phase not in ("recruit", "hero_select", "timewarp"):
        odds = advisor.combat_odds(g, seat=0, sims=combat_sims) if phase == "combat" and can_simulate and not live else None
        return paused(f"{phase_name_zh(phase)}暂停操作推荐", odds)

    if slot_map.get("choice_kind") == "detective":
        if seen_turn != snapshot.get("turn", 0) - 1:
            return paused("欠缺下一位对手上一场的阵容，无法确认侦探答案")
        catalog = _catalog_by_id()
        seen_cards = {_resolve_card_id(row.get("card_id", ""), catalog) for row in observed_opponent["board"]}
        card_ids = [
            _resolve_card_id(option["card_id"], catalog)
            for option in snapshot["pending_choice"]["options"]
        ]
        matches = [i for i, card in enumerate(card_ids) if card in seen_cards]
        if len(matches) != 1:
            return paused("已知阵容无法唯一确定侦探答案")
        action = dict(taverngym.layout())["A_CHOOSE"] + matches[0]
        if not g.legal_mask(0)[action]:
            return paused("等待客户端确认侦探选择")
        label, target = advisor._describe_action(action, game_view)
        result = paused("")
        result["advice"].update(
            phase_suppressed=False, suppressed_reason_zh=None,
            recommendations=[{"action": action, "action_name": taverngym.action_name(action),
                              "label_zh": label, "target": target, "source": "observed_warband"}],
        )
        return result

    if slot_map.get("choice_kind"):
        if not advisor.has_model:
            return paused("已识别可选项，加载模型后可排序")
        layout = dict(taverngym.layout())
        count = len(snapshot["pending_choice"]["options"])
        allowed = set(range(layout["A_CHOOSE"], layout["A_CHOOSE"] + count))
        rec = advisor.recommend(g, top_k=5, allowed_actions=allowed, include_combat=False)
        ck = slot_map["choice_kind"]
        if search_budget_ms > 0 and ck in ("hero_select", "timewarp") and advisor._should_search_rerank(rec, choice_kind=ck):
            def run_choice_search() -> dict[str, Any]:
                return advisor.search_rerank(
                    g,
                    rec,
                    seat=0,
                    choice_kind=ck,
                    time_budget_ms=search_budget_ms,
                    cancel_check=search_cancel_check,
                )

            if search_sink is None:
                rec = run_choice_search()
            else:
                search_sink(run_choice_search)
        return {"game_view": game_view, "advice": rec, "positioning": None}

    if phase in ("hero_select", "timewarp") or any(
        snapshot.get(key) for key in ("in_timewarp", "bacon_in_timewarp", "pending_choice", "pending_options")
    ):
        return paused("当前处于待选界面，等待完整且可重建的候选")
    if live and not snapshot.get("client_options"):
        return paused("等待客户端给出可操作的酒馆局面")

    allowed = None
    can_position = can_simulate and not slot_map["board_dropped"]
    def position() -> dict | None:
        if not can_position:
            return None

        def calculate() -> dict:
            result = advisor.optimize_positioning(g, seat=0, sims_per_eval=pos_sims)
            if live:
                result["opponent_observed_turn"] = seen_turn
            return result

        if positioning_sink is None:
            return calculate()
        positioning_sink(calculate)
        return None

    if live:
        allowed = _confirmed_live_actions(advisor, g, snapshot, game_view, slot_map)
        # Recruit policy and positioning search serve different decisions.
        move_start = dict(taverngym.layout())["A_MOVE"]
        allowed = {action for action in allowed if action < move_start}
        if not allowed:
            result = paused("当前没有已核对的招募建议")
            result["positioning"] = position()
            return result
    def finalize_recruit_rec(raw_rec: dict[str, Any]) -> dict[str, Any]:
        out_rec = dict(raw_rec)
        remapped = _remap_recommendation_slots(out_rec.get("recommendations", []), slot_map)
        recs = [_resolve_recommended_target(advisor, item, slot_map) for item in remapped]
        out_rec["recommendations"] = [item for item in recs if item is not None]
        if not live and (snapshot.get("hero_power_used") or snapshot.get("hero_power_exhausted")):
            out_rec["recommendations"] = [
                r for r in out_rec["recommendations"] if (r.get("target") or {}).get("kind") != "hero_power"
            ]
        if live and can_simulate and isinstance(out_rec.get("combat_odds"), dict):
            out_rec["combat_odds"] = {**out_rec["combat_odds"], "opponent_observed_turn": seen_turn}
        return out_rec

    raw_rec = advisor.recommend(
        g, seat=0, top_k=5, combat_sims=combat_sims,
        allowed_actions=allowed, include_combat=can_simulate, detailed_combat=live,
        client_only_actions=slot_map.get("client_only_actions"),
    )
    if search_budget_ms > 0 and advisor.has_model and advisor._should_search_rerank(raw_rec, choice_kind=None):
        def run_recruit_search() -> dict[str, Any]:
            reranked = advisor.search_rerank(
                g,
                raw_rec,
                seat=0,
                choice_kind=None,
                time_budget_ms=search_budget_ms,
                client_only_actions=slot_map.get("client_only_actions"),
                cancel_check=search_cancel_check,
            )
            return finalize_recruit_rec(reranked)

        if search_sink is None:
            rec = run_recruit_search()
        else:
            rec = finalize_recruit_rec(raw_rec)
            search_sink(run_recruit_search)
    else:
        rec = finalize_recruit_rec(raw_rec)
    return {"game_view": game_view, "advice": rec, "positioning": position()}


def _target_choices(
    game: taverngym.Game, action: int, option: dict, entity_map: dict, choose_start: int,
) -> tuple[taverngym.Game, dict] | None:
    verified = {t.get("entity_id") for t in option["targets"] if t["error"] == "NONE"}
    if not verified:
        return None
    branch = game.copy()
    try:
        branch.step(0, action)
    except ValueError:
        return None
    result = _verified_pending_targets(branch, verified, entity_map, choose_start)
    return (branch, result) if result else None


def _verified_pending_targets(branch: taverngym.Game, verified: set[int], entity_map: dict, choose_start: int) -> dict:
    view = json.loads(branch.view(0))
    pending = view["me"].get("pending") or {}
    if pending.get("kind") != "target":
        return {}
    legal = branch.legal_mask(0)
    result = {}
    for index, eid in enumerate(pending.get("targets", [])):
        mapped = entity_map.get(eid)
        if mapped and mapped["entity_id"] in verified and legal[choose_start + index]:
            result[choose_start + index] = mapped
    return result


_SCARAB_OPTIONS = {
    "BG27_084": ("BG27_084t", "BG27_084t2"),
    "BG27_084_G": ("BG27_084_Gt", "BG27_084_Gt2"),
}


def _verified_scarab_choices(game: taverngym.Game, action: int, option: dict, entity_map: dict, choose_start: int):
    cards = _SCARAB_OPTIONS.get(option.get("card_id"))
    if cards is None:
        return None
    branch = game.copy()
    branch.step(0, action)
    pending = json.loads(branch.view(0))["me"].get("pending") or {}
    if pending.get("kind") != "choose_one" or (pending.get("source") or {}).get("id") != option["card_id"]:
        return None
    legal = branch.legal_mask(0)
    choices = {}
    for sub in option.get("sub_options", []):
        card_id = sub.get("card_id")
        if sub["error"] != "NONE" or card_id not in cards:
            continue
        choice = choose_start + cards.index(card_id)
        if legal[choice]:
            targets = _target_choices(branch, choice, sub, entity_map, choose_start)
            if targets is not None:
                choices[choice] = (sub, targets)
    return (branch, choices) if choices else None


def _resolve_recommended_target(advisor: "CoachAdvisor", rec: dict, slots: dict) -> dict | None:
    selection = slots.get("target_choices", {}).get(rec["action"])
    compound = slots.get("compound_choices", {}).get(rec["action"])
    if compound is not None:
        branch, options = compound
        choices = advisor.recommend(branch, top_k=1, allowed_actions=set(options), include_combat=False)["recommendations"]
        if not choices and len(options) > 1:
            return None
        choice = choices[0]["action"] if choices else next(iter(options))
        sub, selection = options[choice]
        name = advisor.card_name_zh(sub["card_id"], default_label="抉择")
        rec = {
            **rec,
            "label_zh": f'{rec["label_zh"]} → {name}',
            "target": {**rec["target"], "sub_option": {"card_id": sub["card_id"], "index": sub["index"]}},
        }
    if selection is None:
        return rec
    branch, options = selection
    target_result = advisor.recommend(branch, top_k=1, allowed_actions=set(options), include_combat=False)
    choices = target_result["recommendations"]
    if not choices and len(options) > 1:
        return None
    action = choices[0]["action"] if choices else next(iter(options))
    selected = options[action]
    name = advisor.card_name_zh(selected.get("card_id"), default_label="目标随从")
    return {
        **rec,
        "label_zh": f'{rec["label_zh"]} → {name}（{selected["zone"]}第 {selected["slot"] + 1} 位）',
        "target": {**rec["target"], "cast_target": selected},
    }


def _confirmed_live_actions(
    advisor: "CoachAdvisor", game: taverngym.Game, snapshot: dict, view: dict, slot_map: dict,
) -> set[int]:
    options = [
        opt for opt in snapshot["client_options"]
        if opt["error"] == "NONE" and (not opt.get("complex") or opt.get("card_id") in _SCARAB_OPTIONS)
    ]
    by_entity = {opt.get("entity_id"): opt for opt in options}
    buttons = {opt.get("card_id") for opt in options}
    buy_targets = {
        t.get("entity_id")
        for opt in options if str(opt.get("card_id", "")).startswith("TB_BaconShop_DragBuy")
        for t in opt["targets"] if t["error"] == "NONE"
    }
    sell_targets = {
        t.get("entity_id")
        for opt in options if opt.get("card_id") == "TB_BaconShop_DragSell"
        for t in opt["targets"] if t["error"] == "NONE"
    }

    def entity(zone: str, index: int) -> dict:
        return snapshot[zone][slot_map[zone][index]]

    entity_map = {}
    for zone, label in (("board", "场上"), ("shop", "酒馆")):
        for index, item in enumerate(view["me"].get(zone, [])):
            raw = entity(zone, index)
            target_data = {"entity_id": raw.get("entity_id"), "card_id": raw.get("card_id"),
                           "zone": label, "slot": slot_map[zone][index]}
            for key in ("eid", "sid"):
                if item.get(key) is not None:
                    entity_map[item[key]] = target_data

    allowed = set()
    slot_map["target_choices"] = {}
    slot_map["compound_choices"] = {}
    slot_map["client_only_actions"] = set()
    layout = dict(taverngym.layout())
    legal = game.legal_mask(0)
    for action, valid in enumerate(legal):
        if not valid:
            if layout["A_HERO_POWER"] <= action < layout["A_DARK_GIFT"]:
                slot = action - layout["A_HERO_POWER"]
                powers = slot_map["hero_powers"]
                power = powers[slot] if slot < len(powers) else {}
                opt = by_entity.get(power.get("entity_id"))
                # Holmes can be activated in the client for an opponent board the
                # client has not revealed. Do not invent that warband in the simulator.
                if (
                    power.get("card_id") == "BG23_HERO_303p2" and not power.get("exhausted")
                    and opt is not None and opt.get("card_id") == power["card_id"] and not opt["targets"]
                ):
                    allowed.add(action)
                    slot_map["client_only_actions"].add(action)
            continue
        _, target = advisor._describe_action(action, view)
        kind = target.get("kind")
        if kind == "end_turn":
            confirmed = any(o["type"] == "END_TURN" for o in options)
        elif kind == "refresh":
            confirmed = "TB_BaconShop_8p_Reroll_Button" in buttons
        elif kind == "freeze":
            confirmed = "TB_BaconShopLockAll_Button" in buttons
        elif kind == "upgrade":
            confirmed = f'TB_BaconShopTechUp{target["to_tier"]:02}_Button' in buttons
        elif kind == "buy":
            confirmed = entity("shop", target["slot"]).get("entity_id") in buy_targets
        elif kind == "sell":
            confirmed = entity("board", target["slot"]).get("entity_id") in sell_targets
        elif kind == "move":
            source = entity("board", target["src"])
            confirmed = not slot_map["board_dropped"] and any(
                opt.get("entity_id") == source.get("entity_id") and not opt["targets"] for opt in options
            )
        elif kind == "activate":
            source = entity("board", target["slot"])
            matching = [
                opt for opt in options if opt["type"] == "POWER"
                and opt.get("entity_id") == source.get("entity_id") and opt.get("card_id") == source.get("card_id")
            ]
            targeted = next((opt for opt in matching if opt["targets"]), None)
            if targeted is not None:
                choices = _target_choices(game, action, targeted, entity_map, layout["A_CHOOSE"])
                confirmed = choices is not None
                if choices is not None:
                    slot_map["target_choices"][action] = choices
            else:
                # The ordinary drag/reorder button is also a targetless POWER entry.
                confirmed = len(matching) == 2
        elif kind in ("play", "magnetize"):
            hand = entity("hand", target["hand_idx"])
            opt = by_entity.get(hand.get("entity_id"))
            if hand.get("unplayable") or opt is None:
                confirmed = False
            elif kind == "magnetize":
                dst = entity("board", target["board_idx"]).get("entity_id")
                if opt["targets"]:
                    confirmed = any(t.get("entity_id") == dst and t["error"] == "NONE" for t in opt["targets"])
                else:
                    # Positional Magnetic is logged as POWER + selectedPosition,
                    # with selectedTarget=0. A compacted board loses that address.
                    confirmed = not slot_map["board_dropped"] and "MAGNETIC" in hand.get("keywords", [])
            else:
                position = target["board_pos"]
                sim_hand = (action - layout["A_PLAY"]) // layout["N_POS"]
                magnet_at_position = position < layout["N_BOARD"] and legal[
                    layout["A_MAGNETIZE"] + sim_hand * layout["N_BOARD"] + position
                ]
                confirmed = (
                    not slot_map["board_dropped"]
                    and position <= len(snapshot.get("board", [])) and not magnet_at_position
                )
                if confirmed and opt.get("complex"):
                    choices = _verified_scarab_choices(game, action, opt, entity_map, layout["A_CHOOSE"])
                    confirmed = choices is not None
                    if choices is not None:
                        slot_map["compound_choices"][action] = choices
                elif confirmed and opt["targets"]:
                    choices = _target_choices(game, action, opt, entity_map, layout["A_CHOOSE"])
                    confirmed = choices is not None
                    if choices is not None:
                        slot_map["target_choices"][action] = choices
        elif kind == "hero_power":
            powers = slot_map["hero_powers"]
            slot = target["slot"]
            opt = by_entity.get(powers[slot].get("entity_id")) if slot < len(powers) else None
            confirmed = (
                opt is not None and opt.get("card_id") == powers[slot]["card_id"]
                and not powers[slot].get("exhausted")
            )
            if confirmed and opt["targets"]:
                choices = _target_choices(game, action, opt, entity_map, layout["A_CHOOSE"])
                confirmed = choices is not None
                if choices is not None:
                    slot_map["target_choices"][action] = choices
        else:
            confirmed = False
        if confirmed:
            allowed.add(action)
    return allowed


def _validate_onnx_session_contract(sess: Any, live_contract: dict[str, Any]) -> None:
    """Verify actual ONNX input/output tensor names, exact types, static dims, and a dry-run forward pass."""
    inputs = {inp.name: inp for inp in sess.get_inputs()}
    expected_inputs = {
        "features": (int(live_contract["obs_floats"]), ("tensor(float)",)),
        "cards": (int(live_contract["obs_cards"]), ("tensor(int32)", "tensor(int64)")),
        "action_mask": (int(live_contract["n_actions"]), ("tensor(bool)",)),
    }
    for name, (exp_dim, allowed_types) in expected_inputs.items():
        if name not in inputs:
            raise RuntimeError(f"Gate G2 ONNX tensor contract violation: missing input '{name}'.")
        inp = inputs[name]
        t_low = str(getattr(inp, "type", "")).strip().lower()
        if t_low not in allowed_types:
            raise RuntimeError(
                f"Gate G2 ONNX tensor contract violation: input '{name}' has type '{inp.type}', "
                f"expected one of {allowed_types}."
            )
        shape = list(getattr(inp, "shape", []) or [])
        if len(shape) != 2:
            raise RuntimeError(
                f"Gate G2 ONNX tensor contract violation: input '{name}' has rank {len(shape)} (shape={shape}), expected rank 2."
            )
        last_dim = shape[-1]
        if not isinstance(last_dim, int) or last_dim != exp_dim:
            raise RuntimeError(
                f"Gate G2 ONNX tensor contract violation: input '{name}' dim={last_dim!r}, expected static int {exp_dim}."
            )

    outputs = list(sess.get_outputs())
    if len(outputs) < 3:
        raise RuntimeError(
            f"Gate G2 ONNX tensor contract violation: expected 3 outputs (logits, value, placement), got {len(outputs)}."
        )
    # Real 1-sample dry-run verifies end-to-end runtime dtypes, dynamic batching, and exact output shapes
    try:
        cards_dtype = np.int64 if str(inputs["cards"].type).strip().lower() == "tensor(int64)" else np.int32
        feeds = {
            "features": np.zeros((1, int(live_contract["obs_floats"])), dtype=np.float32),
            "cards": np.zeros((1, int(live_contract["obs_cards"])), dtype=cards_dtype),
            "action_mask": np.ones((1, int(live_contract["n_actions"])), dtype=bool),
        }
        outs = sess.run(None, feeds)
    except Exception as e:
        raise RuntimeError(f"Gate G2 ONNX tensor contract violation: dry-run inference failed: {e}") from e

    if len(outs) < 3:
        raise RuntimeError(f"Gate G2 ONNX tensor contract violation: dry-run returned {len(outs)} outputs, expected 3.")
    logits_out, val_out, pl_out = np.asarray(outs[0]), np.asarray(outs[1]), np.asarray(outs[2])
    if logits_out.shape != (1, int(live_contract["n_actions"])):
        raise RuntimeError(
            f"Gate G2 ONNX tensor contract violation: logits output shape={logits_out.shape}, "
            f"expected (1, {live_contract['n_actions']})."
        )
    if val_out.size != 1:
        raise RuntimeError(f"Gate G2 ONNX tensor contract violation: value output shape={val_out.shape}, expected 1 scalar.")
    if pl_out.shape != (1, 8):
        raise RuntimeError(f"Gate G2 ONNX tensor contract violation: placement output shape={pl_out.shape}, expected (1, 8).")


class CoachAdvisor:
    """Real-time and post-game Battlegrounds coach combining TavernGym search and optional RL policy."""

    def __init__(self, checkpoint_path: str | Path | None = None, device: str = "cpu"):
        self.device_str = str(device)
        self.model: EntityTransformer | None = None
        self.onnx_session: Any | None = None
        self.checkpoint_meta: dict[str, Any] = {}
        self.catalog = _catalog_by_id()
        if checkpoint_path and Path(checkpoint_path).is_file():
            self.load_model(checkpoint_path)

    @property
    def has_model(self) -> bool:
        return self.model is not None or self.onnx_session is not None

    def load_model(self, checkpoint_path: str | Path, strict_contract: bool = True) -> dict[str, Any]:
        p = Path(checkpoint_path)
        if p.suffix.lower() == ".onnx":
            import onnxruntime as ort

            sidecar = p.with_suffix(p.suffix + ".meta.json")
            meta_payload: dict[str, Any] = {}
            live_contract = current_engine_contract()
            if sidecar.is_file():
                meta_payload = json.loads(sidecar.read_text(encoding="utf-8"))
                saved_contract = meta_payload.get("contract") or {}
                if strict_contract and saved_contract.get("source_hash") != live_contract["source_hash"]:
                    raise RuntimeError(
                        "Gate G2 contract violation: ONNX model was exported from TavernGym "
                        f"source_hash={saved_contract.get('source_hash')} (patch {saved_contract.get('game_version')}), "
                        f"but current runtime is source_hash={live_contract['source_hash']} "
                        f"(patch {live_contract['game_version']})."
                    )
            elif strict_contract:
                raise RuntimeError(
                    f"Gate G2 contract violation: missing ONNX sidecar metadata '{sidecar.name}'. "
                    "Re-export the model with EntityTransformer.export_onnx() or pass strict_contract=False."
                )
            new_session = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            if strict_contract:
                _validate_onnx_session_contract(new_session, live_contract)
            self.onnx_session = new_session
            self.model = None
            self.checkpoint_meta = {
                "path": str(p),
                "name": p.name,
                "backend": "onnx_cpu",
                "iteration": meta_payload.get("iteration", 0),
                "contract": meta_payload.get("contract", {}),
                "params": meta_payload.get("params", 0),
            }
            return self.checkpoint_meta

        import torch
        from training.models.checkpoint import load_checkpoint

        self.model, payload = load_checkpoint(p, device=torch.device(self.device_str), strict_contract=strict_contract)
        self.model.eval()
        self.onnx_session = None
        self.checkpoint_meta = {
            "path": str(p),
            "name": p.name,
            "backend": "pytorch",
            "iteration": payload.get("iteration", 0),
            "contract": payload.get("contract", {}),
            "params": self.model.count_parameters(),
        }
        return self.checkpoint_meta

    def unload_model(self) -> None:
        self.model = None
        self.onnx_session = None
        self.checkpoint_meta = {}

    def infer(
        self,
        features: np.ndarray,
        cards: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Run single-state forward inference via active ONNX CPU session or PyTorch model."""
        if self.onnx_session is not None:
            feeds = {
                "features": features.astype(np.float32, copy=False)[None, :],
                "cards": cards.astype(np.int32, copy=False)[None, :],
                "action_mask": mask.astype(bool, copy=False)[None, :],
            }
            logits, val, pl_logits = self.onnx_session.run(None, feeds)
            return logits[0], float(val[0]), pl_logits[0]
        if self.model is not None:
            import torch

            dev = torch.device(self.device_str)
            with torch.no_grad():
                f_t = torch.from_numpy(features.copy()).unsqueeze(0).to(dev)
                c_t = torch.from_numpy(cards.copy()).unsqueeze(0).to(dev)
                m_t = torch.from_numpy(mask.copy()).unsqueeze(0).to(dev)
                logits, val, pl_logits = self.model(f_t, c_t, m_t)
            return logits[0].cpu().numpy(), float(val[0].item()), pl_logits[0].cpu().numpy()
        raise RuntimeError("No RL model loaded in CoachAdvisor")

    def combat_odds(
        self, g: taverngym.Game, seat: int = 0, opp_seat: int | None = None, sims: int = 512,
        *, detailed: bool = False,
    ) -> dict[str, Any]:
        v = json.loads(g.view(seat))
        if opp_seat is None:
            opp_seat = v["me"].get("next_opponent")
            if opp_seat is None or opp_seat == seat:
                opp_seat = 1 if seat == 0 else 0
        n = max(32, min(5000, sims))
        result = _dbg(g, cmd="combat_preview", a=seat, b=int(opp_seat), n=n, details=detailed)
        win = float(result.get("win_a", 0.0))
        loss = float(result.get("win_b", 0.0))
        tie = float(result.get("tie", 0.0))
        avg_dmg_dealt = float(result.get("avg_damage_by_a", 0.0)) * win
        avg_dmg_taken = float(result.get("avg_damage_by_b", 0.0)) * loss
        my_ehp = int(v["me"].get("health", 30)) + int(v["me"].get("armor", 0))
        lethal_risk = loss if float(result.get("avg_damage_by_b", 0.0)) >= my_ehp else 0.0
        if detailed:
            trials = [trial for trial in result["trials"] if not trial["truncated"]]
            if trials:
                return _odds_from_combat_trials(trials, seat, int(opp_seat))
        return {
            "seat": seat,
            "opp_seat": int(opp_seat),
            "sims": n,
            "win": round(win, 4),
            "tie": round(tie, 4),
            "loss": round(loss, 4),
            "avg_dmg_dealt": round(avg_dmg_dealt, 2),
            "avg_dmg_taken": round(avg_dmg_taken, 2),
            "lethal_risk_est": round(lethal_risk, 4),
        }

    def _apply_order(self, g: taverngym.Game, seat: int, target_eids: list[int]) -> taverngym.Game:
        """Reorder seat's warband on a copy of `g` to match `target_eids` via legal Move actions."""
        gc = g.copy()
        layout = dict(taverngym.layout())
        a_move, n_board = layout["A_MOVE"], layout["N_BOARD"]
        for dst, eid in enumerate(target_eids):
            board = json.loads(gc.view(seat))["me"]["board"]
            src = next((i for i, m in enumerate(board) if m["eid"] == eid), None)
            if src is not None and src != dst:
                act = a_move + src * n_board + dst
                if gc.legal_mask(seat)[act]:
                    gc.step(seat, act)
        return gc

    def optimize_positioning(
        self,
        g: taverngym.Game,
        seat: int = 0,
        opp_seat: int | None = None,
        sims_per_eval: int = 256,
        max_candidates: int = 24,
    ) -> dict[str, Any]:
        """Search optimal warband ordering using TavernGym's exact combat simulator."""
        t0 = time.perf_counter()
        v = json.loads(g.view(seat))
        board = v["me"]["board"]
        if len(board) <= 1:
            base = self.combat_odds(g, seat, opp_seat, sims=sims_per_eval)
            return {
                "improved": False,
                "current_odds": base,
                "best_odds": base,
                "delta_win": 0.0,
                "best_order": [
                    {
                        "index": i,
                        "eid": m["eid"],
                        "card_id": m["id"],
                        "name_zh": self.card_name_zh(m.get("id"), m.get("name_zh") or m.get("name"), default_label="未知随从"),
                    }
                    for i, m in enumerate(board)
                ],
                "evaluated": 1,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        eids = [m["eid"] for m in board]
        meta_by_eid = {m["eid"]: m for m in board}
        base_odds = self.combat_odds(g, seat, opp_seat, sims=sims_per_eval)
        best_score = base_odds["win"] + 0.5 * base_odds["tie"] - 0.01 * base_odds["avg_dmg_taken"]
        best_odds = base_odds
        best_order = list(eids)
        evaluated = 1

        # Exact permutation for <= 4 minions (at most 24); greedy adjacent + pairwise swap search for 5..7
        def swaps(order: list[int]):
            for i, j in itertools.combinations(range(len(order)), 2):
                cand = order.copy()
                cand[i], cand[j] = cand[j], cand[i]
                yield cand

        if len(eids) <= 4:
            candidates = [list(p) for p in itertools.permutations(eids) if list(p) != eids]
        else:
            candidates = [list(reversed(eids)), *swaps(eids)]
            candidates = candidates[:max_candidates]

        visited = {tuple(eids)}

        def score_order(cand: list[int]) -> None:
            nonlocal evaluated, best_score, best_odds, best_order
            if tuple(cand) in visited:
                return
            visited.add(tuple(cand))
            gc = self._apply_order(g, seat, cand)
            if [m["eid"] for m in json.loads(gc.view(seat))["me"]["board"]] != cand:
                return
            odds = self.combat_odds(gc, seat, opp_seat, sims=sims_per_eval)
            evaluated += 1
            score = odds["win"] + 0.5 * odds["tie"] - 0.01 * odds["avg_dmg_taken"]
            if score > best_score + 0.005:
                best_score = score
                best_odds = odds
                best_order = cand

        for cand in candidates:
            score_order(cand)
        if len(eids) > 4 and best_order != eids:
            for cand in itertools.islice(swaps(best_order), max_candidates // 2):
                score_order(cand)

        if best_order != eids:
            # Reuse the same new set of combat seeds in both arms. Screening
            # scores selected the candidate and are not used for confirmation.
            state = json.loads(g.state_json())
            state["seed"] ^= 0x54BD91F3
            fresh = taverngym.Game.from_json(json.dumps(state))
            reordered = self._apply_order(fresh, seat, best_order)
            opponent = base_odds["opp_seat"]
            n = max(128, min(1024, sims_per_eval * 2))
            original_trials = _dbg(fresh, cmd="combat_preview", a=seat, b=opponent, n=n, details=True)["trials"]
            candidate_trials = _dbg(reordered, cmd="combat_preview", a=seat, b=opponent, n=n, details=True)["trials"]

            def trial_score(trial: dict) -> float:
                return (1.0, 0.0, 0.5)[trial["winner"]] - 0.01 * trial["damage_taken"]

            pairs = [
                (original, candidate)
                for original, candidate in zip(original_trials, candidate_trials, strict=True)
                if not original["truncated"] and not candidate["truncated"]
            ]
            differences = np.array([trial_score(candidate) - trial_score(original) for original, candidate in pairs])
            if differences.size > 1 and differences.mean() - 1.96 * differences.std(ddof=1) / np.sqrt(differences.size) > 0:
                original, candidate = zip(*pairs, strict=True)
                base_odds = _odds_from_combat_trials(original, seat, opponent)
                best_odds = _odds_from_combat_trials(candidate, seat, opponent)
            else:
                best_order, best_odds = list(eids), base_odds

        return {
            "improved": best_order != eids,
            "current_odds": base_odds,
            "best_odds": best_odds,
            "delta_win": round(best_odds["win"] - base_odds["win"], 4),
            "best_order": [
                {
                    "index": idx,
                    "eid": eid,
                    "card_id": meta_by_eid[eid]["id"],
                    "name": meta_by_eid[eid]["name"],
                    "name_zh": self.card_name_zh(
                        meta_by_eid[eid].get("id"),
                        meta_by_eid[eid].get("name_zh") or meta_by_eid[eid].get("name"),
                        default_label="未知随从",
                    ),
                    "atk": meta_by_eid[eid]["atk"],
                    "hp": meta_by_eid[eid]["hp"],
                }
                for idx, eid in enumerate(best_order)
            ],
            "evaluated": evaluated,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def card_name_zh(
        self,
        card_id: str | None,
        fallback: str | None = None,
        default_label: str = "未知卡牌",
    ) -> str:
        """Resolve official Blizzard Chinese card name and never expose raw IDs or unlocalized English."""
        entry: dict[str, Any] | None = None
        if card_id:
            resolved = _resolve_card_id(card_id, self.catalog)
            entry = self.catalog.get(resolved) or self.catalog.get(card_id)
            if entry:
                zh = entry.get("name_zh")
                if is_valid_zh_name(zh):
                    return str(zh).strip()
        if is_valid_zh_name(fallback):
            return str(fallback).strip()
        if entry:
            kind_lbl = _KIND_FALLBACK_ZH.get(str(entry.get("kind") or "").lower())
            if kind_lbl:
                return kind_lbl
        if card_id:
            cid_up = card_id.upper()
            if "HERO" in cid_up:
                return "未知英雄"
            if "_HP" in cid_up or "HEROPOWER" in cid_up:
                return "英雄技能"
        return default_label

    def _describe_action(self, action_idx: int, view: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        raw = taverngym.action_name(action_idx)
        me = view["me"]
        layout = dict(taverngym.layout())
        if action_idx == layout["A_END"]:
            return "结束本回合", {"kind": "end_turn"}
        if action_idx == layout["A_REFRESH"]:
            return "刷新酒馆", {"kind": "refresh"}
        if action_idx == layout["A_FREEZE"]:
            return "冻结/解冻酒馆", {"kind": "freeze"}
        if action_idx == layout["A_UPGRADE"]:
            to_tier = int(me.get("tier", 1)) + 1
            return f"升级酒馆 (至 {to_tier} 本)", {"kind": "upgrade", "to_tier": to_tier}
        if layout["A_HERO_POWER"] <= action_idx < layout["A_DARK_GIFT"]:
            slot = action_idx - layout["A_HERO_POWER"]
            hps = me.get("hero_powers") or ([me["hero_power"]] if me.get("hero_power") else [])
            hp_obj = hps[slot] if slot < len(hps) else None
            if isinstance(hp_obj, dict):
                hp_name = self.card_name_zh(hp_obj.get("id"), hp_obj.get("name_zh") or hp_obj.get("name"), default_label="英雄技能")
                return f"使用英雄技能：{hp_name}", {"kind": "hero_power", "slot": slot, "name_zh": hp_name}
            if isinstance(hp_obj, str):
                hp_name = self.card_name_zh(hp_obj, default_label="英雄技能")
                return f"使用英雄技能：{hp_name}", {"kind": "hero_power", "slot": slot, "name_zh": hp_name}
            return f"使用英雄技能 #{slot + 1}", {"kind": "hero_power", "slot": slot}
        if action_idx == layout["A_DARK_GIFT"]:
            return "使用黑暗赠礼", {"kind": "dark_gift"}
        if action_idx == layout["A_CANCEL"]:
            return "取消当前目标选择", {"kind": "cancel"}
        if layout["A_BUY"] <= action_idx < layout["A_SELL"]:
            i = action_idx - layout["A_BUY"]
            shop = me.get("shop") or []
            if i < len(shop):
                c = shop[i]
                name = self.card_name_zh(c.get("id"), c.get("name_zh") or c.get("name"), default_label="酒馆随从")
                return f"购买酒馆 [{i + 1}] {name}", {
                    "kind": "buy",
                    "slot": i,
                    "total": len(shop),
                    "card_id": c.get("id"),
                    "name_zh": name,
                }
        if layout["A_SELL"] <= action_idx < layout["A_ACTIVATE"]:
            i = action_idx - layout["A_SELL"]
            board = me.get("board") or []
            if i < len(board):
                c = board[i]
                name = self.card_name_zh(c.get("id"), c.get("name_zh") or c.get("name"), default_label="场面随从")
                return f"出售场面 [{i + 1}] {name}", {
                    "kind": "sell",
                    "slot": i,
                    "total": len(board),
                    "card_id": c.get("id"),
                    "name_zh": name,
                }
        if layout["A_ACTIVATE"] <= action_idx < layout["A_CHOOSE"]:
            i = action_idx - layout["A_ACTIVATE"]
            board = me.get("board") or []
            if i < len(board):
                c = board[i]
                name = self.card_name_zh(c.get("id"), c.get("name_zh") or c.get("name"), default_label="场面随从")
                return f"激活场面 [{i + 1}] {name}", {
                    "kind": "activate",
                    "slot": i,
                    "total": len(board),
                    "card_id": c.get("id"),
                    "name_zh": name,
                }
        if layout["A_CHOOSE"] <= action_idx < layout["A_PLAY"]:
            i = action_idx - layout["A_CHOOSE"]
            pending = me.get("pending") or {}
            opts = pending.get("options") or pending.get("choices") or pending.get("targets") or []
            if pending.get("kind") == "timewarp" and i == len(opts):
                return "离开时空酒馆", {"kind": "choose", "slot": i, "total": len(opts) + 1, "name_zh": "离开时空酒馆"}
            if i < len(opts) and isinstance(opts[i], dict):
                opt = opts[i]
                name = self.card_name_zh(opt.get("id"), opt.get("name_zh") or opt.get("name"), default_label="待选卡牌")
                return f"选择 [{i + 1}] {name}", {
                    "kind": "choose",
                    "slot": i,
                    "total": len(opts),
                    "card_id": opt.get("id"),
                    "name_zh": name,
                }
            return f"选择待选选项 [{i + 1}]", {"kind": "choose", "slot": i, "total": max(3, len(opts))}
        if layout["A_PLAY"] <= action_idx < layout["A_MAGNETIZE"]:
            k = action_idx - layout["A_PLAY"]
            h, pos = divmod(k, layout["N_POS"])
            hand = me.get("hand") or []
            board = me.get("board") or []
            if h < len(hand):
                c = hand[h]
                name = self.card_name_zh(c.get("id"), c.get("name_zh") or c.get("name"), default_label="手牌")
                return f"打出手牌 [{h + 1}] {name} 到位置 {pos + 1}", {
                    "kind": "play",
                    "hand_idx": h,
                    "hand_total": len(hand),
                    "board_pos": pos,
                    "board_total": len(board),
                    "card_id": c.get("id"),
                    "name_zh": name,
                }
        if layout["A_MAGNETIZE"] <= action_idx < layout["A_MOVE"]:
            k = action_idx - layout["A_MAGNETIZE"]
            h, b = divmod(k, layout["N_BOARD"])
            hand = me.get("hand") or []
            board = me.get("board") or []
            if h < len(hand) and b < len(board):
                hc, bc = hand[h], board[b]
                hname = self.card_name_zh(hc.get("id"), hc.get("name_zh") or hc.get("name"), default_label="磁力随从")
                bname = self.card_name_zh(bc.get("id"), bc.get("name_zh") or bc.get("name"), default_label="机械随从")
                return f"将 {hname} 磁力吸附到 [{b + 1}] {bname}", {
                    "kind": "magnetize",
                    "hand_idx": h,
                    "hand_total": len(hand),
                    "board_idx": b,
                    "board_total": len(board),
                    "name_zh": hname,
                }
        if layout["A_MOVE"] <= action_idx < layout["N_ACTIONS"]:
            k = action_idx - layout["A_MOVE"]
            src, dst = divmod(k, layout["N_BOARD"])
            board = me.get("board") or []
            if src < len(board):
                c = board[src]
                name = self.card_name_zh(c.get("id"), c.get("name_zh") or c.get("name"), default_label="场面随从")
                return f"移动 [{src + 1}] {name} 至位置 {dst + 1}", {
                    "kind": "move",
                    "src": src,
                    "dst": dst,
                    "board_total": len(board),
                    "card_id": c.get("id"),
                    "name_zh": name,
                }
        return "执行推荐操作", {"kind": "other", "action_name": raw}

    def _describe_action_zh(self, action_idx: int, view: dict[str, Any]) -> str:
        return self._describe_action(action_idx, view)[0]

    def recommend(
        self,
        g: taverngym.Game,
        seat: int = 0,
        top_k: int = 5,
        combat_sims: int = 256,
        allowed_actions: set[int] | None = None,
        include_combat: bool = True,
        detailed_combat: bool = False,
        client_only_actions: set[int] | None = None,
    ) -> dict[str, Any]:
        """Return Top-K coaching recommendations, expected placement, and combat odds."""
        t0 = time.perf_counter()
        v = json.loads(g.view(seat))
        mask_bytes = g.legal_mask(seat)
        mask = np.frombuffer(mask_bytes, dtype=np.uint8).astype(bool)
        if allowed_actions is not None:
            mask &= np.array([i in allowed_actions for i in range(mask.size)])
            if self.has_model and client_only_actions:
                for action in allowed_actions & client_only_actions:
                    mask[action] = True
        legal_indices = np.flatnonzero(mask)
        odds = self.combat_odds(g, seat=seat, sims=combat_sims, detailed=detailed_combat) if include_combat else None

        # Mode A: RL Policy + Value + Placement model loaded (PyTorch or zero-VRAM ONNX CPU)
        if self.has_model and legal_indices.size > 0:
            f_b, c_b = g.observe(seat)
            f_np = np.frombuffer(f_b, dtype="<f4").copy()
            c_np = np.frombuffer(c_b, dtype="<i4").copy()
            logits_np, val_f, pl_np = self.infer(f_np, c_np, mask)
            # Numerically stable softmax in NumPy
            l_shift = logits_np - np.max(logits_np)
            probs = np.exp(l_shift)
            probs /= np.sum(probs)
            p_shift = pl_np - np.max(pl_np)
            pl_probs = np.exp(p_shift)
            pl_probs /= np.sum(pl_probs)
            exp_place = float(np.sum(pl_probs * np.arange(1, 9)))

            backend_src = "rl_onnx_cpu" if self.onnx_session is not None else "rl_18m"
            order = legal_indices[np.argsort(-probs[legal_indices])][:top_k]
            recs = []
            for a in order:
                a_int = int(a)
                label_zh, target = self._describe_action(a_int, v)
                recs.append(
                    {
                        "action": a_int,
                        "action_name": taverngym.action_name(a_int),
                        "label_zh": label_zh,
                        "prob": round(float(probs[a_int]), 4),
                        "source": backend_src,
                        "target": target,
                    }
                )
            return {
                "mode": "rl_hybrid",
                "model_meta": self.checkpoint_meta,
                "expected_placement": round(exp_place, 2),
                "first_prob": round(float(pl_probs[0]), 4),
                "top4_prob": round(float(pl_probs[:4].sum()), 4),
                "state_value": round(val_f, 4),
                "combat_odds": odds,
                "recommendations": recs,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        # Mode B: Engine 1-step Lookahead + Scripted Heuristic (works out of the box with zero weights!)
        if odds is None:
            action = g.bot_action(seat) if g.needs_action(seat) else None
            recommendations = []
            if action in legal_indices:
                label, target = self._describe_action(action, v)
                recommendations.append({"action": action, "label_zh": label, "target": target, "source": "rules_bot"})
            elif allowed_actions and client_only_actions:
                for action in sorted(allowed_actions & client_only_actions)[:top_k]:
                    label, target = self._describe_action(action, v)
                    recommendations.append({
                        "action": action, "action_name": taverngym.action_name(action),
                        "label_zh": f"可用技能：{label}", "target": target, "source": "client_confirmed",
                    })
            return {"mode": "engine_lookahead", "combat_odds": None, "recommendations": recommendations,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        base_score = odds["win"] + 0.5 * odds["tie"] - 0.01 * odds["avg_dmg_taken"]
        candidates = []
        layout = dict(taverngym.layout())
        # Prioritize non-move recruit actions + bot action
        bot_a = g.bot_action(seat) if g.needs_action(seat) else 0
        probe_list = [a for a in legal_indices if a < layout["A_MOVE"]][:14]
        if bot_a in legal_indices and bot_a not in probe_list:
            probe_list.insert(0, int(bot_a))

        for a in probe_list:
            a_int = int(a)
            gc = g.copy()
            try:
                gc.step(seat, a_int)
                c_odds = self.combat_odds(gc, seat=seat, sims=max(64, combat_sims // 2))
                c_score = c_odds["win"] + 0.5 * c_odds["tie"] - 0.01 * c_odds["avg_dmg_taken"]
                delta = c_score - base_score
            except Exception:
                c_odds = odds
                delta = -0.5
            bonus = 0.03 if a_int == bot_a else 0.0
            label_zh, target = self._describe_action(a_int, v)
            candidates.append(
                {
                    "action": a_int,
                    "action_name": taverngym.action_name(a_int),
                    "label_zh": label_zh,
                    "win_after": c_odds["win"],
                    "delta_win": round(c_odds["win"] - odds["win"], 4),
                    "score": round(delta + bonus, 4),
                    "source": "engine_lookahead",
                    "target": target,
                }
            )
        candidates.sort(key=lambda x: -x["score"])
        return {
            "mode": "engine_lookahead",
            "model_meta": None,
            "expected_placement": None,
            "first_prob": None,
            "top4_prob": None,
            "state_value": None,
            "combat_odds": odds,
            "recommendations": candidates[:top_k],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _eval_value_and_placement(self, g: taverngym.Game, seat: int = 0) -> tuple[float, float]:
        """Evaluate a Game state with the loaded RL model's value and 8-way placement heads."""
        f_b, c_b = g.observe(seat)
        f_np = np.frombuffer(f_b, dtype="<f4").copy()
        c_np = np.frombuffer(c_b, dtype="<i4").copy()
        mask = np.frombuffer(g.legal_mask(seat), dtype=np.uint8).astype(bool)
        _, val_f, pl_np = self.infer(f_np, c_np, mask)
        p_shift = pl_np - np.max(pl_np)
        pl_probs = np.exp(p_shift)
        pl_probs /= np.sum(pl_probs)
        exp_place = float(np.sum(pl_probs * np.arange(1, 9)))
        return float(val_f), exp_place

    def _should_search_rerank(
        self,
        rec: dict[str, Any],
        *,
        choice_kind: str | None = None,
    ) -> bool:
        """Gate inference-time lookahead so confident policy picks are not overridden by noisy value estimates."""
        recs = rec.get("recommendations") or []
        if not self.has_model or len(recs) < 2:
            return False
        if choice_kind != "hero_select":
            p0 = float(recs[0].get("prob") or 0.0)
            p1 = float(recs[1].get("prob") or 0.0)
            if p0 - p1 >= 0.35:
                return False
        return True

    def search_rerank(
        self,
        g: taverngym.Game,
        rec: dict[str, Any],
        *,
        seat: int = 0,
        choice_kind: str | None = None,
        time_budget_ms: int = 450,
        max_candidates: int = 4,
        client_only_actions: set[int] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Bounded inference-time lookahead over already-verified legal Top-K candidates.

        Never introduces actions outside `rec["recommendations"]`. Evaluates Hero Select
        (post-selection Turn-1 value/placement), close Timewarp choices, and close recruit
        forks (when Top-1 and Top-2 probabilities are within 0.35).
        """
        recs = list(rec.get("recommendations") or [])
        if time_budget_ms <= 0 or not self._should_search_rerank(rec, choice_kind=choice_kind):
            return rec
        if cancel_check is not None and cancel_check():
            return rec

        t0 = time.perf_counter()
        deadline = t0 + max(0.05, time_budget_ms / 1000.0)
        layout = dict(taverngym.layout())
        move_start = layout["A_MOVE"]
        skip_actions = set(client_only_actions or ())
        pool = recs[:max_candidates]
        tail = recs[max_candidates:]
        scored: list[tuple[float, int, dict[str, Any]]] = []
        evaluated = 0

        for idx, item in enumerate(pool):
            if cancel_check is not None and cancel_check():
                return rec
            action = int(item["action"])
            prior_prob = float(item.get("prob") or 0.0)
            prior_term = 0.15 * float(np.log(max(prior_prob, 1e-6)))
            if action in skip_actions or time.perf_counter() >= deadline:
                scored.append((-1e6 + prior_prob, idx, item))
                continue
            branch = g.copy()
            try:
                if not branch.legal_mask(seat)[action]:
                    scored.append((-1e6 + prior_prob, idx, item))
                    continue
                branch.step(seat, action)
                start_turn = branch.turn
                if choice_kind == "hero_select":
                    # Advance bots through hero select to evaluate the resulting Turn-1 state
                    for _ in range(64):
                        if branch.is_over() or branch.needs_action(seat) or time.perf_counter() >= deadline:
                            break
                        if cancel_check is not None and cancel_check():
                            return rec
                        acted = False
                        for p in range(branch.num_players):
                            if p != seat and branch.needs_action(p):
                                branch.step(p, branch.bot_action(p))
                                acted = True
                        if not acted:
                            break
                elif choice_kind == "timewarp":
                    # Finish remaining Chronum / nested choices greedily under the policy
                    for _ in range(8):
                        if branch.is_over() or branch.turn != start_turn or not branch.needs_action(seat):
                            break
                        if time.perf_counter() >= deadline:
                            break
                        if cancel_check is not None and cancel_check():
                            return rec
                        v_b = json.loads(branch.view(seat))
                        if not v_b["me"].get("pending"):
                            break
                        m_b = np.frombuffer(branch.legal_mask(seat), dtype=np.uint8).astype(bool)
                        legal_b = np.flatnonzero(m_b)
                        if legal_b.size == 0:
                            break
                        f_b, c_b = branch.observe(seat)
                        logits_b, _, _ = self.infer(
                            np.frombuffer(f_b, dtype="<f4").copy(),
                            np.frombuffer(c_b, dtype="<i4").copy(),
                            m_b,
                        )
                        branch.step(seat, int(legal_b[int(np.argmax(logits_b[legal_b]))]))
                else:
                    # 1-2 greedy follow-up recruit steps (non-move) to capture combo/buy-play value
                    for _ in range(2):
                        if branch.is_over() or branch.turn != start_turn or not branch.needs_action(seat):
                            break
                        if time.perf_counter() >= deadline:
                            break
                        if cancel_check is not None and cancel_check():
                            return rec
                        m_b = np.frombuffer(branch.legal_mask(seat), dtype=np.uint8).astype(bool)
                        if m_b[:move_start].any():
                            m_b[move_start:] = False
                        legal_b = np.flatnonzero(m_b)
                        if legal_b.size == 0:
                            break
                        f_b, c_b = branch.observe(seat)
                        logits_b, _, _ = self.infer(
                            np.frombuffer(f_b, dtype="<f4").copy(),
                            np.frombuffer(c_b, dtype="<i4").copy(),
                            m_b,
                        )
                        next_a = int(legal_b[int(np.argmax(logits_b[legal_b]))])
                        if next_a == layout["A_END"]:
                            break
                        branch.step(seat, next_a)

                if cancel_check is not None and cancel_check():
                    return rec
                val_after, exp_place_after = self._eval_value_and_placement(branch, seat=seat)
                # Higher value and lower expected placement are better
                score = 0.5 * val_after - 0.25 * exp_place_after + prior_term
                enriched_item = {
                    **item,
                    "search_expected_placement": round(exp_place_after, 2),
                    "search_value": round(val_after, 4),
                    "search_score": round(score, 4),
                }
                scored.append((score, idx, enriched_item))
                evaluated += 1
            except Exception:
                scored.append((-1e6 + prior_prob, idx, item))

        if evaluated < 2:
            return rec
        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        out = dict(rec)
        out["recommendations"] = [entry[2] for entry in scored] + tail
        out["search_used"] = True
        out["search_evaluated"] = evaluated
        out["search_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return out
