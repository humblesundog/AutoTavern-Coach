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
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import taverngym
from training.models.checkpoint import current_engine_contract, load_checkpoint
from training.models.entity_transformer import EntityTransformer


def _dbg(g: taverngym.Game, **cmd: Any) -> dict[str, Any]:
    return json.loads(g.debug(json.dumps(cmd)))


def _catalog_by_id() -> dict[str, dict]:
    return {c["id"]: c for c in json.loads(taverngym.catalog_json())}


def _base_recruit_game(seed: int = 1) -> taverngym.Game:
    g = taverngym.Game(seed)
    for _ in range(5000):
        v = json.loads(g.view(0))
        if g.turn >= 1 and v["phase"] == "recruit":
            return g
        for p in range(g.num_players):
            if g.needs_action(p):
                g.step(p, g.bot_action(p))
    return g


def snapshot_to_game(snapshot: dict[str, Any]) -> taverngym.Game:
    """Reconstruct a playable TavernGym Game from a Power.log TurnSnapshot dict."""
    cat = _catalog_by_id()
    g = _base_recruit_game(seed=42)
    _dbg(g, cmd="set_turn", turn=max(1, int(snapshot.get("turn", 1))))

    # Configure local player (seat 0)
    my_hero = snapshot.get("hero_card_id") or "TB_BaconShop_HERO_34"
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
    )
    for z in ("board", "hand", "shop"):
        _dbg(g, cmd="clear_zone", p=0, zone=z)

    def add_zone_items(seat: int, zone: str, items: list[dict]) -> None:
        for it in items:
            cid = it.get("card_id", "")
            if cid not in cat:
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
            elif kind in ("tavern_spell", "spell") and zone in ("hand", "shop"):
                _dbg(g, cmd="add_spell", p=seat, zone=zone, card=cid)

    add_zone_items(0, "board", snapshot.get("board") or [])
    add_zone_items(0, "hand", snapshot.get("hand") or [])
    add_zone_items(0, "shop", snapshot.get("shop") or [])

    # Configure opponents (seats 1..7)
    opps = snapshot.get("opponents") or []
    next_pid = int(snapshot.get("next_opponent_id", 0))
    next_seat = 1
    for idx, opp in enumerate(opps[:7], start=1):
        hero = opp.get("hero_card_id") or "TB_BaconShop_HERO_34"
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
    st["players"][0]["next_opponent"] = next_seat
    sc = [{"board": [], "turn": 0} for _ in st["players"]]
    for idx in range(1, min(8, len(opps) + 1)):
        if st["players"][idx]["board"]:
            sc[idx] = {"board": st["players"][idx]["board"], "turn": max(1, st["turn"] - 1)}
    st["players"][0]["scouted"] = sc
    return taverngym.Game.from_json(json.dumps(st))


class CoachAdvisor:
    """Real-time and post-game Battlegrounds coach combining TavernGym search and optional RL policy."""

    def __init__(self, checkpoint_path: str | Path | None = None, device: str = "cpu"):
        self.device = torch.device(device)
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
            self.onnx_session = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            self.model = None
            self.checkpoint_meta = {
                "path": str(p),
                "backend": "onnx_cpu",
                "iteration": meta_payload.get("iteration", 0),
                "contract": meta_payload.get("contract", {}),
                "params": meta_payload.get("params", 0),
            }
            return self.checkpoint_meta

        self.model, payload = load_checkpoint(p, device=self.device, strict_contract=strict_contract)
        self.model.eval()
        self.onnx_session = None
        self.checkpoint_meta = {
            "path": str(p),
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

    @torch.no_grad()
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
            f_t = torch.from_numpy(features.copy()).unsqueeze(0).to(self.device)
            c_t = torch.from_numpy(cards.copy()).unsqueeze(0).to(self.device)
            m_t = torch.from_numpy(mask.copy()).unsqueeze(0).to(self.device)
            logits, val, pl_logits = self.model(f_t, c_t, m_t)
            return logits[0].cpu().numpy(), float(val[0].item()), pl_logits[0].cpu().numpy()
        raise RuntimeError("No RL model loaded in CoachAdvisor")

    def combat_odds(self, g: taverngym.Game, seat: int = 0, opp_seat: int | None = None, sims: int = 512) -> dict[str, Any]:
        v = json.loads(g.view(seat))
        if opp_seat is None:
            opp_seat = v["me"].get("next_opponent")
            if opp_seat is None or opp_seat == seat:
                opp_seat = 1 if seat == 0 else 0
        r = _dbg(g, cmd="combat_preview", a=seat, b=int(opp_seat), n=max(32, min(5000, sims)))
        win = float(r.get("win_a", 0.0))
        loss = float(r.get("win_b", 0.0))
        tie = float(r.get("tie", 0.0))
        avg_dmg_dealt = float(r.get("avg_damage_by_a", 0.0)) * win
        avg_dmg_taken = float(r.get("avg_damage_by_b", 0.0)) * loss
        my_ehp = int(v["me"].get("health", 30)) + int(v["me"].get("armor", 0))
        lethal_risk = loss if float(r.get("avg_damage_by_b", 0.0)) >= my_ehp else 0.0
        return {
            "seat": seat,
            "opp_seat": int(opp_seat),
            "sims": sims,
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
                    {"index": i, "eid": m["eid"], "card_id": m["id"], "name_zh": m.get("name_zh", m["name"])}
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
        if len(eids) <= 4:
            candidates = [list(p) for p in itertools.permutations(eids) if list(p) != eids]
        else:
            candidates = []
            # Reverse order + all pairwise swaps + bring-each-to-front/back
            candidates.append(list(reversed(eids)))
            for i in range(len(eids)):
                for j in range(i + 1, len(eids)):
                    cand = list(eids)
                    cand[i], cand[j] = cand[j], cand[i]
                    candidates.append(cand)
            candidates = candidates[:max_candidates]

        for cand in candidates[:max_candidates]:
            gc = self._apply_order(g, seat, cand)
            odds = self.combat_odds(gc, seat, opp_seat, sims=sims_per_eval)
            evaluated += 1
            score = odds["win"] + 0.5 * odds["tie"] - 0.01 * odds["avg_dmg_taken"]
            if score > best_score + 0.005:
                best_score = score
                best_odds = odds
                best_order = cand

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
                    "name_zh": meta_by_eid[eid].get("name_zh", meta_by_eid[eid]["name"]),
                    "atk": meta_by_eid[eid]["atk"],
                    "hp": meta_by_eid[eid]["hp"],
                }
                for idx, eid in enumerate(best_order)
            ],
            "evaluated": evaluated,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _describe_action_zh(self, action_idx: int, view: dict[str, Any]) -> str:
        raw = taverngym.action_name(action_idx)
        me = view["me"]
        layout = dict(taverngym.layout())
        if action_idx == layout["A_END"]:
            return "结束本回合"
        if action_idx == layout["A_REFRESH"]:
            return "刷新酒馆"
        if action_idx == layout["A_FREEZE"]:
            return "冻结/解冻酒馆"
        if action_idx == layout["A_UPGRADE"]:
            return f"升级酒馆 (至 {me['tier'] + 1} 本)"
        if layout["A_HERO_POWER"] <= action_idx < layout["A_DARK_GIFT"]:
            slot = action_idx - layout["A_HERO_POWER"]
            return f"使用英雄技能 #{slot + 1}"
        if action_idx == layout["A_DARK_GIFT"]:
            return "使用黑暗赠礼"
        if action_idx == layout["A_CANCEL"]:
            return "取消当前目标选择"
        if layout["A_BUY"] <= action_idx < layout["A_SELL"]:
            i = action_idx - layout["A_BUY"]
            if i < len(me["shop"]):
                c = me["shop"][i]
                return f"购买酒馆 [{i}] {c.get('name_zh') or c.get('name')}"
        if layout["A_SELL"] <= action_idx < layout["A_ACTIVATE"]:
            i = action_idx - layout["A_SELL"]
            if i < len(me["board"]):
                c = me["board"][i]
                return f"出售场面 [{i}] {c.get('name_zh') or c.get('name')}"
        if layout["A_CHOOSE"] <= action_idx < layout["A_PLAY"]:
            i = action_idx - layout["A_CHOOSE"]
            return f"选择待选选项 [{i}]"
        if layout["A_PLAY"] <= action_idx < layout["A_MAGNETIZE"]:
            k = action_idx - layout["A_PLAY"]
            h, pos = divmod(k, layout["N_POS"])
            if h < len(me["hand"]):
                c = me["hand"][h]
                return f"打出手中 [{h}] {c.get('name_zh') or c.get('name')} 到位置 {pos}"
        if layout["A_MAGNETIZE"] <= action_idx < layout["A_MOVE"]:
            k = action_idx - layout["A_MAGNETIZE"]
            h, b = divmod(k, layout["N_BOARD"])
            if h < len(me["hand"]) and b < len(me["board"]):
                hc, bc = me["hand"][h], me["board"][b]
                return f"将 {hc.get('name_zh') or hc.get('name')} 磁力吸附到 {bc.get('name_zh') or bc.get('name')}"
        if layout["A_MOVE"] <= action_idx < layout["N_ACTIONS"]:
            k = action_idx - layout["A_MOVE"]
            src, dst = divmod(k, layout["N_BOARD"])
            if src < len(me["board"]):
                c = me["board"][src]
                return f"移动 [{src}] {c.get('name_zh') or c.get('name')} 至位置 {dst}"
        return raw

    @torch.no_grad()
    def recommend(
        self,
        g: taverngym.Game,
        seat: int = 0,
        top_k: int = 5,
        combat_sims: int = 256,
    ) -> dict[str, Any]:
        """Return Top-K coaching recommendations, expected placement, and combat odds."""
        t0 = time.perf_counter()
        v = json.loads(g.view(seat))
        mask_bytes = g.legal_mask(seat)
        mask = np.frombuffer(mask_bytes, dtype=np.uint8).astype(bool)
        legal_indices = np.flatnonzero(mask)
        odds = self.combat_odds(g, seat=seat, sims=combat_sims)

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
                recs.append(
                    {
                        "action": a_int,
                        "action_name": taverngym.action_name(a_int),
                        "label_zh": self._describe_action_zh(a_int, v),
                        "prob": round(float(probs[a_int]), 4),
                        "source": backend_src,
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
            candidates.append(
                {
                    "action": a_int,
                    "action_name": taverngym.action_name(a_int),
                    "label_zh": self._describe_action_zh(a_int, v),
                    "win_after": c_odds["win"],
                    "delta_win": round(c_odds["win"] - odds["win"], 4),
                    "score": round(delta + bonus, 4),
                    "source": "engine_lookahead",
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
