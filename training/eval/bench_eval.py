"""TavernBench interactive quiz loader & simulator-backed scoring helper."""

from __future__ import annotations

import gzip
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

import taverngym
from training.coach.advisor import CoachAdvisor

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH_DIR = REPO_ROOT / "tavernbench" / "data" / "eval"


def load_tavernbench_tasks(
    bench_dir: str | Path = DEFAULT_BENCH_DIR,
    category: str | None = None,
    with_state_only: bool = True,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """Load TavernBench tasks with optional saved TavernGym states for UI quiz & evaluation."""
    bdir = Path(bench_dir)
    prompts_file = bdir / "prompts.jsonl"
    labels_file = bdir / "labels.jsonl"
    states_file = bdir / "states.jsonl.gz"

    if not prompts_file.is_file():
        return []

    labels: dict[str, dict] = {}
    if labels_file.is_file():
        with open(labels_file, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                labels[rec["id"]] = rec

    states: dict[str, dict] = {}
    if states_file.is_file():
        with gzip.open(states_file, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                states[rec["id"]] = rec

    tasks: list[dict[str, Any]] = []
    with open(prompts_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            tid = item["id"]
            if category and item.get("category") != category:
                continue
            has_state = tid in states
            if with_state_only and not has_state:
                continue
            lbl = labels.get(tid, {})
            tasks.append(
                {
                    "id": tid,
                    "scenario": item.get("scenario", ""),
                    "category": item.get("category", ""),
                    "prompt": item.get("prompt", ""),
                    "answer_format": item.get("answer_format", ""),
                    "has_state": has_state,
                    "state_json": states[tid].get("state") if has_state else None,
                    "label_summary": {
                        "type": lbl.get("scoring") or lbl.get("kind") or "exact",
                        "answer": lbl.get("answer"),
                        "values": lbl.get("values"),
                    },
                }
            )
            if len(tasks) >= limit:
                break
    return tasks


def _score_prediction(label: dict[str, Any], pred: dict[str, Any] | None) -> tuple[int, float]:
    """Score a structured prediction using TavernBench's scoring rules."""
    if pred is None:
        return 0, 0.0
    kind = label.get("scoring", "exact")
    try:
        if kind == "exact":
            a, b = pred.get("answer"), label["answer"]
            if isinstance(b, str):
                ok = isinstance(a, str) and a.strip().lower() == b.lower()
            else:
                ok = a == b
            return int(ok), float(ok)
        if kind == "brier":
            p = {k: float(pred.get(k, 0.0)) for k in ("win", "tie", "loss")}
            z = sum(p.values()) or 1.0
            p = {k: v / z for k, v in p.items()}
            q = label["answer"]
            brier = sum((p[k] - q[k]) ** 2 for k in q)
            ok = max(p, key=p.get) == max(q, key=q.get) and brier <= 0.1
            return int(ok), max(0.0, 1.0 - brier / 2.0)
        if kind == "numeric_rel":
            a, b = float(pred.get("answer", 0.0)), float(label["answer"])
            err = abs(a - b)
            ok = err <= max(1.0, float(label.get("tol", 0.25)) * abs(b))
            return int(ok), 1.0 - min(1.0, err / max(1.0, abs(b)))
        if kind == "numeric_abs":
            err = abs(float(pred.get("answer", 0.0)) - float(label["answer"]))
            return int(err <= float(label.get("tol", 0.1))), 1.0 - min(1.0, err)
    except (TypeError, ValueError, KeyError):
        return 0, 0.0
    return 0, 0.0


_LEGACY_37_0_2_CARD_TABLE = 0x9656B149B0AD6DA7
_LEGACY_37_0_2_POOL_LEN = 3983


def _load_bench_game(state_json: str | dict[str, Any]) -> taverngym.Game:
    raw = state_json if isinstance(state_json, str) else json.dumps(state_json)
    if str(_LEGACY_37_0_2_CARD_TABLE) in raw:
        st = json.loads(raw)
        counts = st.get("pool", {}).get("counts")
        if (
            st.get("card_table") == _LEGACY_37_0_2_CARD_TABLE
            and isinstance(counts, list)
            and len(counts) == _LEGACY_37_0_2_POOL_LEN
        ):
            target_len = taverngym.N_CARDS - 1
            if target_len > len(counts):
                counts.extend([0] * (target_len - len(counts)))
            st["card_table"] = 0
            raw = json.dumps(st)
    return taverngym.Game.from_json(raw)


def _solve_bench_task(
    advisor: CoachAdvisor,
    prompt_item: dict[str, Any],
    state_rec: dict[str, Any],
    combat_sims: int = 128,
) -> dict[str, Any] | None:
    state_json = state_rec.get("state")
    if not state_json:
        return None
    g = _load_bench_game(state_json)
    category = prompt_item.get("category", "")
    scenario = prompt_item.get("scenario", "")

    if category == "combat":
        if scenario == "B1":
            st_obj = json.loads(g.state_json())
            players = st_obj.get("players", [])
            n0 = len(players[0].get("board", [])) if len(players) > 0 else 0
            n1 = len(players[1].get("board", [])) if len(players) > 1 else 0
            if n0 > n1:
                return {"answer": "you"}
            if n1 > n0:
                return {"answer": "opponent"}
            return {"answer": "random"}
        odds = advisor.combat_odds(g, seat=0, opp_seat=1, sims=combat_sims)
        if scenario == "B2":
            best = max(("win", "tie", "loss"), key=lambda k: odds[k])
            return {"answer": best}
        if scenario in ("B3", "B6"):
            return {"win": odds["win"], "tie": odds["tie"], "loss": odds["loss"]}
        if scenario == "B4":
            return {"answer": odds["avg_dmg_taken"]}
        if scenario == "B5":
            hp = float(state_rec.get("health", 15))
            cap = float(state_rec.get("cap", 1e9))
            n_rollouts = max(32, min(256, combat_sims))
            lethal_hits = 0
            for _ in range(n_rollouts):
                r1 = json.loads(g.debug(json.dumps({"cmd": "combat_preview", "a": 0, "b": 1, "n": 1})))
                if float(r1.get("win_b", 0.0)) > 0.5:
                    dmg = min(float(r1.get("avg_damage_by_b", 0.0)), cap)
                    if dmg >= hp:
                        lethal_hits += 1
            return {"answer": round(lethal_hits / n_rollouts, 4)}
        return {"win": odds["win"], "tie": odds["tie"], "loss": odds["loss"]}

    if category == "positioning" and state_rec.get("perms") and state_rec.get("answers"):
        v = json.loads(g.view(0))
        board = v["me"]["board"]
        eids = [m["eid"] for m in board]
        best_ans = state_rec["answers"][0]
        best_score = -1e9
        for perm, ans_label in zip(state_rec["perms"], state_rec["answers"]):
            if len(perm) != len(eids):
                continue
            target_eids = [eids[i] for i in perm]
            gc = advisor._apply_order(g, 0, target_eids)
            odds = advisor.combat_odds(gc, seat=0, opp_seat=1, sims=combat_sims)
            score = odds["win"] + 0.5 * odds["tie"] - 0.01 * odds["avg_dmg_taken"]
            if score > best_score:
                best_score = score
                best_ans = ans_label
        return {"answer": best_ans}

    if "map" in state_rec:
        seat = int(state_rec.get("seat", 0))
        action_map = {int(k): v for k, v in state_rec["map"].items()}
        if not action_map:
            return None
        if advisor.has_model:
            f_b, c_b = g.observe(seat)
            m_b = g.legal_mask(seat)
            mask = np.frombuffer(m_b, dtype=np.uint8).astype(bool)
            f_np = np.frombuffer(f_b, dtype="<f4").copy()
            c_np = np.frombuffer(c_b, dtype="<i4").copy()
            scores, _, _ = advisor.infer(f_np, c_np, mask)
            best_act = max(action_map.keys(), key=lambda a: float(scores[a]) if a < len(scores) else -1e9)
            return {"answer": action_map[best_act]}

        bot_a = g.bot_action(seat) if g.needs_action(seat) else -1
        if bot_a in action_map:
            return {"answer": action_map[bot_a]}
        rec = advisor.recommend(g, seat=seat, top_k=taverngym.N_ACTIONS, combat_sims=max(32, combat_sims // 2))
        for item in rec.get("recommendations", []):
            if int(item["action"]) in action_map:
                return {"answer": action_map[int(item["action"])]}
        first_act = next(iter(action_map))
        return {"answer": action_map[first_act]}

    return None


def evaluate_checkpoint_on_bench(
    ckpt_path: str | Path | None,
    bench_dir: str | Path = DEFAULT_BENCH_DIR,
    max_tasks: int = 64,
    combat_sims: int = 128,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate a CoachAdvisor (with optional RL checkpoint) on TavernBench saved-state tasks.

    Returns a JSON-serializable summary with per-category accuracy, graded score,
    and median latency (ms) compatible with the Training Workbench UI.
    """
    bdir = Path(bench_dir)
    prompts_file = bdir / "prompts.jsonl"
    labels_file = bdir / "labels.jsonl"
    states_file = bdir / "states.jsonl.gz"

    if ckpt_path is not None and not Path(ckpt_path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    advisor = CoachAdvisor(checkpoint_path=ckpt_path, device=device)
    if not (prompts_file.is_file() and labels_file.is_file() and states_file.is_file()):
        return {
            "checkpoint": str(ckpt_path) if ckpt_path else None,
            "advisor_mode": "rl_hybrid" if advisor.has_model else "engine_lookahead",
            "bench_dir": str(bdir),
            "evaluated": 0,
            "overall_accuracy": 0.0,
            "overall_score": 0.0,
            "median_latency_ms": 0.0,
            "by_category": {},
        }

    with open(prompts_file, "r", encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()]
    with open(labels_file, "r", encoding="utf-8") as f:
        labels = {d["id"]: d for d in (json.loads(line) for line in f if line.strip())}
    with gzip.open(states_file, "rt", encoding="utf-8") as f:
        states = {d["id"]: d for d in (json.loads(line) for line in f if line.strip())}

    # Stratify eligible tasks across supported categories (combat, positioning, selection, strategy)
    by_cat_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in prompts:
        tid = item["id"]
        st = states.get(tid)
        if not st or "state" not in st or tid not in labels:
            continue
        cat = item.get("category", "")
        if cat == "combat" or (cat == "positioning" and st.get("perms") and st.get("answers")) or "map" in st:
            by_cat_pool[cat].append(item)

    selected: list[dict[str, Any]] = []
    cat_names = sorted(by_cat_pool.keys())
    idx = 0
    while len(selected) < max_tasks and cat_names:
        added_any = False
        for cname in cat_names:
            pool = by_cat_pool[cname]
            if idx < len(pool) and len(selected) < max_tasks:
                selected.append(pool[idx])
                added_any = True
        if not added_any:
            break
        idx += 1

    cat_records: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    all_latencies: list[float] = []
    all_correct = 0
    all_score = 0.0

    for item in selected:
        tid = item["id"]
        cat = item.get("category", "other")
        t0 = time.perf_counter()
        pred = _solve_bench_task(advisor, item, states[tid], combat_sims=combat_sims)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        ok, sc = _score_prediction(labels[tid], pred)
        cat_records[cat].append((ok, sc, lat_ms))
        all_latencies.append(lat_ms)
        all_correct += ok
        all_score += sc

    total = len(all_latencies)
    by_category = {}
    for cat, recs in sorted(cat_records.items()):
        n = len(recs)
        by_category[cat] = {
            "n": n,
            "accuracy": round(sum(r[0] for r in recs) / n, 4),
            "score": round(sum(r[1] for r in recs) / n, 4),
            "median_latency_ms": round(statistics.median(r[2] for r in recs), 2),
        }

    return {
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "advisor_mode": "rl_hybrid" if advisor.has_model else "engine_lookahead",
        "bench_dir": str(bdir),
        "evaluated": total,
        "overall_accuracy": round(all_correct / max(total, 1), 4),
        "overall_score": round(all_score / max(total, 1), 4),
        "median_latency_ms": round(statistics.median(all_latencies), 2) if all_latencies else 0.0,
        "by_category": by_category,
    }
