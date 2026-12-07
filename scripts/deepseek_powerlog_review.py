"""Offline post-game divergence attribution on a local Hearthstone Battlegrounds Power.log via DeepSeek.

Strictly read-only & privacy-preserving:
- Replays a local Power.log against the production ONNX model (comparing 0ms policy vs 450ms search
  against the player's confirmed submitted actions).
- Strips local file paths, usernames, and raw log lines; sends only structured sanitized decision
  summaries (turn, phase, gold, tier, HP, Chinese card names, Top-3 advice, actual action) to DeepSeek.
- DeepSeek produces structured root-cause attribution and falsifiable hypotheses for human review;
  it never acts as an online actor, ground-truth oracle, or promotion gate.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.deepseek_t04_review import _read_setting, read_key
from training.coach.advisor import (
    CoachAdvisor,
    analyze_snapshot_state,
    snapshot_to_game_with_slot_map,
)
from training.data.obs_parser import ObsLayout
from training.data.powerlog_parser import PowerLogParser
from training.scripts.audit_replay import (
    _CHOICE_SUBMISSION,
    _CHOSEN_ENTITY,
    _SUBMITTED,
    _TARGETED_SUBMISSIONS,
    _confirmed_live_actions,
    _matches_submission,
    _submitted_action,
)


_SYSTEM_PROMPT = (
    "你是《炉石传说：酒馆战棋》37.2 补丁的高分段复盘与 AI 教练归因分析师。\n"
    "你会收到一份完全脱敏的对局分歧摘要（包含每个关键回合的可见局面、纯策略建议、450ms 搜索重排建议、以及玩家实际操作）。\n"
    "严格规则：\n"
    "1. 只依据给出的可见字段分析；未提供的信息（例如隐藏手牌、未观测到的对手阵容、后续酒馆刷新）必须明确归类为“未知/无法判断”，严禁脑补。\n"
    "2. 区分三类分歧：① 教练策略明显更优；② 玩家实战操作更合理（教练存在盲区）；③ 信息不足或接近五五开。\n"
    "3. 你的产出仅供人工复核与假设生成，不得宣称自己替代了模拟器验证或可直接改写模型权重。"
)


def _brief_cards(advisor: CoachAdvisor, items: list[dict[str, Any]] | None, limit: int = 8) -> list[str]:
    out = []
    for it in (items or [])[:limit]:
        name = advisor.card_name_zh(it.get("card_id"), it.get("name_zh") or it.get("name"), default_label="随从")
        atk = it.get("atk")
        hp = it.get("hp")
        if isinstance(atk, int) and isinstance(hp, int) and (atk > 0 or hp > 0):
            out.append(f"{name}({atk}/{hp})")
        else:
            out.append(name)
    return out


def _brief_recs(recs: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    out = []
    for r in recs[:k]:
        item: dict[str, Any] = {
            "action": int(r["action"]),
            "label_zh": str(r.get("label_zh") or r.get("action_name") or r["action"]),
            "prob": r.get("prob"),
        }
        if "search_score" in r:
            item["search_score"] = r["search_score"]
            item["search_exp_place"] = r.get("search_expected_placement")
        out.append(item)
    return out


def extract_divergences(
    log_path: Path,
    model_path: Path,
    *,
    search_budget_ms: int = 450,
    max_requests: int | None = None,
) -> dict[str, Any]:
    parser = PowerLogParser()
    advisor = CoachAdvisor(model_path, device="cpu")
    if not advisor.has_model:
        raise ValueError(f"Failed to load model from {model_path}")
    layout = ObsLayout.from_engine()

    last_request = None
    action_ctx = None
    choice_ctx = None
    choice_sub = None
    windows_scanned = 0
    confirmed_windows = 0
    search_flips = 0
    divergences: list[dict[str, Any]] = []

    with log_path.open(encoding="utf-8-sig", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            c_start = _CHOICE_SUBMISSION.search(line)
            c_chosen = _CHOSEN_ENTITY.search(line)
            if c_start:
                choice_sub = choice_ctx if choice_ctx and choice_ctx["choice_id"] == int(c_start[1]) else None
                choice_ctx = None
            elif c_chosen and choice_sub is not None:
                eid = int(c_chosen[1])
                actual_action = choice_sub["entity_actions"].get(eid)
                if actual_action is not None and actual_action in choice_sub["allowed"]:
                    confirmed_windows += 1
                    recs0 = choice_sub["recs0"]
                    recs450 = choice_sub["recs450"]
                    top0 = recs0[0]["action"] if recs0 else None
                    top450 = recs450[0]["action"] if recs450 else None
                    if top0 != top450:
                        search_flips += 1
                    if top450 != actual_action or top0 != top450:
                        actual_label = choice_sub["option_labels"].get(actual_action, f"选择#{actual_action}")
                        divergences.append({
                            "window_idx": choice_sub["window_idx"],
                            "category": choice_sub["choice_kind"],
                            "turn": choice_sub["turn"],
                            "tier": choice_sub["tier"],
                            "gold": choice_sub["gold"],
                            "chronum": choice_sub["chronum"],
                            "health": choice_sub["health"],
                            "armor": choice_sub["armor"],
                            "hero_zh": choice_sub["hero_zh"],
                            "board": choice_sub["board"],
                            "hand": choice_sub["hand"],
                            "shop": choice_sub["shop"],
                            "policy_top3": _brief_recs(recs0),
                            "search_top3": _brief_recs(recs450),
                            "search_flipped": top0 != top450,
                            "player_action": actual_action,
                            "player_label_zh": actual_label,
                            "player_in_top3": any(r["action"] == actual_action for r in recs450[:3]),
                            "latency_450_ms": choice_sub["latency_450_ms"],
                        })
                choice_sub = None
            else:
                choice_sub = None

            actual = _SUBMITTED.search(line)
            if actual and action_ctx is not None:
                data = action_ctx["data"]
                slots = action_ctx["slots"]
                allowed = action_ctx["allowed"]
                kind, action = _submitted_action(actual, data, slots, layout)
                if action is not None and action in allowed and kind != "move":
                    confirmed_windows += 1
                    recs0 = action_ctx["recs0"]
                    recs450 = action_ctx["recs450"]
                    top0 = recs0[0]["action"] if recs0 else None
                    top450 = recs450[0]["action"] if recs450 else None
                    if top0 != top450:
                        search_flips += 1
                    target = int(actual[3]) if kind in (*_TARGETED_SUBMISSIONS, "compound_play") else 0
                    matched_top1 = bool(recs450) and _matches_submission(recs450[0], action, int(actual[2]), target)
                    matched_top3 = any(_matches_submission(r, action, int(actual[2]), target) for r in recs450[:3])
                    if (not matched_top1) or (top0 != top450):
                        actual_label, _ = advisor._describe_action(action, action_ctx["game_view"])
                        divergences.append({
                            "window_idx": action_ctx["window_idx"],
                            "category": f"recruit:{kind}",
                            "turn": data.get("turn"),
                            "tier": data.get("tier"),
                            "gold": data.get("gold"),
                            "chronum": data.get("chronum", 0),
                            "health": data.get("health"),
                            "armor": data.get("armor", 0),
                            "hero_zh": advisor.card_name_zh(data.get("hero_card_id"), data.get("hero_name_zh"), default_label="英雄"),
                            "board": _brief_cards(advisor, data.get("board")),
                            "hand": _brief_cards(advisor, data.get("hand"), limit=6),
                            "shop": _brief_cards(advisor, data.get("shop")),
                            "policy_top3": _brief_recs(recs0),
                            "search_top3": _brief_recs(recs450),
                            "search_flipped": top0 != top450,
                            "player_action": action,
                            "player_label_zh": actual_label,
                            "player_in_top3": matched_top3,
                            "latency_450_ms": action_ctx["latency_450_ms"],
                        })
                action_ctx = None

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
            windows_scanned += 1
            data = asdict(snap)
            try:
                game, slots = snapshot_to_game_with_slot_map(data)
                req_type = key[2]
                if req_type == "choice" and slots.get("choice_kind"):
                    choice = snap.pending_choice
                    if not (choice and choice.get("count_min") == 1 and choice.get("count_max") == 1):
                        continue
                    a0 = analyze_snapshot_state(advisor, data, positioning_sink=lambda _: None, search_budget_ms=0)
                    t0 = time.perf_counter()
                    a450 = analyze_snapshot_state(advisor, data, positioning_sink=lambda _: None, search_budget_ms=search_budget_ms)
                    lat450 = round((time.perf_counter() - t0) * 1000.0, 1)
                    mask = game.legal_mask(0)
                    entity_actions = {}
                    option_labels = {}
                    allowed = set()
                    for idx, opt in enumerate(choice["options"]):
                        act = layout.a_choose + idx
                        if mask[act]:
                            allowed.add(act)
                            if "entity_id" in opt:
                                entity_actions[int(opt["entity_id"])] = act
                            lbl, _ = advisor._describe_action(act, a450["game_view"])
                            option_labels[act] = lbl
                    choice_ctx = {
                        "window_idx": windows_scanned,
                        "choice_id": choice["id"],
                        "choice_kind": slots["choice_kind"],
                        "turn": data.get("turn"),
                        "tier": data.get("tier"),
                        "gold": data.get("gold"),
                        "chronum": data.get("chronum", 0),
                        "health": data.get("health"),
                        "armor": data.get("armor", 0),
                        "hero_zh": advisor.card_name_zh(data.get("hero_card_id"), data.get("hero_name_zh"), default_label="英雄"),
                        "board": _brief_cards(advisor, data.get("board")),
                        "hand": _brief_cards(advisor, data.get("hand"), limit=6),
                        "shop": _brief_cards(advisor, data.get("shop")),
                        "entity_actions": entity_actions,
                        "option_labels": option_labels,
                        "allowed": allowed,
                        "recs0": a0["advice"].get("recommendations") or [],
                        "recs450": a450["advice"].get("recommendations") or [],
                        "latency_450_ms": lat450,
                    }
                elif req_type == "actions":
                    a0 = analyze_snapshot_state(advisor, data, positioning_sink=lambda _: None, search_budget_ms=0)
                    t0 = time.perf_counter()
                    a450 = analyze_snapshot_state(advisor, data, positioning_sink=lambda _: None, search_budget_ms=search_budget_ms)
                    lat450 = round((time.perf_counter() - t0) * 1000.0, 1)
                    allowed = _confirmed_live_actions(advisor, game, data, a450["game_view"], slots)
                    action_ctx = {
                        "window_idx": windows_scanned,
                        "data": data,
                        "slots": slots,
                        "allowed": allowed,
                        "game_view": a450["game_view"],
                        "recs0": a0["advice"].get("recommendations") or [],
                        "recs450": a450["advice"].get("recommendations") or [],
                        "latency_450_ms": lat450,
                    }
            except Exception:
                continue
            if max_requests is not None and windows_scanned >= max_requests:
                break

    return {
        "session_tag": log_path.parent.name,
        "model_name": model_path.name,
        "search_budget_ms": search_budget_ms,
        "windows_scanned": windows_scanned,
        "confirmed_windows": confirmed_windows,
        "search_flips": search_flips,
        "total_divergences": len(divergences),
        "divergences": divergences,
    }


def select_top_divergences(divergences: list[dict[str, Any]], max_windows: int = 25) -> list[dict[str, Any]]:
    """Prioritize choice windows (hero_select/timewarp/discover), search flips, and out-of-top3 recruit forks."""
    def priority(d: dict[str, Any]) -> tuple[int, int, int]:
        cat = str(d.get("category") or "")
        is_choice = 0 if not cat.startswith("recruit:") else 1
        is_flip = 0 if d.get("search_flipped") else 1
        out_top3 = 0 if not d.get("player_in_top3") else 1
        turn = int(d.get("turn") or 0)
        return (is_choice, is_flip, out_top3, -turn)

    ordered = sorted(divergences, key=priority)
    return ordered[:max_windows]


def call_deepseek_review(summary: dict[str, Any], selected: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    key = read_key()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not configured")
    model = _read_setting("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _read_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    brief = {
        "session_tag": summary["session_tag"],
        "model_name": summary["model_name"],
        "windows_scanned": summary["windows_scanned"],
        "confirmed_windows": summary["confirmed_windows"],
        "search_flips": summary["search_flips"],
        "total_divergences": summary["total_divergences"],
        "sampled_divergences": selected,
    }
    user_prompt = (
        "请基于以下脱敏后的 37.2 实机对局分歧数据，输出一份精炼、可复核的中文赛后归因报告：\n"
        "1. **分歧总览与分类表**（按 hero_select / timewarp / discover / recruit 统计高频分歧模式，区分：教练更优 / 玩家更优 / 信息不足）；\n"
        "2. **重点回合逐窗复盘（挑最具价值的 6–8 个窗口）**：明确列出可见证据字段、缺失信息、以及教练与玩家的分歧原因；\n"
        "3. **可验证改进假设（1–3 条）**：针对反复出现的教练盲区，给出下一步本地模拟器或题库可验证的具体假设。\n\n"
        f"```json\n{json.dumps(brief, ensure_ascii=False, indent=2)}\n```"
    )
    payload = {
        "model": model,
        "max_tokens": 6000,
        "stream": False,
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = Request(
        f"{base_url}/chat/completions",
        json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=120) as resp:
        res = json.load(resp)
    return res["choices"][0]["message"]["content"], res.get("usage", {})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True, help="Path to local Hearthstone Power.log")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/s15_37_2_18m/coach_18m.onnx")
    ap.add_argument("--search-budget-ms", type=int, default=450)
    ap.add_argument("--max-windows", type=int, default=25, help="Max sanitized divergence windows sent to DeepSeek")
    ap.add_argument("--max-requests", type=int, default=None, help="Optional cap on parsed log windows")
    ap.add_argument("--no-llm", action="store_true", help="Only extract sanitized JSON without calling DeepSeek API")
    ap.add_argument("--out", type=Path, required=True, help="Output Markdown report path (also writes .json sibling)")
    args = ap.parse_args()

    summary = extract_divergences(
        args.log, args.model, search_budget_ms=args.search_budget_ms, max_requests=args.max_requests
    )
    selected = select_top_divergences(summary["divergences"], max_windows=args.max_windows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_out = args.out.with_suffix(".json")
    json_out.write_text(
        json.dumps({**summary, "sampled_divergences": selected}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.no_llm or not selected:
        print(json.dumps({k: v for k, v in summary.items() if k != "divergences"}, ensure_ascii=False, indent=2))
        return
    report, usage = call_deepseek_review(summary, selected)
    header = (
        f"# 实机 Power.log 赛后分歧复盘（{summary['session_tag']}）\n\n"
        f"- 模型：`{summary['model_name']}`（0ms vs {summary['search_budget_ms']}ms 对照）\n"
        f"- 扫描决策窗：`{summary['windows_scanned']}` · 玩家确认动作：`{summary['confirmed_windows']}` · "
        f"450ms 变招：`{summary['search_flips']}` · 分歧总数：`{summary['total_divergences']}`（送审前 `{len(selected)}` 窗）\n"
        f"- DeepSeek 用量：`{json.dumps(usage)}`\n\n---\n\n"
    )
    args.out.write_text(header + report + "\n", encoding="utf-8")
    print(f"Saved review -> {args.out} (json={json_out}, usage={usage})")


if __name__ == "__main__":
    main()
