"""Extract high-precision Patch 37.2 modal choices (hero_select / timewarp / discover) from video frames.

Solves the key bottleneck where full-board recruit schemas fail on unhovered video frames:
1. Applies a strict visual modal gatekeeper (`is_true_modal`) to reject opponent-hover popups,
   combat frames, and purple Timewarp board skins.
2. Builds a high-resolution composite pairing the zoomed center modal card region (where Chinese
   card titles are large and legible) with the full before/after frames so DeepSeek Vision reads
   exact offered options and the player's chosen card.
3. Resolves all offered and chosen card names strictly against the active Patch 37.2 TavernGym
   catalog (`CatalogMatcher`), assigns deterministic leakage-free `train`/`holdout` splits via
   `assign_deterministic_split(bvid)`, and builds a 37.2 pick-rate & coach-agreement atlas.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.deepseek_t04_review import _read_setting, read_key
from scripts.deepseek_video_annotate import CatalogMatcher
from training.rl.pressure import assign_deterministic_split


_SYSTEM_PROMPT = (
    "你是《炉石传说：酒馆战棋》37.2 补丁的关键弹窗决策提取器。\n"
    "你会收到一张三联图：\n"
    "  - 顶部大图：当前决策帧（Before）中央卡牌弹窗区域的高清放大图；\n"
    "  - 左下小图：Before 完整画面（用于判断是否真的是弹窗、以及查看血量/回合/时空币/种族）；\n"
    "  - 右下小图：紧随其后的 After 完整画面（用于判断玩家最终选择了哪张牌或英雄）。\n"
    "严格规则：\n"
    "1. 只有真正处于【开局2-4选1选英雄界面】、【时空酒馆紫色多选购买界面】或【发现/三连2-4选1弹窗】时，"
    "is_true_modal 才填 true！如果是鼠标悬停查看对手英雄、战斗画面、或只是背景用了紫色时空棋盘皮肤，必须填 false！\n"
    "2. 严格逐字抄录顶部放大图中清晰可见的选项中文卡名，严禁凭空猜测；看不清就省略或填 null。\n"
    "3. 只输出单个合法 JSON 对象，不要 Markdown 代码块。"
)

_USER_PROMPT = """请严格按以下 JSON 格式输出提取结果：
{
  "is_true_modal": true或false,
  "modal_kind": "hero_select"|"timewarp"|"discover"|"none",
  "turn": 整数或null,
  "tier": 整数1-6或null,
  "chronum": 整数0-10或null,
  "options_zh": ["从左到右清晰可读的弹窗选项中文卡名"],
  "chosen_zh": "从After画面或选中高亮确认的玩家所选中文卡名(不确定填null)",
  "chosen_slot": 0开始的整数索引(不确定填null),
  "reject_reason": "若is_true_modal为false，简述原因如 opponent_hover/combat/purple_board_skin/not_modal，否则填null"
}
"""


def _extract_json(raw_text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", raw_text.strip(), re.S)
    if not m:
        raise ValueError(f"No JSON object in response: {raw_text[:120]}")
    return json.loads(m.group(0))


def build_modal_zoom_composite(before_path: Path, after_path: Path | None = None) -> bytes:
    """Build a 1120px-wide JPEG: zoomed center modal band on top + full before/after thumbnails below."""
    with Image.open(before_path) as im_b:
        im_b = im_b.convert("RGB")
        w, h = im_b.size
        # Center modal card band where hero_select / timewarp / discover card titles live
        modal_crop = im_b.crop((int(w * 0.14), int(h * 0.14), int(w * 0.88), int(h * 0.78)))
        top_w = 1120
        top_h = max(1, int(round(modal_crop.height * (top_w / max(1, modal_crop.width)))))
        top_img = modal_crop.resize((top_w, top_h), Image.Resampling.LANCZOS)

        half_w = top_w // 2
        bot_h = max(1, int(round(h * (half_w / max(1, w)))))
        left_img = im_b.resize((half_w, bot_h), Image.Resampling.BILINEAR)

        if after_path is not None and after_path.is_file():
            with Image.open(after_path) as im_a:
                right_img = im_a.convert("RGB").resize((half_w, bot_h), Image.Resampling.BILINEAR)
        else:
            right_img = Image.new("RGB", (half_w, bot_h), (20, 20, 24))

        canvas = Image.new("RGB", (top_w, top_h + bot_h), (16, 16, 20))
        canvas.paste(top_img, (0, 0))
        canvas.paste(left_img, (0, top_h))
        canvas.paste(right_img, (half_w, top_h))

        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=86)
        return buf.getvalue()


def _call_deepseek_modal(
    before_path: Path,
    after_path: Path | None,
    meta: dict[str, Any],
    *,
    key: str,
    timeout: int = 60,
    max_retries: int = 3,
) -> dict[str, Any]:
    model = _read_setting("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _read_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    b64 = base64.b64encode(build_modal_zoom_composite(before_path, after_path)).decode("ascii")
    payload = {
        "model": model,
        "max_tokens": 420,
        "temperature": 0.0,
        "stream": False,
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"视频：{meta.get('bvid')} 预筛类别：{meta.get('kind')} "
                            f"Before={meta.get('before_ms')}ms After={meta.get('after_ms')}ms\n{_USER_PROMPT}"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(max(1, max_retries)):
        req = Request(
            f"{base_url}/chat/completions",
            body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=timeout) as resp:
                res = json.load(resp)
            raw = res["choices"][0]["message"].get("content") or ""
            return {"vision": _extract_json(raw), "usage": res.get("usage") or {}}
        except HTTPError as exc:
            last_err = RuntimeError(f"HTTP {exc.code}")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err from None
        except (URLError, TimeoutError, ValueError, KeyError) as exc:
            last_err = RuntimeError(str(exc))
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise last_err from None
    raise last_err or RuntimeError("DeepSeek modal call failed")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def normalize_modal_record(
    meta: dict[str, Any],
    vision: dict[str, Any],
    matcher: CatalogMatcher,
    *,
    holdout_mod: int = 10,
) -> dict[str, Any]:
    """Resolve DeepSeek modal extraction against Patch 37.2 catalog and assign deterministic split."""
    bvid = str(meta.get("bvid") or meta.get("recording_id") or "")
    split = assign_deterministic_split(bvid, holdout_mod=holdout_mod)
    is_modal = bool(vision.get("is_true_modal"))
    modal_kind = str(vision.get("modal_kind") or "none").strip().lower()
    if modal_kind not in ("hero_select", "timewarp", "discover"):
        is_modal = False
        modal_kind = "none"

    kinds = ("hero",) if modal_kind == "hero_select" else ("minion", "tavern_spell", "spell", "hero_power")
    raw_opts = [str(x).strip() for x in (vision.get("options_zh") or []) if str(x).strip()]

    def _resolve_list(opt_names: list[str], k_tuple: tuple[str, ...]) -> tuple[list[dict[str, str]], list[str]]:
        res_o: list[dict[str, str]] = []
        unm_o: list[str] = []
        seen: set[str] = set()
        for name in opt_names:
            cid = matcher.resolve(name, k_tuple)
            if cid and cid not in seen:
                seen.add(cid)
                res_o.append({"card_id": cid, "name_zh": name})
            elif not cid:
                unm_o.append(name)
        return res_o, unm_o

    resolved_opts, unmatched_opts = _resolve_list(raw_opts, kinds)
    # Auto-recover minion/spell discover popups that Vision occasionally tags as hero_select
    if is_modal and modal_kind == "hero_select" and len(resolved_opts) < 2 and len(raw_opts) >= 2:
        disc_kinds = ("minion", "tavern_spell", "spell", "hero_power")
        d_res, d_unm = _resolve_list(raw_opts, disc_kinds)
        if len(d_res) >= 2 and len(d_unm) <= len(unmatched_opts):
            modal_kind = "discover"
            kinds = disc_kinds
            resolved_opts, unmatched_opts = d_res, d_unm

    chosen_zh_raw = vision.get("chosen_zh")
    chosen_zh_clean = chosen_zh_raw.strip() if isinstance(chosen_zh_raw, str) and chosen_zh_raw.strip() else None
    chosen_cid: str | None = None
    if chosen_zh_clean:
        chosen_cid = matcher.resolve(chosen_zh_clean, kinds)
    chosen_slot = vision.get("chosen_slot")
    if chosen_cid is None and _is_strict_int(chosen_slot) and 0 <= chosen_slot < len(raw_opts):
        # Index into raw_opts (Vision's original slot order) before resolving to card_id
        chosen_cid = matcher.resolve(raw_opts[chosen_slot], kinds)
    if chosen_cid is not None:
        matched_opt = next((o for o in resolved_opts if o["card_id"] == chosen_cid), None)
        if matched_opt is None:
            chosen_cid = None
        elif not chosen_zh_clean:
            chosen_zh_clean = matched_opt["name_zh"]

    valid_options = is_modal and len(resolved_opts) >= 2 and not unmatched_opts
    has_choice = valid_options and chosen_cid is not None
    status = "verified_choice" if has_choice else ("verified_options_only" if valid_options else "rejected")

    return {
        "bvid": bvid,
        "recording_id": bvid,
        "source": meta.get("source"),
        "player": meta.get("player"),
        "pubdate": meta.get("pubdate"),
        "roster_tier": meta.get("roster_tier", "high_mmr"),
        "split": split,
        "before_ms": meta.get("before_ms"),
        "after_ms": meta.get("after_ms"),
        "before_frame": meta.get("before_frame"),
        "after_frame": meta.get("after_frame"),
        "is_true_modal": is_modal,
        "modal_kind": modal_kind,
        "turn": vision.get("turn") if _is_strict_int(vision.get("turn")) else (meta.get("turn") if _is_strict_int(meta.get("turn")) else None),
        "tier": vision.get("tier") if _is_strict_int(vision.get("tier")) else None,
        "chronum": vision.get("chronum") if _is_strict_int(vision.get("chronum")) else None,
        "options": resolved_opts,
        "unmatched_options": unmatched_opts,
        "chosen_card_id": chosen_cid,
        "chosen_zh": chosen_zh_clean,
        "reject_reason": vision.get("reject_reason"),
        "status": status,
    }


def build_modal_atlas(
    records: list[dict[str, Any]],
    *,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Summarize verified 37.2 modal choices, pick rates, and optional CoachAdvisor hero agreement."""
    status_counts = Counter(r["status"] for r in records)
    kind_status = Counter(f"{r['modal_kind']}:{r['status']}" for r in records)
    split_counts = Counter(f"{r['split']}:{r['status']}" for r in records)

    offered_total: dict[str, Counter[str]] = {"hero_select": Counter(), "timewarp": Counter(), "discover": Counter()}
    offered_with_choice: dict[str, Counter[str]] = {"hero_select": Counter(), "timewarp": Counter(), "discover": Counter()}
    picked: dict[str, Counter[str]] = {"hero_select": Counter(), "timewarp": Counter(), "discover": Counter()}
    names: dict[str, str] = {}

    for r in records:
        k = r["modal_kind"]
        if k not in offered_total or r["status"] not in ("verified_choice", "verified_options_only"):
            continue
        has_choice = r["status"] == "verified_choice" and bool(r.get("chosen_card_id"))
        for opt in r["options"]:
            cid = opt["card_id"]
            offered_total[k][cid] += 1
            if has_choice:
                offered_with_choice[k][cid] += 1
            names.setdefault(cid, opt["name_zh"])
        if has_choice:
            picked[k][r["chosen_card_id"]] += 1

    pick_rates: dict[str, list[dict[str, Any]]] = {}
    for k in ("hero_select", "timewarp", "discover"):
        rows_k = []
        for cid, n_off_total in offered_total[k].most_common(30):
            n_off_choice = offered_with_choice[k].get(cid, 0)
            n_pick = picked[k].get(cid, 0)
            rows_k.append({
                "card_id": cid,
                "name_zh": names.get(cid, cid),
                "offered_total": n_off_total,
                "offered_with_choice": n_off_choice,
                "picked": n_pick,
                "pick_rate": round(n_pick / n_off_choice, 3) if n_off_choice > 0 else None,
            })
        pick_rates[k] = rows_k

    hero_agreement: dict[str, Any] | None = None
    if model_path is not None and model_path.is_file():
        from training.coach.advisor import CoachAdvisor, analyze_snapshot_state
        from training.data.obs_parser import ObsLayout

        advisor = CoachAdvisor(model_path, device="cpu")
        layout = ObsLayout.from_engine()
        if advisor.has_model:
            hero_cases = [
                r for r in records
                if r["modal_kind"] == "hero_select" and r["status"] == "verified_choice"
            ]
            n_eval = 0
            top1_hits = 0
            top2_hits = 0
            mismatches: list[dict[str, Any]] = []
            for r in hero_cases:
                snap = {
                    "turn": 1,
                    "phase": "hero_select",
                    "pending_choice": {
                        "type": "MULLIGAN",
                        "complete": True,
                        "count_min": 1,
                        "count_max": 1,
                        "options": [{"card_id": o["card_id"]} for o in r["options"]],
                    },
                }
                res = analyze_snapshot_state(advisor, snap, positioning_sink=lambda _: None, search_budget_ms=0)
                recs = (res.get("advice") or {}).get("recommendations") or []
                if not recs:
                    continue
                n_eval += 1
                chosen_idx = next(i for i, o in enumerate(r["options"]) if o["card_id"] == r["chosen_card_id"])
                target_act = layout.a_choose + chosen_idx
                if recs[0]["action"] == target_act:
                    top1_hits += 1
                if any(rec["action"] == target_act for rec in recs[:2]):
                    top2_hits += 1
                else:
                    mismatches.append({
                        "bvid": r["bvid"],
                        "split": r["split"],
                        "roster_tier": r["roster_tier"],
                        "options": [o["name_zh"] for o in r["options"]],
                        "human_pick": r["chosen_zh"],
                        "coach_top1": recs[0].get("label_zh") or recs[0].get("action_name"),
                        "coach_top1_prob": recs[0].get("prob"),
                    })
            hero_agreement = {
                "model": str(model_path),
                "evaluated": n_eval,
                "top1_agreement": round(top1_hits / max(1, n_eval), 4) if n_eval else None,
                "top2_agreement": round(top2_hits / max(1, n_eval), 4) if n_eval else None,
                "notable_mismatches": mismatches[:15],
            }

    return {
        "total_candidates": len(records),
        "status_counts": dict(status_counts),
        "kind_status_counts": dict(kind_status),
        "split_status_counts": dict(split_counts),
        "pick_rates": pick_rates,
        "coach_hero_agreement": hero_agreement,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--index",
        type=Path,
        default=Path("runs/dataset_37_2/decisions_verified/modal_pairs_index.jsonl"),
        help="Input modal_pairs_index.jsonl generated by deepseek_full_match_ingest.py",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("runs/dataset_37_2/decisions_verified/modal_choices_37_2.jsonl"),
        help="Output verified/rejected modal choices JSONL (supports incremental --resume)",
    )
    ap.add_argument(
        "--atlas-out",
        type=Path,
        default=Path("runs/dataset_37_2/decisions_verified/modal_atlas_37_2.json"),
        help="Output pick-rate & coach-agreement summary JSON",
    )
    ap.add_argument("--model", type=Path, default=Path("runs/s15_37_2_18m/coach_18m.onnx"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on new items to process (0 = all)")
    ap.add_argument("--resume", action="store_true", help="Skip already-processed (bvid, before_ms) entries in --out")
    args = ap.parse_args()

    key = read_key()
    matcher = CatalogMatcher()
    raw_items = [
        json.loads(line)
        for line in args.index.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    existing: dict[tuple[str, int], dict[str, Any]] = {}
    if args.resume and args.out.is_file():
        for line in args.out.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            existing[(str(r.get("bvid", "")), int(r.get("before_ms") or 0))] = r

    seen_todo: set[tuple[str, int]] = set(existing)
    todo: list[dict[str, Any]] = []
    for it in raw_items:
        k_item = (str(it.get("bvid", "")), int(it.get("before_ms") or 0))
        if k_item not in seen_todo:
            seen_todo.add(k_item)
            todo.append(it)
    if args.limit > 0:
        todo = todo[: args.limit]
    if todo and not key:
        raise SystemExit("DEEPSEEK_API_KEY not found in .env or environment")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done_records = list(existing.values())
    errors = 0
    t0 = time.perf_counter()

    def _work(item: dict[str, Any]) -> dict[str, Any] | None:
        bf = Path(item["before_frame"])
        af = Path(item["after_frame"]) if item.get("after_frame") else None
        if not bf.is_file():
            return None
        res = _call_deepseek_modal(bf, af, item, key=key)
        return normalize_modal_record(item, res["vision"], matcher)

    if todo:
        mode = "a" if (args.resume and args.out.is_file()) else "w"
        with args.out.open(mode, encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_work, it): it for it in todo}
            for i, fut in enumerate(as_completed(futs), start=1):
                try:
                    rec = fut.result()
                except Exception as exc:
                    errors += 1
                    print(f"[warn] failed {futs[fut].get('bvid')}@{futs[fut].get('before_ms')}: {exc}", flush=True)
                    continue
                if rec is None:
                    continue
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done_records.append(rec)
                if i % 25 == 0 or i == len(todo):
                    vc = sum(1 for r in done_records if r["status"] == "verified_choice")
                    vo = sum(1 for r in done_records if r["status"] == "verified_options_only")
                    print(
                        f"[{i}/{len(todo)}] elapsed={time.perf_counter() - t0:.1f}s "
                        f"verified_choice={vc} verified_options={vo} errors={errors}",
                        flush=True,
                    )

    atlas = build_modal_atlas(done_records, model_path=args.model if args.model.is_file() else None)
    args.atlas_out.parent.mkdir(parents=True, exist_ok=True)
    args.atlas_out.write_text(json.dumps(atlas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(atlas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
