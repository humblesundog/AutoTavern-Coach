"""Use DeepSeek Vision (deepseek-flash / V4.1-Flash) to draft & verify Battlegrounds video annotations.

Pipeline:
1. Takes either a timeline/selected JSONL + local video (auto-extracts frames via video_decisions)
   OR a pre-extracted frames directory paired with window specs.
2. Sends before/after frames to DeepSeek-V4.1-Flash-1017 with strict JSON instructions (never guess
   unreadable fields; put uncertain fields in `missing`).
3. Maps Chinese card names back to exact Patch 37.2 `card_id` values via `taverngym.catalog_json()`
   (exact match or high-confidence unique SequenceMatcher match within expected kind; rejects
   ambiguous/unmatched names into `missing`).
4. Optionally runs `video_decisions.compile_video` immediately so only simulator-legal, unique-action,
   exact-`source_hash` records become `status="verified"` for `search_warmstart.py --demonstrations`
   and `calibrate_opponents.py --video`.
"""

from __future__ import annotations

import argparse
import base64
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import taverngym

from scripts.deepseek_t04_review import _read_setting, read_key
from training.scripts.video_decisions import compile_video, extract_frames, read_rows, review_annotations


_SYSTEM_PROMPT = (
    "你是《炉石传说：酒馆战棋》37.2 补丁的高分段对局画面标注器。"
    "你会收到同一决策窗口的行动前截图（before）和行动后截图（after）。"
    "严格规则：\n"
    "1. 只返回单个合法 JSON 对象，不要输出 Markdown 代码块或多余解释。\n"
    "2. 看不清或未出现在画面中的字段必须设为 null，并在 missing 数组中写明原因，严禁猜测。\n"
    "3. 卡牌名称尽量填写标准简体中文官方名（注意 37.2 时空酒馆牌名通常以“时空扭曲”开头）。\n"
    "4. 仅在两张图之间确认只发生了一个动作时设置 adjacent_action=true。\n"
)

_USER_SCHEMA_HINT = """请输出如下 JSON 结构：
{
  "turn": 整数或null,
  "phase": "hero_select"|"timewarp"|"recruit"|"combat"|null,
  "before": {
    "tier": 整数1-6或null,
    "gold": 整数或null,
    "chronum": 整数或null,
    "health": 整数或null,
    "armor": 整数或null,
    "hero_name_zh": 字符串或null,
    "lobby_races": ["BEAST","DEMON","DRAGON","ELEMENTAL","MECH","MURLOC","NAGA","PIRATE","QUILBOAR","UNDEAD"]子集或[],
    "board": [{"name_zh": "...", "atk": 整数或null, "hp": 整数或null, "golden": true/false}],
    "shop": [{"name_zh": "...", "atk": 整数或null, "hp": 整数或null}],
    "hand": [{"name_zh": "..."}],
    "pending_options": [{"name_zh": "..."}]
  },
  "after": {
    "tier": 整数1-6或null,
    "gold": 整数或null,
    "chronum": 整数或null
  },
  "decision": {
    "kind": "hero_select"|"upgrade"|"buy"|"sell"|"refresh"|"freeze"|"play"|"hero_power"|"choose"|"end_turn"|null,
    "slot": 从0开始的整数或null,
    "card_name_zh": 字符串或null,
    "notes": 简短中文说明
  },
  "adjacent_action": true/false,
  "missing": ["未看清的字段列表"]
}
"""


class CatalogMatcher:
    """Resolve Chinese card names from Vision output to exact Patch 37.2 card_ids."""

    def __init__(self) -> None:
        self.catalog: list[dict[str, Any]] = json.loads(taverngym.catalog_json())
        self.by_exact_zh: dict[str, list[dict[str, Any]]] = {}
        self.by_kind: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for c in self.catalog:
            if not c.get("implemented"):
                continue
            zh = self._norm(c.get("name_zh") or "")
            if not zh:
                continue
            self.by_exact_zh.setdefault(zh, []).append(c)
            self.by_kind.setdefault(c.get("kind", ""), []).append((zh, c))

    @staticmethod
    def _norm(text: str) -> str:
        s = re.sub(r"[\s·•・\-\'\"“”‘’！!，,。.\(\)（）\[\]【】]", "", text or "")
        # Common small-font Vision confusion in Patch 37.2 ("覆水难收" -> "时空扭曲")
        s = s.replace("覆水难收的", "时空扭曲").replace("覆水难收", "时空扭曲")
        return s.strip()

    def resolve(
        self,
        raw_name: str | None,
        allowed_kinds: tuple[str, ...],
        *,
        min_ratio: float = 0.78,
    ) -> str | None:
        if not raw_name or not isinstance(raw_name, str):
            return None
        key = self._norm(raw_name)
        if not key:
            return None
        exact = [c for c in self.by_exact_zh.get(key, []) if c.get("kind") in allowed_kinds]
        if len(exact) == 1:
            return exact[0]["id"]
        if len(exact) > 1:
            in_pool = [c for c in exact if c.get("in_pool")]
            if len(in_pool) == 1:
                return in_pool[0]["id"]

        scored: list[tuple[float, dict[str, Any]]] = []
        for kind in allowed_kinds:
            for zh, c in self.by_kind.get(kind, []):
                ratio = SequenceMatcher(None, key, zh).ratio()
                if ratio >= min_ratio:
                    scored.append((ratio + (0.03 if c.get("in_pool") else 0.0), c))
        if not scored:
            return None
        scored.sort(key=lambda x: -x[0])
        if len(scored) >= 2 and scored[0][0] - scored[1][0] < 0.05 and scored[0][1]["id"] != scored[1][1]["id"]:
            return None  # Ambiguous match -> reject to missing rather than guessing
        return scored[0][1]["id"]


def _encode_image(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    ext = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    return f"data:image/{mime};base64,{b64}"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"Model response did not contain a JSON object: {text[:160]}")
    return json.loads(m.group(0))


def call_deepseek_vision(
    before_img: Path,
    after_img: Path | None,
    window_meta: dict[str, Any],
    *,
    key: str,
    timeout: int = 90,
) -> dict[str, Any]:
    model = _read_setting("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _read_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    hint = (
        f"窗口元信息：match_id={window_meta.get('match_id')} turn_hint={window_meta.get('turn')} "
        f"kind_hint={window_meta.get('kind')} before_ms={window_meta.get('before_ms')} "
        f"after_ms={window_meta.get('after_ms')}\n{_USER_SCHEMA_HINT}"
    )
    content: list[dict[str, Any]] = [
        {"type": "text", "text": hint},
        {"type": "text", "text": "【行动前画面 before】"},
        {"type": "image_url", "image_url": {"url": _encode_image(before_img)}},
    ]
    if after_img is not None and after_img.is_file():
        content.append({"type": "text", "text": "【行动后画面 after】"})
        content.append({"type": "image_url", "image_url": {"url": _encode_image(after_img)}})

    payload = {
        "model": model,
        "max_tokens": 1800,
        "temperature": 0.0,
        "stream": False,
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }
    req = Request(
        f"{base_url}/chat/completions",
        json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            res = json.load(resp)
    except HTTPError as exc:
        raise RuntimeError(f"DeepSeek Vision HTTP {exc.code}") from None
    except (URLError, TimeoutError):
        raise RuntimeError("DeepSeek Vision connection failed or timed out") from None
    raw = res["choices"][0]["message"].get("content") or ""
    parsed = _extract_json_object(raw)
    return {"parsed": parsed, "usage": res.get("usage"), "model": res.get("model")}


def vision_to_annotation_row(
    window: dict[str, Any],
    vision: dict[str, Any],
    matcher: CatalogMatcher,
    *,
    source: str,
    recording_id: str,
    patch: str,
    split: str,
) -> dict[str, Any]:
    """Convert raw DeepSeek Vision JSON into a strict video_decisions.py annotation row."""
    missing: list[str] = list(vision.get("missing") or [])
    vb = vision.get("before") or {}
    va = vision.get("after") or {}
    vd = vision.get("decision") or {}
    phase = vision.get("phase") or ("hero_select" if window.get("kind") == "hero_select" else "recruit")

    def map_zone(items: list[dict] | None, kinds: tuple[str, ...], label: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, it in enumerate(items or []):
            cid = matcher.resolve(it.get("name_zh"), kinds)
            if not cid:
                missing.append(f"{label}[{idx}]:unmatched({it.get('name_zh')})")
                continue
            entry: dict[str, Any] = {"card_id": cid}
            if isinstance(it.get("atk"), int):
                entry["atk"] = it["atk"]
            if isinstance(it.get("hp"), int):
                entry["hp"] = it["hp"]
            if it.get("golden"):
                entry["golden"] = True
            out.append(entry)
        return out

    before: dict[str, Any] = {"phase": phase}
    for num_key in ("turn", "tier", "gold", "chronum", "health", "armor"):
        val = vision.get(num_key) if num_key == "turn" else vb.get(num_key)
        if isinstance(val, int) and val >= 0:
            before[num_key] = val
    if "turn" not in before and isinstance(window.get("turn"), int):
        before["turn"] = window["turn"]

    hero_cid = matcher.resolve(vb.get("hero_name_zh"), ("hero",))
    if hero_cid:
        before["hero_card_id"] = hero_cid
    elif vb.get("hero_name_zh"):
        missing.append(f"hero:unmatched({vb.get('hero_name_zh')})")

    if vb.get("lobby_races"):
        before["lobby_races"] = list(vb["lobby_races"])
    before["board"] = map_zone(vb.get("board"), ("minion",), "board")
    before["shop"] = map_zone(vb.get("shop"), ("minion", "tavern_spell", "spell"), "shop")
    before["hand"] = map_zone(vb.get("hand"), ("minion", "tavern_spell", "spell"), "hand")

    pending_opts = vb.get("pending_options") or []
    if pending_opts:
        p_kinds = ("hero",) if phase == "hero_select" else ("minion", "tavern_spell", "spell", "trinket", "trinket_greater", "hero_power")
        mapped_opts = map_zone(pending_opts, p_kinds, "pending")
        if mapped_opts:
            before["pending_choice"] = {
                "type": "MULLIGAN" if phase == "hero_select" else "GENERAL",
                "complete": True,
                "count_min": 1,
                "count_max": 1,
                "options": mapped_opts,
            }

    after: dict[str, Any] = {}
    for k in ("tier", "gold", "chronum"):
        if isinstance(va.get(k), int):
            after[k] = va[k]

    decision: dict[str, Any] | None = None
    if vd.get("kind"):
        decision = {"kind": vd["kind"]}
        if isinstance(vd.get("slot"), int):
            decision["slot"] = vd["slot"]
        if vd.get("card_name_zh"):
            d_cid = matcher.resolve(vd["card_name_zh"], ("hero", "minion", "tavern_spell", "spell", "hero_power"))
            if d_cid:
                decision["card_id"] = d_cid
            else:
                missing.append(f"decision:unmatched({vd.get('card_name_zh')})")

    row: dict[str, Any] = {
        "source": source,
        "recording_id": recording_id,
        "match_id": window["match_id"],
        "patch": patch,
        "split": split,
        "turn": before.get("turn", window.get("turn")),
        "kind": window.get("kind", "buy"),
        "before_ms": int(window["before_ms"]),
        "after_ms": int(window["after_ms"]),
        "before": before,
        "after": after,
        "adjacent_action": bool(vision.get("adjacent_action", False)),
        "missing": sorted(set(missing)),
        "annotator": "deepseek-flash-vision",
    }
    if decision is not None:
        row["decision"] = decision
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("selected_jsonl", type=Path, help="Selected windows JSONL (from video_decisions.py sample)")
    ap.add_argument("--video", type=Path, help="Local video file to extract frames from (optional if --frames-dir has PNGs)")
    ap.add_argument("--frames-dir", type=Path, required=True, help="Directory holding extracted frames (ms-named PNGs)")
    ap.add_argument("--output", type=Path, required=True, help="Output draft annotations JSONL")
    ap.add_argument("--compile-out", type=Path, help="Optional compiled JSONL output validated against TavernGym")
    ap.add_argument("--source", required=True, help="Video source identifier / URL")
    ap.add_argument("--recording-id", required=True)
    ap.add_argument("--patch", default="37.2")
    ap.add_argument("--split", choices=("train", "validation", "holdout"), default="train")
    ap.add_argument("--limit", type=int, default=0, help="Max windows to annotate (0 = all)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    windows = [row for _, row in read_rows(args.selected_jsonl)]
    if args.limit > 0:
        windows = windows[: args.limit]
    if not windows:
        sys.exit("No windows found in selected_jsonl")

    if args.dry_run:
        print(json.dumps({
            "windows": len(windows),
            "frames_dir": str(args.frames_dir),
            "key_available": bool(read_key()),
            "model": _read_setting("DEEPSEEK_MODEL", "deepseek-flash"),
        }, indent=2, ensure_ascii=False))
        return

    key = read_key()
    if not key:
        sys.exit("Set DEEPSEEK_API_KEY in .env or environment before running vision annotation")

    if args.video is not None:
        ts = []
        for w in windows:
            ts.extend([int(w["before_ms"]), int(w["after_ms"])])
        extract_frames(args.video, args.frames_dir, ts)

    matcher = CatalogMatcher()
    drafts: list[dict[str, Any]] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    for w in windows:
        b_ms, a_ms = int(w["before_ms"]), int(w["after_ms"])
        b_img = args.frames_dir / f"frame_{b_ms:09d}ms.png"
        a_img = args.frames_dir / f"frame_{a_ms:09d}ms.png"
        if not b_img.is_file():
            # Fallback to any matching timestamp png naming
            cands = sorted(args.frames_dir.glob(f"*{b_ms}*.png"))
            if not cands:
                raise FileNotFoundError(f"Missing before frame for {b_ms}ms in {args.frames_dir}")
            b_img = cands[0]
        if not a_img.is_file():
            cands = sorted(args.frames_dir.glob(f"*{a_ms}*.png"))
            a_img = cands[0] if cands else None
        res = call_deepseek_vision(b_img, a_img, w, key=key)
        u = res.get("usage") or {}
        usage_total["prompt_tokens"] += int(u.get("prompt_tokens", 0))
        usage_total["completion_tokens"] += int(u.get("completion_tokens", 0))
        drafts.append(
            vision_to_annotation_row(
                w, res["parsed"], matcher,
                source=args.source, recording_id=args.recording_id,
                patch=args.patch, split=args.split,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in drafts:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary: dict[str, Any] = {
        "annotated": len(drafts),
        "output": str(args.output),
        "usage": usage_total,
        "review": review_annotations(args.output),
    }
    if args.compile_out is not None:
        if args.compile_out.exists():
            args.compile_out.unlink()
        summary["compiled"] = compile_video(args.output, args.compile_out, args.patch)
        summary["compile_out"] = str(args.compile_out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
