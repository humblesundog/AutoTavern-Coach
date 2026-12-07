"""Batch-extract Patch 37.2 high-MMR Battlegrounds curve & key-screen data via DeepSeek Vision.

Pipeline:
1. Reads a discovered candidate video JSON list (sorted newest-first; excludes holdout BVIDs).
2. Downloads a lightweight <=720p stream via `uvx yt-dlp` (or `yt-dlp` on PATH), extracts sparse
   frames via `imageio_ffmpeg`, builds a HUD-zoomed composite image, and immediately deletes the
   temporary video file to keep disk usage minimal.
3. Calls DeepSeek Vision (`deepseek-flash` from `.env`) concurrently with retry/backoff and
   incremental `--resume` checkpointing to extract:
   - `is_bg_match`, `phase` (`hero_select`/`timewarp`/`discover`/`recruit`/`combat`/`other`),
   - `turn`, `tier` (1-6), `gold_current`, `gold_max`, `health`, `armor`, `board_total_stats`.
4. Applies per-video monotonic turn/tier sanity filtering and writes a clean `split="train"` JSONL
   preserving `pubdate` for recency-weighted `calibrate_opponents.py` calibration, plus an index
   of key text-visible decision frames (`hero_select`/`timewarp`/`discover`) for downstream 37.2
   benchmark/demonstration curation.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from scripts.deepseek_t04_review import _read_setting, read_key
from training.scripts.video_decisions import _ffmpeg


HOLDOUT_BVIDS = frozenset({"BV1kZCczeEjG", "BV1BekYz7EXC"})

_SYSTEM_PROMPT = (
    "你是《炉石传说：酒馆战棋》37.2 补丁的高分段对局画面数据提取器。"
    "你会收到一张拼接图：上半部分是完整游戏画面，下半部分是放大后的关键HUD区域（左：酒馆等级星数/升本区；中：英雄血量护甲区；右：右下角铸币区）。"
    "请严格按要求只返回单个合法 JSON 对象，不要输出 Markdown 代码块或多余文字；看不清或不确定必须填 null，严禁猜测。"
)

_USER_PROMPT = """请提取当前画面的以下字段并输出 JSON：
{
  "is_bg_match": true/false,
  "phase": "hero_select"|"timewarp"|"discover"|"recruit"|"combat"|"other",
  "turn": 整数1-25或null,
  "tier": 整数1-6或null,
  "gold_current": 整数0-30或null,
  "gold_max": 整数3-30或null,
  "health": 整数0-60或null,
  "armor": 整数0-40或null,
  "board_minion_count": 整数0-7或null,
  "board_total_stats": 己方场上所有随从的攻击力+生命值总和整数(或null)
}
说明：
- 若画面是选英雄4选1界面，phase填"hero_select"；若是37.2时空酒馆界面（出现紫色时空币/时空扭曲牌），phase填"timewarp"；若是三连/发现3选1弹窗，phase填"discover"。
- tier看鲍勃上方或酒馆等级星数（1到6颗星）。
- gold_current/gold_max看右下角铸币显示（例如"7/7"则current=7, max=7）。
- 如果画面上有记牌器显示"回合 X"或"Turn X"，优先读出准确 turn；否则如不确定填 null。
"""


def _extract_json(raw_text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", raw_text.strip(), re.S)
    if not m:
        raise ValueError(f"No JSON object in response: {raw_text[:120]}")
    return json.loads(m.group(0))


def _build_composite_bytes(frame_path: Path) -> bytes:
    """Build a 960px-wide JPEG combining the full frame + 2x magnified HUD strips."""
    with Image.open(frame_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        top_w = 960
        top_h = max(1, int(round(h * (top_w / w))))
        top = im.resize((top_w, top_h), Image.Resampling.BILINEAR)

        # HUD crops: (a) top-center tavern tier, (b) bottom-center hero hp/armor, (c) bottom-right gold
        c_tier = im.crop((int(w * 0.28), int(h * 0.00), int(w * 0.62), int(h * 0.24)))
        c_hero = im.crop((int(w * 0.38), int(h * 0.68), int(w * 0.62), int(h * 0.96)))
        c_gold = im.crop((int(w * 0.68), int(h * 0.72), int(w * 0.96), int(h * 0.98)))

        strip_h = 180
        each_w = top_w // 3
        canvas = Image.new("RGB", (top_w, top_h + strip_h), (18, 18, 22))
        canvas.paste(top, (0, 0))
        for idx, crop in enumerate((c_tier, c_hero, c_gold)):
            resized = crop.resize((each_w, strip_h), Image.Resampling.BILINEAR)
            canvas.paste(resized, (idx * each_w, top_h))

        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=82)
        return buf.getvalue()


def _call_deepseek_curve(
    frame_path: Path,
    meta: dict[str, Any],
    *,
    key: str,
    timeout: int = 60,
    max_retries: int = 3,
) -> dict[str, Any]:
    model = _read_setting("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _read_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    jpg_bytes = _build_composite_bytes(frame_path)
    b64 = base64.b64encode(jpg_bytes).decode("ascii")
    payload = {
        "model": model,
        "max_tokens": 320,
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
                        "text": f"视频：{meta.get('bvid')} 时间点：{meta.get('t_sec')}s / 总时长{meta.get('dur_sec')}s\n{_USER_PROMPT}",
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
            parsed = _extract_json(raw)
            return {"vision": parsed, "usage": res.get("usage") or {}}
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
    raise last_err or RuntimeError("DeepSeek Vision failed")


def _yt_dlp_cmd() -> list[str]:
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    if shutil.which("uvx"):
        return ["uvx", "yt-dlp"]
    raise RuntimeError("Neither yt-dlp nor uvx is available on PATH")


def _download_and_extract(
    video: dict[str, Any],
    frames_root: Path,
    tmp_video_dir: Path,
    frames_per_video: int,
) -> list[tuple[int, Path]]:
    """Download video (<=720p), extract evenly spaced JPG frames, and delete temp video."""
    bvid = video["bvid"]
    dur_sec = max(120, int(video.get("dur_sec") or 900))
    start_s = max(25, int(dur_sec * 0.05))
    end_s = max(start_s + 60, int(dur_sec * 0.92))
    if frames_per_video <= 1:
        times = [start_s]
    else:
        step = (end_s - start_s) / (frames_per_video - 1)
        times = [int(round(start_s + i * step)) for i in range(frames_per_video)]

    v_dir = frames_root / bvid
    v_dir.mkdir(parents=True, exist_ok=True)
    needed = [(t, v_dir / f"frame_{t:04d}s.jpg") for t in times]
    if all(p.is_file() for _, p in needed):
        return needed

    tmp_video_dir.mkdir(parents=True, exist_ok=True)
    out_tpl = str(tmp_video_dir / f"{bvid}.%(ext)s")
    cmd = [
        *_yt_dlp_cmd(),
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-f",
        "bv[height<=720][ext=mp4]/b[height<=720][ext=mp4]/best[height<=720]/best",
        "-o",
        out_tpl,
        video["url"],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    matches = sorted(tmp_video_dir.glob(f"{bvid}.*"))
    vid_file = next((m for m in matches if m.suffix.lower() in (".mp4", ".mkv", ".flv", ".webm")), None)
    if proc.returncode != 0 or vid_file is None:
        raise RuntimeError(f"yt-dlp failed for {bvid}: {(proc.stderr or proc.stdout).strip()[:160]}")

    ffmpeg_exe = _ffmpeg()
    try:
        for t, dst in needed:
            if dst.is_file():
                continue
            subprocess.run(
                [ffmpeg_exe, "-y", "-ss", str(t), "-i", str(vid_file), "-frames:v", "1", "-q:v", "3", str(dst)],
                capture_output=True,
                check=False,
            )
    finally:
        try:
            vid_file.unlink(missing_ok=True)
        except OSError:
            pass
    return [(t, p) for t, p in needed if p.is_file()]


def build_clean_train_rows(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert raw Vision rows into monotonic-validated train curve rows + key-screen index."""
    by_bvid: dict[str, list[dict[str, Any]]] = {}
    for line in raw_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        bvid = r.get("bvid")
        if not bvid or bvid in HOLDOUT_BVIDS:
            continue
        by_bvid.setdefault(bvid, []).append(r)

    clean_rows: list[dict[str, Any]] = []
    key_screens: list[dict[str, Any]] = []

    for bvid, items in sorted(by_bvid.items()):
        items.sort(key=lambda x: int(x.get("t_sec", 0)))
        max_turn = 0
        max_tier = 1
        for r in items:
            v = r.get("vision") or {}
            if not v.get("is_bg_match"):
                continue
            phase = v.get("phase") or "other"
            if phase in ("hero_select", "timewarp", "discover"):
                key_screens.append({
                    "bvid": bvid,
                    "pubdate": r.get("pubdate_str"),
                    "author": r.get("author"),
                    "title": r.get("title"),
                    "url": r.get("url"),
                    "t_sec": r.get("t_sec"),
                    "frame_path": r.get("frame_path"),
                    "phase": phase,
                    "turn": v.get("turn"),
                    "tier": v.get("tier"),
                })

            turn = v.get("turn")
            tier = v.get("tier")
            gold_max = v.get("gold_max")
            # Infer early turn from gold_max (3..9 -> turns 1..7) when turn HUD isn't visible
            if not isinstance(turn, int) and isinstance(gold_max, int) and 3 <= gold_max <= 9:
                turn = gold_max - 2
            if not (isinstance(turn, int) and 1 <= turn <= 25):
                continue
            if not (isinstance(tier, int) and 1 <= tier <= 6):
                continue
            # Monotonic sanity filter within a single match
            if turn < max_turn or tier < max_tier:
                continue
            # Reject physically impossible jumps (e.g. tier 6 on turn 2)
            if tier >= 4 and turn < tier:
                continue
            max_turn = turn
            max_tier = tier

            row: dict[str, Any] = {
                "split": "train",
                "recording_id": bvid,
                "source": r.get("url"),
                "player": r.get("author"),
                "pubdate": r.get("pubdate_str"),
                "t_sec": int(r.get("t_sec", 0)),
                "frame_path": r.get("frame_path"),
                "phase": phase,
                "turn": turn,
                "tier_before": tier,
                "before": {
                    "phase": "timewarp" if phase == "timewarp" else "recruit",
                    "turn": turn,
                    "tier": tier,
                    "gold": v.get("gold_current"),
                    "health": v.get("health"),
                    "armor": v.get("armor"),
                },
            }
            stats = v.get("board_total_stats")
            if isinstance(stats, (int, float)) and 0 < stats <= 5_000_000:
                row["board_total_stats"] = int(stats)
            clean_rows.append(row)
    return clean_rows, key_screens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, required=True, help="JSON list of discovered Bilibili videos")
    ap.add_argument("--frames-root", type=Path, default=Path("runs/video/cal_frames_expanded"))
    ap.add_argument("--tmp-video-dir", type=Path, default=Path("runs/video/train_raw_tmp"))
    ap.add_argument("--raw-out", type=Path, default=Path("runs/video/train_annotations/batch_37_2_expanded_raw.jsonl"))
    ap.add_argument("--train-out", type=Path, default=Path("runs/video/train_annotations/batch_37_2_expanded_train.jsonl"))
    ap.add_argument("--key-screens-out", type=Path, default=Path("runs/video/train_annotations/batch_37_2_key_screens.jsonl"))
    ap.add_argument("--frames-per-video", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Max videos to process (0 = all)")
    ap.add_argument("--min-date", default="2026-12-03", help="Minimum YYYY-MM-DD pubdate filter")
    args = ap.parse_args()

    key = read_key()
    if not key:
        sys.exit("DEEPSEEK_API_KEY not found in .env or environment")

    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    candidates = [
        v for v in candidates
        if v.get("bvid") not in HOLDOUT_BVIDS and str(v.get("pubdate_str", "")) >= args.min_date
    ]
    candidates.sort(key=lambda x: (-int(x.get("pubdate", 0)), -int(x.get("play", 0))))
    if args.limit > 0:
        candidates = candidates[: args.limit]

    done_keys: set[tuple[str, int]] = set()
    if args.raw_out.is_file():
        for line in args.raw_out.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((str(r.get("bvid")), int(r.get("t_sec", -1))))

    args.raw_out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = {"videos_ok": 0, "videos_failed": 0, "frames_new": 0, "frames_skipped": 0, "api_errors": 0,
             "prompt_tokens": 0, "completion_tokens": 0}

    with args.raw_out.open("a", encoding="utf-8") as raw_f:
        for idx, video in enumerate(candidates, start=1):
            bvid = video["bvid"]
            try:
                extracted = _download_and_extract(video, args.frames_root, args.tmp_video_dir, args.frames_per_video)
            except Exception as exc:
                stats["videos_failed"] += 1
                print(f"[{idx}/{len(candidates)}] SKIP {bvid} ({video.get('pubdate_str')}): {exc}", flush=True)
                continue

            todo = [(t, p) for t, p in extracted if (bvid, t) not in done_keys]
            stats["frames_skipped"] += len(extracted) - len(todo)
            if not todo:
                stats["videos_ok"] += 1
                continue

            def _job(t_sec: int, f_path: Path) -> tuple[int, Path, dict[str, Any]]:
                res = _call_deepseek_curve(f_path, {**video, "t_sec": t_sec}, key=key)
                return t_sec, f_path, res

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = [pool.submit(_job, t, p) for t, p in todo]
                for fut in as_completed(futs):
                    try:
                        t_sec, f_path, res = fut.result()
                    except Exception:
                        stats["api_errors"] += 1
                        continue
                    record = {
                        "bvid": bvid,
                        "t_sec": t_sec,
                        "frame_path": str(f_path),
                        "author": video.get("author"),
                        "title": video.get("title"),
                        "url": video.get("url"),
                        "pubdate": video.get("pubdate"),
                        "pubdate_str": video.get("pubdate_str"),
                        "vision": res["vision"],
                    }
                    u = res.get("usage") or {}
                    with lock:
                        raw_f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                        raw_f.flush()
                        done_keys.add((bvid, t_sec))
                        stats["frames_new"] += 1
                        stats["prompt_tokens"] += int(u.get("prompt_tokens", 0))
                        stats["completion_tokens"] += int(u.get("completion_tokens", 0))
            stats["videos_ok"] += 1
            if idx % 5 == 0 or idx == len(candidates):
                print(
                    f"[{idx}/{len(candidates)}] {bvid} ({video.get('pubdate_str')}) | "
                    f"ok={stats['videos_ok']} fail={stats['videos_failed']} new_frames={stats['frames_new']} "
                    f"api_err={stats['api_errors']}",
                    flush=True,
                )

    clean_rows, key_screens = build_clean_train_rows(args.raw_out)
    args.train_out.parent.mkdir(parents=True, exist_ok=True)
    with args.train_out.open("w", encoding="utf-8") as f:
        for r in clean_rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    with args.key_screens_out.open("w", encoding="utf-8") as f:
        for r in key_screens:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    unique_clean_vids = len({r["recording_id"] for r in clean_rows})
    print(json.dumps({
        "stats": stats,
        "clean_train_rows": len(clean_rows),
        "clean_unique_videos": unique_clean_vids,
        "key_screens_indexed": len(key_screens),
        "train_out": str(args.train_out),
        "key_screens_out": str(args.key_screens_out),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
