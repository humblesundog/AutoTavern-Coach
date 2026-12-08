"""High-density, event-driven Patch 37.2 Battlegrounds video dataset builder (Layers 1 & 2).

Replaces sparse 10-frame uniform sampling with a two-stage pipeline aligned with TavernAgent /
T04_training_recovery.md:
1. Local zero-API-cost dense scan: extracts 1 frame every 4 seconds in a single fast ffmpeg pass,
   scores visual change, modal overlay darkness (hero_select / discover), and purple Timewarp hue,
   and selects 45-65 high-information event frames per match covering:
   - Opening hero_select (0:10-1:15)
   - Every pre-Tier-5 development turn (turns 1-8, dense ~12-16s cadence on change peaks)
   - Every post-Tier-5 development / pivot / endgame turn (~20-25s cadence on change/modal peaks)
   - All detected modal/timewarp peaks + adjacent after-frames
   Selected event frames are persisted permanently under `runs/dataset_37_2/frames/<bvid>/` while
   raw temporary `.mp4` files are deleted immediately after extraction.
2. Layer 1 (Full-Match Trajectories): concurrent DeepSeek Vision (`deepseek-flash`) extracts
   structured per-frame turn/tier/gold/hp/armor/chronum/board_stats/phase/action_summary, applies
   per-match monotonic turn/tier validation, and writes `trajectories_train.jsonl` (with `pubdate`
   and `roster_tier`) for recency-weighted opponent calibration.
3. Layer 2 (Verified Key Decisions): for every detected `hero_select`, `timewarp`, and `discover`
   frame paired with its next event frame, calls DeepSeek Vision with full card-name catalog
   mapping (`CatalogMatcher`) and runs `video_decisions.py compile` so only exact 37.2
   engine-verified records become `status="verified"` (strictly separated into `train` / `holdout`).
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

import numpy as np
from PIL import Image

from scripts.deepseek_batch_curves import HOLDOUT_BVIDS, _build_composite_bytes, _yt_dlp_cmd
from scripts.deepseek_t04_review import _read_setting, read_key
from scripts.deepseek_video_annotate import CatalogMatcher, call_deepseek_vision, vision_to_annotation_row
from training.rl.pressure import assign_deterministic_split
from training.scripts.video_decisions import _ffmpeg, compile_video


_LAYER1_SYSTEM = (
    "你是《炉石传说：酒馆战棋》37.2 补丁的高分段全对局状态记录器。"
    "你会收到一张拼接图：上半部分是完整游戏画面，下半部分是放大后的HUD（左：酒馆星数/升本区；中：英雄血量护甲区；右：右下角铸币区）。"
    "只返回单个合法 JSON 对象，严禁输出 Markdown 或猜测看不清的字段（不确定填 null）。"
)

_LAYER1_PROMPT = """请提取当前帧的精确状态并输出 JSON：
{
  "is_bg_match": true/false,
  "phase": "hero_select"|"timewarp"|"discover"|"recruit"|"combat"|"other",
  "turn": 整数1-25或null,
  "tier": 整数1-6或null,
  "gold_current": 整数0-30或null,
  "gold_max": 整数3-30或null,
  "chronum": 整数0-10或null,
  "health": 整数0-60或null,
  "armor": 整数0-40或null,
  "board_minion_count": 整数0-7或null,
  "board_total_stats": 己方场上所有随从攻血之和整数或null,
  "shop_minion_count": 整数0-7或null,
  "hand_count": 整数0-10或null,
  "stage_note": "简短中文标签如：升3本/买怪/发现三连/时空酒馆/转阵/决战站位"
}
"""


def _extract_json(raw_text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", raw_text.strip(), re.S)
    if not m:
        raise ValueError(f"No JSON in response: {raw_text[:120]}")
    return json.loads(m.group(0))


def _score_frame_features(img_path: Path) -> tuple[np.ndarray, float, float]:
    """Compute lightweight 96x54 RGB thumbnail, dark-modal score, and purple Timewarp score."""
    with Image.open(img_path) as im:
        thumb = np.asarray(im.convert("RGB").resize((96, 54), Image.Resampling.BILINEAR), dtype=np.float32)
    # Dark outer border + brighter center indicates modal overlay (hero_select / discover)
    border = np.concatenate([thumb[:8, :].reshape(-1, 3), thumb[-8:, :].reshape(-1, 3)], axis=0)
    center = thumb[14:40, 18:78].reshape(-1, 3)
    modal_score = float(max(0.0, center.mean() - border.mean()) / 255.0)
    # Purple/violet dominance (R>90, B>110, B>G+20, R>G+10) indicates Patch 37.2 Timewarp screen
    r, g, b = thumb[:, :, 0], thumb[:, :, 1], thumb[:, :, 2]
    purple_mask = (r > 80) & (b > 105) & ((b - g) > 18) & ((r - g) > 8)
    timewarp_score = float(purple_mask.mean())
    return thumb, modal_score, timewarp_score


def select_key_event_frames(
    dense_frames: list[tuple[int, Path]],
    *,
    target_frames: int = 56,
) -> list[tuple[int, Path, str]]:
    """Select 45-65 high-information event frames covering opening, pre-T5, post-T5, and modals."""
    if not dense_frames:
        return []
    dense_frames = sorted(dense_frames, key=lambda x: x[0])
    if len(dense_frames) <= target_frames:
        return [(t, p, "dense_all") for t, p in dense_frames]

    thumbs: list[np.ndarray] = []
    modal_scores: list[float] = []
    tw_scores: list[float] = []
    for _, p in dense_frames:
        th, ms, tw = _score_frame_features(p)
        thumbs.append(th)
        modal_scores.append(ms)
        tw_scores.append(tw)

    diffs = [0.0]
    for i in range(1, len(thumbs)):
        diffs.append(float(np.abs(thumbs[i] - thumbs[i - 1]).mean() / 255.0))

    max_t = dense_frames[-1][0]
    selected_idx: dict[int, str] = {}

    def _pick_best_in_window(lo_t: int, hi_t: int, tag: str, prefer_modal: bool = False) -> None:
        cands = [i for i, (t, _) in enumerate(dense_frames) if lo_t <= t < hi_t and i not in selected_idx]
        if not cands:
            return
        if prefer_modal:
            best = max(cands, key=lambda i: modal_scores[i] + 2.0 * tw_scores[i] + 0.5 * diffs[i])
        else:
            best = max(cands, key=lambda i: diffs[i] + 0.6 * modal_scores[i] + 1.5 * tw_scores[i])
        selected_idx[best] = tag

    # 1. Opening / Hero Select (0s..80s): dense 16s buckets
    for t0 in range(8, min(80, max_t), 16):
        _pick_best_in_window(t0, t0 + 16, "opening", prefer_modal=True)

    # 2. Pre-Tier-5 critical development phase (first 48% of match, min 420s): 16s buckets
    pre_t5_end = min(max_t, max(420, int(max_t * 0.48)))
    for t0 in range(80, pre_t5_end, 16):
        _pick_best_in_window(t0, t0 + 16, "pre_tier5")

    # 3. Post-Tier-5 development / pivot / endgame: 24s buckets
    for t0 in range(pre_t5_end, max_t + 1, 24):
        _pick_best_in_window(t0, t0 + 24, "post_tier5")

    # 4. Top Timewarp & Modal peaks (ensure Timewarp / Discover popups are never missed)
    tw_ranked = sorted(range(len(dense_frames)), key=lambda i: tw_scores[i], reverse=True)
    for i in tw_ranked[:8]:
        if tw_scores[i] >= 0.08 and i not in selected_idx:
            selected_idx[i] = "timewarp_peak"
            if i + 1 < len(dense_frames) and (i + 1) not in selected_idx:
                selected_idx[i + 1] = "timewarp_after"

    modal_ranked = sorted(range(len(dense_frames)), key=lambda i: modal_scores[i], reverse=True)
    for i in modal_ranked[:8]:
        if modal_scores[i] >= 0.14 and i not in selected_idx:
            selected_idx[i] = "modal_peak"

    # Trim gently if over target_frames + 12 (never drop opening/timewarp_peak)
    cap = target_frames + 12
    if len(selected_idx) > cap:
        protected = {i for i, tag in selected_idx.items() if tag in ("opening", "timewarp_peak", "timewarp_after")}
        removable = sorted(
            [i for i in selected_idx if i not in protected],
            key=lambda i: diffs[i] + modal_scores[i] + tw_scores[i],
        )
        for i in removable[: len(selected_idx) - cap]:
            del selected_idx[i]

    return [(dense_frames[i][0], dense_frames[i][1], selected_idx[i]) for i in sorted(selected_idx)]


def _download_and_select_events(
    video: dict[str, Any],
    frames_root: Path,
    tmp_dir: Path,
    *,
    scan_step_sec: int = 4,
    target_frames: int = 56,
) -> list[tuple[int, Path, str]]:
    """Download <=720p video, do 1-pass dense ffmpeg scan, persist selected event frames, delete mp4."""
    bvid = video["bvid"]
    v_dir = frames_root / bvid
    manifest_path = v_dir / "events.json"
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        out = [(int(e["t_sec"]), v_dir / e["filename"], str(e["tag"])) for e in saved]
        if out and all(p.is_file() for _, p, _ in out):
            return out

    tmp_dir.mkdir(parents=True, exist_ok=True)
    scan_dir = tmp_dir / f"scan_{bvid}"
    if scan_dir.exists():
        shutil.rmtree(scan_dir, ignore_errors=True)
    scan_dir.mkdir(parents=True, exist_ok=True)

    out_tpl = str(tmp_dir / f"{bvid}.%(ext)s")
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
    matches = sorted(tmp_dir.glob(f"{bvid}.*"))
    vid_file = next((m for m in matches if m.suffix.lower() in (".mp4", ".mkv", ".flv", ".webm")), None)
    if proc.returncode != 0 or vid_file is None:
        shutil.rmtree(scan_dir, ignore_errors=True)
        raise RuntimeError(f"yt-dlp failed for {bvid}: {(proc.stderr or proc.stdout).strip()[:160]}")

    ffmpeg_exe = _ffmpeg()
    try:
        # Fast keyframe-only sequential scan (~50-100x faster than decoding every 60fps frame)
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-skip_frame",
                "nokey",
                "-i",
                str(vid_file),
                "-vsync",
                "vfr",
                "-vf",
                f"fps=1/{max(1, scan_step_sec)}",
                "-q:v",
                "3",
                str(scan_dir / "seq_%05d.jpg"),
            ],
            capture_output=True,
            check=False,
        )
        seq_files = sorted(scan_dir.glob("seq_*.jpg"))
        if len(seq_files) < 12:
            # Fallback if keyframes are sparse
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(vid_file),
                    "-vf",
                    f"fps=1/{max(1, scan_step_sec)}",
                    "-q:v",
                    "3",
                    str(scan_dir / "seq_%05d.jpg"),
                ],
                capture_output=True,
                check=False,
            )
            seq_files = sorted(scan_dir.glob("seq_*.jpg"))
        dense = [(idx * scan_step_sec, p) for idx, p in enumerate(seq_files, start=1)]
        selected = select_key_event_frames(dense, target_frames=target_frames)

        v_dir.mkdir(parents=True, exist_ok=True)
        persisted: list[tuple[int, Path, str]] = []
        manifest_rows: list[dict[str, Any]] = []
        for t_sec, src, tag in selected:
            fname = f"event_{t_sec:04d}s.jpg"
            dst = v_dir / fname
            shutil.copy2(src, dst)
            persisted.append((t_sec, dst, tag))
            manifest_rows.append({"t_sec": t_sec, "filename": fname, "tag": tag})
        manifest_path.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return persisted
    finally:
        try:
            vid_file.unlink(missing_ok=True)
        except OSError:
            pass
        shutil.rmtree(scan_dir, ignore_errors=True)


def _call_deepseek_layer1(
    frame_path: Path,
    meta: dict[str, Any],
    *,
    key: str,
    timeout: int = 60,
    max_retries: int = 3,
) -> dict[str, Any]:
    model = _read_setting("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _read_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    b64 = base64.b64encode(_build_composite_bytes(frame_path)).decode("ascii")
    payload = {
        "model": model,
        "max_tokens": 360,
        "temperature": 0.0,
        "stream": False,
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": _LAYER1_SYSTEM},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"视频：{meta.get('bvid')} 时间：{meta.get('t_sec')}s 阶段标签：{meta.get('tag')}\n{_LAYER1_PROMPT}",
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
    raise last_err or RuntimeError("DeepSeek Layer1 failed")


def build_layer1_trajectories(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build monotonic-validated Layer 1 trajectories + Layer 2 candidate pairs (before/after)."""
    by_bvid: dict[str, list[dict[str, Any]]] = {}
    for line in raw_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        bvid = r.get("bvid")
        if not bvid or bvid in HOLDOUT_BVIDS:
            continue
        by_bvid.setdefault(bvid, []).append(r)

    traj_rows: list[dict[str, Any]] = []
    layer2_pairs: list[dict[str, Any]] = []

    for bvid, items in sorted(by_bvid.items()):
        items.sort(key=lambda x: int(x.get("t_sec", 0)))
        max_turn = 0
        max_tier = 1
        seen_modal_times: set[int] = set()
        for idx, r in enumerate(items):
            v = r.get("vision") or {}
            if not v.get("is_bg_match"):
                continue
            phase = v.get("phase") or "other"
            t_sec = int(r.get("t_sec", 0))

            # Collect Layer 2 before/after pairs for text-visible modal screens
            if phase in ("hero_select", "timewarp", "discover"):
                # Deduplicate adjacent modal frames within 20s
                if not any(abs(t_sec - prev_t) <= 20 for prev_t in seen_modal_times):
                    seen_modal_times.add(t_sec)
                    after_r = items[idx + 1] if idx + 1 < len(items) else None
                    layer2_pairs.append({
                        "bvid": bvid,
                        "source": r.get("url"),
                        "recording_id": bvid,
                        "match_id": f"{bvid}-m1",
                        "player": r.get("author"),
                        "pubdate": r.get("pubdate_str"),
                        "roster_tier": r.get("roster_tier", "high_mmr"),
                        "split": assign_deterministic_split(bvid),
                        "kind": "hero_select" if phase == "hero_select" else ("timewarp" if phase == "timewarp" else "key_choice"),
                        "phase": phase,
                        "turn": v.get("turn"),
                        "before_ms": t_sec * 1000,
                        "after_ms": int(after_r["t_sec"]) * 1000 if after_r else (t_sec + 12) * 1000,
                        "before_frame": r.get("frame_path"),
                        "after_frame": after_r.get("frame_path") if after_r else None,
                    })

            turn = v.get("turn")
            tier = v.get("tier")
            gold_max = v.get("gold_max")
            if not isinstance(turn, int) and isinstance(gold_max, int) and 3 <= gold_max <= 9:
                turn = gold_max - 2
            if not (isinstance(turn, int) and 1 <= turn <= 25):
                continue
            if not (isinstance(tier, int) and 1 <= tier <= 6):
                continue
            if turn < max_turn or tier < max_tier:
                continue
            if tier >= 4 and turn < tier:
                continue
            max_turn = turn
            max_tier = tier

            row: dict[str, Any] = {
                "split": assign_deterministic_split(bvid),
                "recording_id": bvid,
                "source": r.get("url"),
                "player": r.get("author"),
                "pubdate": r.get("pubdate_str"),
                "roster_tier": r.get("roster_tier", "high_mmr"),
                "t_sec": t_sec,
                "tag": r.get("tag"),
                "frame_path": r.get("frame_path"),
                "phase": phase,
                "turn": turn,
                "tier_before": tier,
                "stage_note": v.get("stage_note"),
                "before": {
                    "phase": "timewarp" if phase == "timewarp" else "recruit",
                    "turn": turn,
                    "tier": tier,
                    "gold": v.get("gold_current"),
                    "chronum": v.get("chronum"),
                    "health": v.get("health"),
                    "armor": v.get("armor"),
                    "hand_count": v.get("hand_count"),
                    "shop_minion_count": v.get("shop_minion_count"),
                    "board_minion_count": v.get("board_minion_count"),
                },
            }
            stats = v.get("board_total_stats")
            if isinstance(stats, (int, float)) and 0 < stats <= 5_000_000:
                row["board_total_stats"] = int(stats)
            traj_rows.append(row)
    return traj_rows, layer2_pairs


def run_layer2_decisions(
    pairs: list[dict[str, Any]],
    *,
    draft_out: Path,
    compiled_out: Path,
    key: str,
    workers: int = 6,
    max_pairs: int = 120,
) -> dict[str, Any]:
    """Annotate Layer 2 modal pairs (hero_select / timewarp / discover) and compile against TavernGym."""
    done_keys: set[tuple[str, int]] = set()
    if draft_out.is_file():
        for line in draft_out.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((str(r.get("recording_id")), int(r.get("before_ms", -1))))

    pending = [
        p for p in pairs
        if (str(p["recording_id"]), int(p["before_ms"])) not in done_keys
        and p.get("before_frame") and Path(p["before_frame"]).is_file()
    ]
    if max_pairs > 0:
        pending = pending[:max_pairs]

    matcher = CatalogMatcher()
    draft_out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    annotated_new = 0
    errors = 0

    def _job(pair: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        b_img = Path(pair["before_frame"])
        a_img = Path(pair["after_frame"]) if pair.get("after_frame") and Path(pair["after_frame"]).is_file() else None
        res = call_deepseek_vision(b_img, a_img, pair, key=key)
        return pair, res

    if pending:
        with draft_out.open("a", encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_job, p) for p in pending]
                for fut in as_completed(futs):
                    try:
                        pair, res = fut.result()
                    except Exception:
                        errors += 1
                        continue
                    row = vision_to_annotation_row(
                        pair,
                        res["parsed"],
                        matcher,
                        source=pair["source"],
                        recording_id=pair["recording_id"],
                        patch="37.2",
                        split=pair["split"],
                    )
                    row["pubdate"] = pair.get("pubdate")
                    row["roster_tier"] = pair.get("roster_tier")
                    with lock:
                        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                        f.flush()
                        annotated_new += 1

    compiled_counts: dict[str, Any] = {}
    if draft_out.is_file() and draft_out.stat().st_size > 0:
        if compiled_out.exists():
            compiled_out.unlink()
        compiled_counts = compile_video(draft_out, compiled_out, "37.2")

    return {
        "layer2_pairs_total": len(pairs),
        "layer2_annotated_new": annotated_new,
        "layer2_errors": errors,
        "layer2_compiled_counts": compiled_counts,
        "draft_out": str(draft_out),
        "compiled_out": str(compiled_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=Path("runs/dataset_37_2"))
    ap.add_argument("--tmp-dir", type=Path, default=Path("runs/video/train_raw_tmp"))
    ap.add_argument("--scan-step-sec", type=int, default=4, help="Local ffmpeg dense scan interval (seconds)")
    ap.add_argument("--target-frames", type=int, default=56, help="Target event frames per match (45-65)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Max videos to process (0 = all)")
    ap.add_argument("--min-date", default="2026-12-06", help="Minimum YYYY-MM-DD pubdate filter")
    ap.add_argument("--run-layer2", action="store_true", help="Also run Layer 2 modal decision extraction & compile")
    ap.add_argument("--max-layer2-pairs", type=int, default=120)
    args = ap.parse_args()

    key = read_key()
    if not key:
        sys.exit("DEEPSEEK_API_KEY not found in .env or environment")

    frames_root = args.dataset_root / "frames"
    traj_dir = args.dataset_root / "trajectories"
    dec_dir = args.dataset_root / "decisions_verified"
    raw_out = traj_dir / "raw_events.jsonl"
    traj_out = traj_dir / "trajectories_train.jsonl"
    pairs_out = dec_dir / "modal_pairs_index.jsonl"
    draft_out = dec_dir / "draft_decisions.jsonl"
    compiled_out = dec_dir / "compiled_decisions.jsonl"

    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    candidates = [
        v for v in candidates
        if v.get("bvid") not in HOLDOUT_BVIDS and str(v.get("pubdate_str", "")) >= args.min_date
    ]
    candidates.sort(
        key=lambda x: (-int(x.get("pubdate", 0)), 0 if x.get("roster_tier") == "champion" else 1, -int(x.get("play", 0)))
    )
    if args.limit > 0:
        candidates = candidates[: args.limit]

    done_keys: set[tuple[str, int]] = set()
    if raw_out.is_file():
        for line in raw_out.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((str(r.get("bvid")), int(r.get("t_sec", -1))))

    raw_out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = {"videos_ok": 0, "videos_failed": 0, "frames_new": 0, "frames_skipped": 0, "api_errors": 0,
             "prompt_tokens": 0, "completion_tokens": 0}

    with raw_out.open("a", encoding="utf-8") as raw_f:
        for idx, video in enumerate(candidates, start=1):
            bvid = video["bvid"]
            try:
                events = _download_and_select_events(
                    video,
                    frames_root,
                    args.tmp_dir,
                    scan_step_sec=args.scan_step_sec,
                    target_frames=args.target_frames,
                )
            except Exception as exc:
                stats["videos_failed"] += 1
                print(f"[{idx}/{len(candidates)}] SKIP {bvid}: {exc}", flush=True)
                continue

            todo = [(t, p, tag) for t, p, tag in events if (bvid, t) not in done_keys]
            stats["frames_skipped"] += len(events) - len(todo)
            if not todo:
                stats["videos_ok"] += 1
                continue

            def _job(t_sec: int, f_path: Path, tag: str) -> tuple[int, Path, str, dict[str, Any]]:
                res = _call_deepseek_layer1(f_path, {**video, "t_sec": t_sec, "tag": tag}, key=key)
                return t_sec, f_path, tag, res

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = [pool.submit(_job, t, p, tag) for t, p, tag in todo]
                for fut in as_completed(futs):
                    try:
                        t_sec, f_path, tag, res = fut.result()
                    except Exception:
                        stats["api_errors"] += 1
                        continue
                    record = {
                        "bvid": bvid,
                        "t_sec": t_sec,
                        "tag": tag,
                        "frame_path": str(f_path),
                        "author": video.get("author"),
                        "title": video.get("title"),
                        "url": video.get("url"),
                        "pubdate": video.get("pubdate"),
                        "pubdate_str": video.get("pubdate_str"),
                        "roster_tier": video.get("roster_tier", "high_mmr"),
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
            print(
                f"[{idx}/{len(candidates)}] {bvid} ({video.get('pubdate_str')}) | "
                f"events={len(events)} new={len(todo)} ok={stats['videos_ok']} err={stats['api_errors']}",
                flush=True,
            )

    traj_rows, modal_pairs = build_layer1_trajectories(raw_out)
    traj_out.parent.mkdir(parents=True, exist_ok=True)
    with traj_out.open("w", encoding="utf-8") as f:
        for r in traj_rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    pairs_out.parent.mkdir(parents=True, exist_ok=True)
    with pairs_out.open("w", encoding="utf-8") as f:
        for p in modal_pairs:
            f.write(json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary: dict[str, Any] = {
        "layer1_stats": stats,
        "layer1_traj_rows": len(traj_rows),
        "layer1_unique_videos": len({r["recording_id"] for r in traj_rows}),
        "layer2_modal_pairs_found": len(modal_pairs),
        "traj_out": str(traj_out),
        "pairs_out": str(pairs_out),
    }
    if args.run_layer2 and modal_pairs:
        summary["layer2"] = run_layer2_decisions(
            modal_pairs,
            draft_out=draft_out,
            compiled_out=compiled_out,
            key=key,
            workers=min(6, args.workers),
            max_pairs=args.max_layer2_pairs,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
