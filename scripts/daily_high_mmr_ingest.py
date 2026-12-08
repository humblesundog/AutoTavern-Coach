"""Daily incremental Patch 37.2 high-MMR & tournament champion video ingestion via DeepSeek Vision.

Targets verified Battlegrounds tournament champions and top-MMR streamers (e.g. lighting,
风二, 小孩无敌/小马无敌, CIaoNone/告辞, 郭枫荷, 墨衣, 瓦莉拉, 衣锦夜行, 太极剑, Jeef,
Bofur, XQN, Shadybunny), deduplicates against all previously processed BVIDs and holdout
BVIDs, runs `scripts/deepseek_batch_curves.py` on new matches (newest-first), and refreshes
`runs/strategy_37_2/opponent_calibration_37_2.json` with exponential recency weighting.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import urllib.parse
import urllib.request

from scripts.deepseek_batch_curves import HOLDOUT_BVIDS


# Curated Patch 37.2 roster: (search_keyword, tier_label)
# Tier 1: Official tournament champions (Golden Chessboard / World / Lobby Legends)
# Tier 2: Persistent top-MMR (13k-16k+) streamers & high-MMR curators
ROSTER_QUERIES: list[tuple[str, str]] = [
    # Tournament Champions
    ("酒馆战棋 lighting", "champion"),
    ("酒馆战棋 风二", "champion"),
    ("酒馆战棋 小孩无敌", "champion"),
    ("酒馆战棋 小马无敌", "champion"),
    ("酒馆战棋 告辞", "champion"),
    ("酒馆战棋 CIaoNone", "champion"),
    ("酒馆战棋 Jeef", "champion"),
    ("酒馆战棋 黄金棋坛", "champion"),
    # Top-MMR Streamers & Regulars
    ("酒馆战棋 郭枫荷", "high_mmr"),
    ("酒馆战棋 墨衣", "high_mmr"),
    ("酒馆战棋 瓦莉拉", "high_mmr"),
    ("酒馆战棋 衣锦夜行", "high_mmr"),
    ("酒馆战棋 太极剑", "high_mmr"),
    ("酒馆战棋 新娘", "high_mmr"),
    ("酒馆战棋 驴鸽", "high_mmr"),
    ("酒馆战棋 Shadybunny", "high_mmr"),
    ("酒馆战棋 Bofur", "high_mmr"),
    ("酒馆战棋 XQN", "high_mmr"),
]

_EXCLUDE_TITLE_WORDS = ("标准", "狂野", "竞技场", "老头杯", "预览", "一图流", "补丁说明", "酒馆战棋更新日志")


def _load_existing_bvids(raw_paths: list[Path]) -> set[str]:
    seen = set(HOLDOUT_BVIDS)
    for p in raw_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            bvid = r.get("bvid") or r.get("recording_id")
            if isinstance(bvid, str) and bvid.startswith("BV"):
                seen.add(bvid)
    return seen


def _parse_duration_sec(dur: str) -> int:
    parts = [int(x) for x in str(dur or "").split(":") if x.isdigit()]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0


def discover_new_videos(
    *,
    existing_bvids: set[str],
    min_date: str = "2026-12-03",
    pages_per_query: int = 1,
) -> list[dict[str, Any]]:
    cutoff = int(datetime.strptime(min_date, "%Y-%m-%d").timestamp())
    found: dict[str, dict[str, Any]] = {}
    for kw, tier in ROSTER_QUERIES:
        q = urllib.parse.quote(kw)
        for page in range(1, pages_per_query + 1):
            url = (
                "https://api.bilibili.com/x/web-interface/search/type"
                f"?search_type=video&keyword={q}&order=pubdate&page={page}&page_size=20"
            )
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                    "Referer": "https://www.bilibili.com/",
                    "Cookie": "buvid3=1",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=12) as resp:
                    res = json.load(resp)
            except Exception:
                continue
            for v in (res.get("data") or {}).get("result") or []:
                bvid = v.get("bvid")
                pub = int(v.get("pubdate") or 0)
                title = re.sub(r"<[^>]+>", "", v.get("title") or "").strip()
                dur_sec = _parse_duration_sec(v.get("duration") or "")
                if not bvid or bvid in existing_bvids or pub < cutoff:
                    continue
                if not (480 <= dur_sec <= 2700):
                    continue
                if any(bad in title for bad in _EXCLUDE_TITLE_WORDS):
                    continue
                prev = found.get(bvid)
                if prev is None:
                    found[bvid] = {
                        "bvid": bvid,
                        "pubdate": pub,
                        "pubdate_str": datetime.fromtimestamp(pub).strftime("%Y-%m-%d %H:%M"),
                        "author": v.get("author") or "",
                        "duration": str(v.get("duration") or ""),
                        "dur_sec": dur_sec,
                        "play": int(v.get("play") or 0),
                        "title": title,
                        "url": f"https://www.bilibili.com/video/{bvid}",
                        "roster_tier": tier,
                        "matched_query": kw,
                    }
                elif tier == "champion" and prev["roster_tier"] != "champion":
                    prev["roster_tier"] = "champion"
                    prev["matched_query"] = kw
            time.sleep(0.2)

    # Sort newest first; on same day/hour prioritize champions then higher views
    return sorted(
        found.values(),
        key=lambda x: (-int(x["pubdate"]), 0 if x["roster_tier"] == "champion" else 1, -int(x["play"])),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-date", default="2026-12-06", help="Minimum Patch 37.2 video date (YYYY-MM-DD)")
    ap.add_argument("--max-new-videos", type=int, default=30, help="Cap new videos processed per daily run")
    ap.add_argument("--target-frames", type=int, default=56, help="Target high-density event frames per match")
    ap.add_argument("--scan-step-sec", type=int, default=4, help="Local ffmpeg dense scan step in seconds")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--recency-half-life-days", type=float, default=2.5)
    ap.add_argument("--min-matches", type=int, default=10)
    ap.add_argument("--run-layer2", action="store_true", help="Also run Layer 2 modal decision extraction & compile")
    ap.add_argument("--dry-run", action="store_true", help="Only discover and list new videos without annotating")
    args = ap.parse_args()

    # Only skip BVIDs already ingested into the high-density dataset_37_2 warehouse (or holdout)
    existing = _load_existing_bvids([
        Path("runs/dataset_37_2/trajectories/raw_events.jsonl"),
    ])
    new_videos = discover_new_videos(existing_bvids=existing, min_date=args.min_date, pages_per_query=2)
    if args.max_new_videos > 0:
        new_videos = new_videos[: args.max_new_videos]

    cand_path = Path("runs/dataset_37_2/trajectories/daily_roster_candidates.json")
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_path.write_text(json.dumps(new_videos, ensure_ascii=False, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "existing_high_density_bvids": len(existing),
        "new_videos_found": len(new_videos),
        "champions_found": sum(1 for v in new_videos if v["roster_tier"] == "champion"),
        "sample_new": [
            {"pubdate": v["pubdate_str"], "bvid": v["bvid"], "tier": v["roster_tier"], "query": v["matched_query"], "title": v["title"][:40]}
            for v in new_videos[:12]
        ],
    }
    if args.dry_run or not new_videos:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    py = sys.executable
    ingest_cmd = [
        py, "-u", "-X", "utf8", "-m", "scripts.deepseek_full_match_ingest",
        "--candidates", str(cand_path),
        "--scan-step-sec", str(args.scan_step_sec),
        "--target-frames", str(args.target_frames),
        "--workers", str(args.workers),
        "--min-date", args.min_date,
    ]
    subprocess.run(ingest_cmd, check=True)

    # Layer 2: run zoomed modal-choice extractor directly on modal_pairs_index.jsonl (avoids double Vision API spend)
    if args.run_layer2 and Path("runs/dataset_37_2/decisions_verified/modal_pairs_index.jsonl").is_file():
        modal_cmd = [
            py, "-u", "-X", "utf8", "-m", "scripts.extract_modal_choices_37_2",
            "--resume",
            "--workers", str(max(1, min(6, args.workers))),
        ]
        subprocess.run(modal_cmd, check=True)

    cal_cmd = [
        py, "-X", "utf8", "-m", "training.scripts.calibrate_opponents",
        "--video", "runs/dataset_37_2/trajectories/trajectories_train.jsonl",
        "--video", "runs/video/train_annotations/batch_37_2_expanded_train.jsonl",
        "--video", "runs/video/train_annotations/batch_37_2_curves_consensus_train.jsonl",
        "--opponent-library", "runs/strategy_37_2/opponents_observed_v3.jsonl",
        "--min-matches", str(args.min_matches),
        "--recency-half-life-days", str(args.recency_half_life_days),
        "--champion-weight", "2.0",
        "--output", "runs/strategy_37_2/opponent_calibration_37_2.json",
    ]
    subprocess.run(cal_cmd, check=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
