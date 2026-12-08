"""Tests for the 3-layer Patch 37.2 dataset warehouse (event frame selection, trajectories, Power.log)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from scripts.deepseek_full_match_ingest import build_layer1_trajectories, select_key_event_frames
from scripts.extract_powerlog_dataset import extract_powerlog_decisions


def test_select_key_event_frames_covers_opening_pret5_postt5_and_timewarp(tmp_path: Path):
    dense: list[tuple[int, Path]] = []
    # Create 240 synthetic frames (every 4s = 960s = 16 min match)
    for i in range(1, 241):
        t = i * 4
        p = tmp_path / f"seq_{i:05d}.jpg"
        # Inject a purple Timewarp screen at t=360s and a bright-center modal at t=24s
        if t == 360:
            im = Image.new("RGB", (64, 36), (130, 40, 175))
        elif t == 24:
            im = Image.new("RGB", (64, 36), (10, 10, 10))
            for x in range(16, 48):
                for y in range(10, 26):
                    im.putpixel((x, y), (220, 220, 220))
        else:
            val = (i * 17) % 200
            im = Image.new("RGB", (64, 36), (val, val, val))
        im.save(p, format="JPEG", quality=75)
        dense.append((t, p))

    selected = select_key_event_frames(dense, target_frames=56)
    times = [t for t, _, _ in selected]
    tags = {tag for _, _, tag in selected}
    assert 40 <= len(selected) <= 68
    assert times == sorted(times)
    assert "opening" in tags and "pre_tier5" in tags and "post_tier5" in tags
    assert 360 in times  # Purple Timewarp frame must be captured


def test_build_layer1_trajectories_monotonic_and_modal_pairs(tmp_path: Path):
    raw = tmp_path / "raw_events.jsonl"
    f1 = tmp_path / "f1.jpg"
    f2 = tmp_path / "f2.jpg"
    f1.write_bytes(b"jpg")
    f2.write_bytes(b"jpg")
    rows = [
        {
            "bvid": "BV1TEST12345", "t_sec": 20, "tag": "opening", "frame_path": str(f1),
            "author": "lighting", "url": "https://www.bilibili.com/video/BV1TEST12345",
            "pubdate_str": "2026-12-08 01:00", "roster_tier": "champion",
            "vision": {"is_bg_match": True, "phase": "hero_select", "turn": None, "tier": None},
        },
        {
            "bvid": "BV1TEST12345", "t_sec": 60, "tag": "pre_tier5", "frame_path": str(f2),
            "author": "lighting", "url": "https://www.bilibili.com/video/BV1TEST12345",
            "pubdate_str": "2026-12-08 01:00", "roster_tier": "champion",
            "vision": {"is_bg_match": True, "phase": "recruit", "turn": 2, "tier": 2, "gold_current": 0, "gold_max": 4, "board_total_stats": 8},
        },
        # Noisy regression (tier drops to 1) should be filtered out
        {
            "bvid": "BV1TEST12345", "t_sec": 90, "tag": "pre_tier5", "frame_path": str(f2),
            "author": "lighting", "url": "https://www.bilibili.com/video/BV1TEST12345",
            "pubdate_str": "2026-12-08 01:00", "roster_tier": "champion",
            "vision": {"is_bg_match": True, "phase": "recruit", "turn": 3, "tier": 1},
        },
        # Holdout video must be excluded
        {
            "bvid": "BV1kZCczeEjG", "t_sec": 60, "tag": "pre_tier5", "frame_path": str(f2),
            "author": "郭枫荷", "url": "https://www.bilibili.com/video/BV1kZCczeEjG",
            "pubdate_str": "2026-12-05 12:00", "roster_tier": "high_mmr",
            "vision": {"is_bg_match": True, "phase": "recruit", "turn": 2, "tier": 2},
        },
    ]
    raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    traj, pairs = build_layer1_trajectories(raw)
    assert len(traj) == 1
    assert traj[0]["recording_id"] == "BV1TEST12345"
    assert traj[0]["turn"] == 2 and traj[0]["tier_before"] == 2
    assert traj[0]["board_total_stats"] == 8
    assert len(pairs) == 1
    assert pairs[0]["kind"] == "hero_select"
    assert pairs[0]["after_frame"] == str(f2)


def test_extract_powerlog_decisions_empty_log_smoke(tmp_path: Path):
    lp = tmp_path / "Hearthstone_2026_12_08" / "Power.log"
    lp.parent.mkdir()
    lp.write_text("D 01:00:00.0000000 GameState.DebugPrintPower() - CREATE_GAME\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    res = extract_powerlog_decisions([lp], out, split="holdout")
    assert res["records_extracted"] == 0
    assert out.is_file()
