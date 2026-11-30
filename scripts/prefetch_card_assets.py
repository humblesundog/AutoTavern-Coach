#!/usr/bin/env python3
"""Prefetch Hearthstone Battlegrounds CardID catalog index and local artwork cache.

Reads active CardIDs from TavernGym's built-in catalog, exports a clean local JSON
index (`data/card_catalog_index.json`), and downloads HearthstoneJSON 256x `.webp`
artwork into `data/art_cache/art/` with resume support (skips already-cached files).

Usage:
    python scripts/prefetch_card_assets.py
    python scripts/prefetch_card_assets.py --all --workers 12
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import httpx
import taverngym

ART_URL_TPL = "https://art.hearthstonejson.com/v1/256x/{card_id}.webp"
DEFAULT_CACHE_DIR = Path("data/art_cache/art")
DEFAULT_INDEX_PATH = Path("data/card_catalog_index.json")


def export_catalog_index(out_path: Path = DEFAULT_INDEX_PATH) -> list[dict]:
    catalog = json.loads(taverngym.catalog_json())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    index = {
        c["id"]: {
            "cid": c.get("cid"),
            "id": c["id"],
            "name": c.get("name", ""),
            "name_zh": c.get("name_zh", ""),
            "kind": c.get("kind", ""),
            "tier": c.get("tier", 0),
            "atk": c.get("atk", 0),
            "hp": c.get("hp", 0),
            "cost": c.get("cost", 0),
            "races": c.get("races", []),
            "text_zh": c.get("text_zh", ""),
            "in_pool": bool(c.get("in_pool", False)),
            "implemented": bool(c.get("implemented", False)),
        }
        for c in catalog
        if c.get("id")
    }
    meta = {
        "game_version": taverngym.build_info().get("game_version", ""),
        "source_hash": taverngym.build_info().get("source_hash", ""),
        "total_cards": len(index),
        "cards": index,
    }
    out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return catalog


def prefetch_art(
    card_ids: list[str],
    cache_dir: Path = DEFAULT_CACHE_DIR,
    workers: int = 12,
    timeout: float = 8.0,
) -> dict[str, int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    unique_ids = sorted(set(cid for cid in card_ids if cid))
    to_fetch = [cid for cid in unique_ids if not (cache_dir / f"{cid}.webp").is_file()]
    skipped = len(unique_ids) - len(to_fetch)

    downloaded = 0
    missing = 0
    errors = 0

    if not to_fetch:
        return {"total": len(unique_ids), "skipped": skipped, "downloaded": 0, "missing": 0, "errors": 0}

    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    with httpx.Client(timeout=timeout, follow_redirects=True, limits=limits) as client:

        def _fetch_one(cid: str) -> str:
            url = ART_URL_TPL.format(card_id=cid)
            try:
                resp = client.get(url)
                if resp.status_code == 200 and resp.content:
                    (cache_dir / f"{cid}.webp").write_bytes(resp.content)
                    return "ok"
                if resp.status_code == 404:
                    return "missing"
                return "error"
            except Exception:
                return "error"

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for status in ex.map(_fetch_one, to_fetch):
                if status == "ok":
                    downloaded += 1
                elif status == "missing":
                    missing += 1
                else:
                    errors += 1

    return {
        "total": len(unique_ids),
        "skipped": skipped,
        "downloaded": downloaded,
        "missing": missing,
        "errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Prefetch Battlegrounds CardID index and local artwork cache.")
    ap.add_argument("--all", action="store_true", help="Download art for all catalog entries (default: active/in_pool/implemented only)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--index-path", default=str(DEFAULT_INDEX_PATH))
    args = ap.parse_args()

    t0 = time.perf_counter()
    catalog = export_catalog_index(Path(args.index_path))
    if args.all:
        target_ids = [c["id"] for c in catalog if c.get("id")]
    else:
        target_ids = [
            c["id"]
            for c in catalog
            if c.get("id") and (c.get("in_pool") or c.get("implemented") or c.get("kind") in ("hero", "trinket_lesser", "trinket_greater"))
        ]

    stats = prefetch_art(target_ids, cache_dir=Path(args.cache_dir), workers=args.workers)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["index_path"] = args.index_path
    stats["cache_dir"] = args.cache_dir
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
