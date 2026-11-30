"""TavernBench interactive quiz loader & simulator-backed scoring helper."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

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
