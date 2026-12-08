"""Build high-MMR opponent curve calibration JSON from train-split video annotations and real combat logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.rl.pressure import build_calibration_from_sources


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--video",
        type=Path,
        action="append",
        default=[],
        help="Compiled or raw video_decisions JSONL file(s); strictly reads split=='train' only.",
    )
    ap.add_argument(
        "--opponent-library",
        type=Path,
        action="append",
        default=[],
        help="Combat-observed real opponent JSONL file(s) (e.g. runs/strategy_37_2/opponents_observed_v3.jsonl).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON path passed to training.scripts.train --opponent-calibration.",
    )
    ap.add_argument(
        "--min-matches",
        type=int,
        default=10,
        help="Minimum independent matches per tier before enabling quantile calibration (under-sampled tiers keep safe defaults).",
    )
    ap.add_argument(
        "--recency-half-life-days",
        type=float,
        default=0.0,
        help="Exponential recency half-life in days (0 = unweighted; e.g. 3.0 weights newer Patch 37.2 matches higher).",
    )
    ap.add_argument(
        "--champion-weight",
        type=float,
        default=2.0,
        help="Relative weight multiplier for tournament-champion (`roster_tier=='champion'`) matches vs 1.0 regulars.",
    )
    args = ap.parse_args()
    summary = build_calibration_from_sources(
        video_jsonl_paths=args.video,
        opponent_library_paths=args.opponent_library,
        output_path=args.output,
        min_matches_per_tier=args.min_matches,
        recency_half_life_days=args.recency_half_life_days,
        champion_weight=args.champion_weight,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
