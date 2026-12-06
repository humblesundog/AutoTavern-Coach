"""Unseen-seed arena evaluation CLI (Gate G3/G4)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import taverngym
import torch

from training.eval.arena import (
    DEFAULT_MAX_LOOP_STEPS,
    evaluate_gate,
    evaluate_head_to_head,
    evaluate_vs_bots,
    evaluate_vs_pressure,
)
from training.models.checkpoint import load_checkpoint
from training.rl.pressure import load_opponent_calibration


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate AutoTavern checkpoints on unseen seeds")
    ap.add_argument("--ckpt", required=True, help="Candidate checkpoint path")
    ap.add_argument("--stage", default="", choices=["", "screen", "confirm"],
                    help="Sequential gate mode: screen (64 pairs, 2 arenas) or confirm (256 pairs, 3 arenas)")
    ap.add_argument("--heldout-pressure", action="store_true", help="Include two unseen scaling opponents")
    ap.add_argument("--paired-pressure", action="store_true", help="Run the paired comparison in mixed scaling lobbies")
    ap.add_argument("--coach-recruit-mask", action="store_true",
                    help="Mask board moves in the paired comparison to measure the recruit policy")
    ap.add_argument("--allow-board-moves", action="store_true",
                    help="In --stage gate mode, allow model board moves instead of applying the default recruit mask")
    ap.add_argument("--baseline", default="", help="Optional baseline checkpoint for head-to-head Gate G3/G4")
    ap.add_argument("--pool-ckpts", nargs="*", default=[], help="Optional extra checkpoints for confirm mixed_pool arena")
    ap.add_argument("--opponent-calibration", default="", help="Optional calibrated opponent curves JSON for mixed_pool")
    ap.add_argument("--games", type=int, default=None,
                    help="Games / seed pairs (defaults: 32 ad-hoc, 64 screen, 256 confirm)")
    ap.add_argument("--seed", type=int, default=900_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-loop-steps", type=int, default=DEFAULT_MAX_LOOP_STEPS,
                    help="Deterministic safety cap on env steps per batch to prevent tail-game hangs")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()
    if (args.paired_pressure or args.coach_recruit_mask or args.stage) and not args.baseline:
        ap.error("Paired comparison and --stage gate options require --baseline")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    cand, payload = load_checkpoint(args.ckpt, device=device, strict_contract=True)
    res: dict = {
        "engine_version": taverngym.game_version(),
        "engine_source_hash": taverngym.build_info()["source_hash"],
        "checkpoint": args.ckpt,
        "checkpoint_sha256": _sha256(args.ckpt),
        "iteration": payload.get("iteration"),
        "params": cand.count_parameters(),
    }

    if args.stage:
        base, base_payload = load_checkpoint(args.baseline, device=device, strict_contract=True)
        pool_models = [load_checkpoint(p, device=device, strict_contract=True)[0] for p in args.pool_ckpts]
        opponent_tiers = load_opponent_calibration(args.opponent_calibration or None)
        res["baseline"] = args.baseline
        res["baseline_sha256"] = _sha256(args.baseline)
        res["baseline_iteration"] = base_payload.get("iteration")
        if args.pool_ckpts:
            res["pool_ckpts"] = [{"path": p, "sha256": _sha256(p)} for p in args.pool_ckpts]
        if args.opponent_calibration:
            res["opponent_calibration"] = args.opponent_calibration
        res["gate"] = evaluate_gate(
            cand,
            base,
            stage=args.stage,
            n_games=args.games,
            threads=args.threads,
            coach_recruit_mask=not args.allow_board_moves,
            pool_models=pool_models,
            opponent_tiers=opponent_tiers,
            max_loop_steps=args.max_loop_steps,
        )
    else:
        n_games = 32 if args.games is None else args.games
        res["vs_bots"] = evaluate_vs_bots(
            cand, n_games=n_games, seed=args.seed, threads=args.threads, max_loop_steps=args.max_loop_steps
        )
        if args.heldout_pressure:
            res["heldout_pressure"] = evaluate_vs_pressure(
                cand, n_games=n_games, seed=args.seed + 75_000, threads=args.threads, max_loop_steps=args.max_loop_steps
            )
        if args.baseline:
            base, base_payload = load_checkpoint(args.baseline, device=device, strict_contract=True)
            res["baseline"] = args.baseline
            res["baseline_sha256"] = _sha256(args.baseline)
            res["baseline_iteration"] = base_payload.get("iteration")
            res["head_to_head"] = evaluate_head_to_head(
                cand, base, n_games=n_games, seed=args.seed + 50_000, threads=args.threads,
                heldout_pressure=args.paired_pressure,
                coach_recruit_mask=args.coach_recruit_mask,
                max_loop_steps=args.max_loop_steps,
            )

    text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
