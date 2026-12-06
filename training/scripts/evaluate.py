"""Unseen-seed arena evaluation CLI (Gate G3/G4)."""

from __future__ import annotations

import argparse
import json

import torch

from training.eval.arena import evaluate_head_to_head, evaluate_vs_bots, evaluate_vs_pressure
from training.models.checkpoint import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate AutoTavern checkpoints on unseen seeds")
    ap.add_argument("--ckpt", required=True, help="Candidate checkpoint path")
    ap.add_argument("--heldout-pressure", action="store_true", help="Include two unseen scaling opponents")
    ap.add_argument("--paired-pressure", action="store_true", help="Run the paired comparison in mixed scaling lobbies")
    ap.add_argument("--coach-recruit-mask", action="store_true",
                    help="Mask board moves in the paired comparison to measure the recruit policy")
    ap.add_argument("--baseline", default="", help="Optional baseline checkpoint for head-to-head Gate G3/G4")
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--seed", type=int, default=900_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()
    if (args.paired_pressure or args.coach_recruit_mask) and not args.baseline:
        ap.error("Paired comparison options require --baseline")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    cand, payload = load_checkpoint(args.ckpt, device=device, strict_contract=True)
    res: dict = {
        "checkpoint": args.ckpt,
        "iteration": payload.get("iteration"),
        "params": cand.count_parameters(),
        "vs_bots": evaluate_vs_bots(cand, n_games=args.games, seed=args.seed, threads=args.threads),
    }
    if args.heldout_pressure:
        res["heldout_pressure"] = evaluate_vs_pressure(cand, n_games=args.games, seed=args.seed + 75_000, threads=args.threads)
    if args.baseline:
        base, _ = load_checkpoint(args.baseline, device=device, strict_contract=True)
        res["head_to_head"] = evaluate_head_to_head(
            cand, base, n_games=args.games, seed=args.seed + 50_000, threads=args.threads,
            heldout_pressure=args.paired_pressure,
            coach_recruit_mask=args.coach_recruit_mask,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
