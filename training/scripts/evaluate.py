"""Unseen-seed arena evaluation CLI (Gate G3/G4)."""

from __future__ import annotations

import argparse
import json

import torch

from training.eval.arena import evaluate_head_to_head, evaluate_vs_bots
from training.models.checkpoint import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate AutoTavern checkpoints on unseen seeds")
    ap.add_argument("--ckpt", required=True, help="Candidate checkpoint path")
    ap.add_argument("--baseline", default="", help="Optional baseline checkpoint for head-to-head Gate G3/G4")
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--seed", type=int, default=900_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    cand, payload = load_checkpoint(args.ckpt, device=device, strict_contract=True)
    res: dict = {
        "checkpoint": args.ckpt,
        "iteration": payload.get("iteration"),
        "params": cand.count_parameters(),
        "vs_bots": evaluate_vs_bots(cand, n_games=args.games, seed=args.seed, threads=args.threads),
    }
    if args.baseline:
        base, _ = load_checkpoint(args.baseline, device=device, strict_contract=True)
        res["head_to_head"] = evaluate_head_to_head(
            cand, base, n_games=args.games, seed=args.seed + 50_000, threads=args.threads
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
