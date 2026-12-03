"""CLI for Behavior Cloning (BC) warm-start from TavernGym's scripted Rust bot."""

from __future__ import annotations

import argparse
import json

from training.config import PRESETS, get_preset
from training.rl.bc_warmstart import run_bc_warmstart


def main() -> None:
    ap = argparse.ArgumentParser(description="BC warm-start AutoTavern model from scripted bot")
    ap.add_argument("--preset", default="rtx4060_18m", choices=list(PRESETS.keys()))
    ap.add_argument("--init-ckpt", default="", help="Optional aligned base checkpoint to initialize from")
    ap.add_argument("--out", default="runs/s15_37_2_18m/checkpoints/latest.pt")
    ap.add_argument("--card-cache", default="data/card_features.pt")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--record-seats", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--eval-games", type=int, default=16)
    ap.add_argument("--export-onnx", default="")
    args = ap.parse_args()

    cfg = get_preset(args.preset)
    report = run_bc_warmstart(
        cfg,
        out_ckpt=args.out,
        init_ckpt=args.init_ckpt or None,
        card_cache_path=args.card_cache,
        n_games=args.games,
        record_seats=args.record_seats,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        threads=args.threads or None,
        eval_games=args.eval_games,
        export_onnx=args.export_onnx or None,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
