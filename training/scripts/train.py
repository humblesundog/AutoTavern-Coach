"""Main CLI for Option A 8-seat PFSP self-simulation PPO training."""

from __future__ import annotations

import argparse
import json

from training.config import PRESETS, get_preset
from training.rl.ppo_trainer import PPOTrainer


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AutoTavern Entity Transformer via 8-seat PFSP PPO")
    ap.add_argument("--preset", default="colab_l4_18m", choices=list(PRESETS.keys()))
    ap.add_argument("--run-dir", default="", help="Override checkpoint/metrics output directory")
    ap.add_argument("--iterations", type=int, default=0, help="Override total training iterations")
    ap.add_argument("--n-games", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="", choices=["", "auto", "cuda", "cpu"])
    ap.add_argument("--resume", default="auto", help="'auto', checkpoint path, or '' to start fresh")
    ap.add_argument("--kl-anchor", default="", help="Previous-stage checkpoint path for KL regularization")
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--card-cache", default="data/card_features.pt")
    ap.add_argument("--export-onnx", default="", help="Export final model to ONNX path after training")
    args = ap.parse_args()

    cfg = get_preset(args.preset)
    if args.run_dir:
        cfg.ppo.run_dir = args.run_dir
    if args.iterations > 0:
        cfg.ppo.total_iterations = args.iterations
    if args.n_games > 0:
        cfg.ppo.n_games = args.n_games
    if args.threads > 0:
        cfg.ppo.threads = args.threads
    if args.device:
        cfg.device = args.device
    if args.kl_coef > 0:
        cfg.ppo.kl_anchor_coef = args.kl_coef

    def _log(rec: dict) -> None:
        ev_str = (
            f" eval_place={rec['eval_avg_place']}({rec['eval_top4_rate']})"
            if "eval_avg_place" in rec
            else ""
        )
        print(
            f"[iter {rec['iteration']:04d}] steps={rec['total_steps']:,} "
            f"sps={rec['steps_per_sec']} pg={rec['pg_loss']:.4f} vf={rec['vf_loss']:.4f} "
            f"pl={rec['placement_loss']:.4f} ent={rec['entropy']:.3f} kl={rec['approx_kl']:.4f} "
            f"loop={rec.get('loop_frac', 0.0):.3f} avg_place={rec['train_avg_place']}{ev_str} "
            f"opp={rec['opponent_id']}",
            flush=True,
        )

    trainer = PPOTrainer(
        cfg,
        card_cache_path=args.card_cache,
        kl_anchor_ckpt=args.kl_anchor or None,
        on_metric=_log,
    )
    print(
        f"Initialized preset={cfg.preset} params={trainer.model.count_parameters():,} "
        f"device={trainer.device} bf16={trainer.use_bf16} run_dir={trainer.run_dir}",
        flush=True,
    )
    summary = trainer.train(resume=args.resume or None)
    if args.export_onnx:
        onnx_path = trainer.model.export_onnx(args.export_onnx)
        summary["onnx_path"] = str(onnx_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
