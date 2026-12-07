"""Main CLI for Option A 8-seat PFSP self-simulation PPO training."""

from __future__ import annotations

import argparse
import json

from training.config import PRESETS, get_preset
from training.models.checkpoint import load_checkpoint
from training.rl.ppo_trainer import PPOTrainer


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AutoTavern Entity Transformer via 8-seat PFSP PPO")
    ap.add_argument("--preset", default="colab_l4_18m", choices=list(PRESETS.keys()))
    ap.add_argument("--run-dir", default="", help="Override checkpoint/metrics output directory")
    ap.add_argument("--iterations", type=int, default=0, help="Override total training iterations")
    ap.add_argument("--max-steps", type=int, help="Stop after this many learner decisions, at a batch boundary")
    ap.add_argument("--target-batch-steps", type=int, default=0, help="Accumulate complete cohorts up to this many decisions per PPO update")
    ap.add_argument("--undiscounted-episode-returns", action="store_true",
                    help="Use complete terminal returns for advantage and value targets")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--pressure-opponents", action="store_true")
    ap.add_argument("--anchor-opponent", action="store_true",
                    help="Use one frozen KL anchor and tempo-style pressure for remaining opponent seats")
    ap.add_argument("--opponent-mix", default="", choices=["", "default", "mixed_strong"],
                    help="Override opponent seat mix ('mixed_strong' uses anchor + PFSP + calibrated curve bots)")
    ap.add_argument("--opponent-calibration", default="",
                    help="Calibrated opponent tier-curve JSON built from high-MMR train-split video & logs")
    ap.add_argument("--seed-pool", action="append", default=[],
                    help="Repeatable external checkpoint path to pin into the PFSP opponent pool")
    ap.add_argument("--opponent-slots", action="store_true", help="Learn the order of observed opponent boards")
    ap.add_argument("--init", default="", help="Load only model weights into a new run")
    ap.add_argument("--n-games", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="", choices=["", "auto", "cuda", "cpu"])
    ap.add_argument("--resume", default="auto", help="'auto', checkpoint path, or '' to start fresh")
    ap.add_argument("--kl-anchor", default="", help="Previous-stage checkpoint path for KL regularization")
    ap.add_argument("--kl-coef", type=float, default=-1.0)
    ap.add_argument("--kl-anchor-steps", type=int, default=-1,
                    help="Release KL anchor to 0.0 once cumulative steps reach this threshold (0 = never release)")
    ap.add_argument("--card-cache", default="data/card_features.pt")
    ap.add_argument("--export-onnx", default="", help="Export final model to ONNX path after training")
    args = ap.parse_args()

    if args.init and args.resume not in ("", "auto"):
        ap.error("--init cannot be combined with an explicit resume checkpoint")
    if args.max_steps is not None and args.max_steps <= 0:
        ap.error("--max-steps must be positive")
    if args.anchor_opponent and not (args.pressure_opponents and args.kl_anchor and args.kl_coef > 0):
        ap.error("--anchor-opponent requires pressure opponents and a positive KL anchor")
    cfg = get_preset(args.preset)
    if args.target_batch_steps > 0:
        cfg.ppo.target_batch_steps = args.target_batch_steps
    if args.undiscounted_episode_returns:
        if not cfg.ppo.complete_episode_batches:
            ap.error("--undiscounted-episode-returns requires a complete-episode preset")
        cfg.ppo.gamma = 1.0
        cfg.ppo.gae_lambda = 1.0
    if args.opponent_slots:
        cfg.model.opponent_slot_encoding = True
    if args.pressure_opponents:
        cfg.ppo.pressure_opponents = True
    if args.opponent_mix:
        cfg.ppo.opponent_mix = args.opponent_mix
    if args.opponent_calibration:
        cfg.ppo.opponent_calibration_path = args.opponent_calibration
    if args.seed_pool:
        cfg.ppo.seed_pool = list(args.seed_pool)
    cfg.ppo.anchor_opponent = args.anchor_opponent
    if args.seed is not None:
        cfg.ppo.seed = args.seed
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
    if args.kl_coef >= 0:
        cfg.ppo.kl_anchor_coef = args.kl_coef
    if args.kl_anchor_steps >= 0:
        cfg.ppo.kl_anchor_steps = args.kl_anchor_steps

    def _log(rec: dict) -> None:
        ev_str = (
            f" eval_place={rec['eval_avg_place']}({rec['eval_top4_rate']})"
            if "eval_avg_place" in rec
            else ""
        )
        print(
            f"[iter {rec['iteration']:04d}] steps={rec['total_steps']:,} "
            f"cohorts={rec.get('cohorts_collected', 1)} sps={rec['steps_per_sec']} "
            f"pg={rec['pg_loss']:.4f} vf={rec['vf_loss']:.4f} pl={rec['placement_loss']:.4f} "
            f"ent={rec['entropy']:.3f} kl={rec['approx_kl']:.4f} akl={rec.get('anchor_kl', 0.0):.4f} "
            f"klc={rec.get('effective_kl_coef', 0.0):.3f} loop={rec.get('loop_frac', 0.0):.3f} "
            f"avg_place={rec['train_avg_place']}{ev_str} opp={rec['opponent_id']}",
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
        f"device={trainer.device} bf16={trainer.use_bf16} gamma={cfg.ppo.gamma} "
        f"gae_lambda={cfg.ppo.gae_lambda} run_dir={trainer.run_dir}",
        flush=True,
    )
    if args.init:
        if trainer.metrics_path.exists() or (trainer.ckpt_dir / "latest.pt").exists():
            ap.error("--init requires a new run directory")
        initial_model, _ = load_checkpoint(args.init, device="cpu")
        new_slot_encoding = cfg.model.opponent_slot_encoding and not initial_model.cfg.opponent_slot_encoding
        incompatible = trainer.model.load_state_dict(initial_model.state_dict(), strict=not new_slot_encoding)
        if new_slot_encoding and (incompatible.missing_keys != ["opp_board_pos"] or incompatible.unexpected_keys):
            raise RuntimeError("Unexpected architecture difference during opponent-slot initialization")
        del initial_model
    summary = trainer.train(
        resume=None if args.init else args.resume or None,
        max_steps=args.max_steps,
    )
    if args.export_onnx:
        onnx_path = trainer.model.export_onnx(args.export_onnx)
        summary["onnx_path"] = str(onnx_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
