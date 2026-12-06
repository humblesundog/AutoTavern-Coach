"""Training and model presets (v3): 18M full Entity Transformer primary for Colab L4 & local RTX 4060."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

PresetName = Literal["smoke", "rtx4060_18m", "rtx4060_recovery", "colab_l4_18m", "cloud_a100_18m"]


@dataclass
class ModelConfig:
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1280  # SwiGLU hidden dim -> ~18.0M total params at d=384, L=8
    card_id_dim: int = 128
    text_emb_dim: int = 128
    dropout: float = 0.0
    use_text_emb: bool = True
    opponent_slot_encoding: bool = False


@dataclass
class PPOConfig:
    # Environment rollout settings (Mixed 6-RL + 2-Bot PFSP league)
    n_games: int = 32
    threads: int = 6
    controlled_seats: int = 6
    rollout_steps: int = 256
    complete_episode_batches: bool = False
    pressure_opponents: bool = False
    anchor_opponent: bool = False
    turn_action_caps: tuple[int, ...] = (15, 20, 25, 30, 40, 50, 60, 75, 90)
    freeze_presses_per_turn: int = 2
    loop_penalty: float = 0.01
    gamma: float = 0.995
    gae_lambda: float = 0.95

    # Optimization
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    ppo_epochs: int = 3
    minibatch_size: int = 512
    grad_accum_steps: int = 2  # Effective batch = minibatch_size * grad_accum_steps
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    placement_coef: float = 0.2
    ent_coef: float = 0.002
    kl_anchor_coef: float = 0.0
    target_kl: float = 0.0  # Early-stop PPO update epochs if > 0 and approx KL exceeds limit
    use_bf16: bool = True
    store_obs_fp16: bool = True
    torch_compile: bool = False

    # Option A: PFSP self-play league anchored by native Rust scripted bots
    league_enabled: bool = True
    learner_seats: int = 3
    bot_seat_prob: float = 0.25
    pfsp_power: float = 2.0
    snapshot_interval: int = 10
    max_pool_size: int = 16
    opponent_library_path: str = ""  # Optional Power.log opponent library JSONL

    # Checkpointing, auto-resume & evaluation
    total_iterations: int = 300
    eval_interval: int = 20
    eval_games: int = 64
    save_interval: int = 10
    seed: int = 42
    run_dir: str = "runs/default"


@dataclass
class TrainConfig:
    preset: PresetName = "colab_l4_18m"
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    text_encoder: str = "hash"  # "hash" (offline) | "BAAI/bge-small-en-v1.5"
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        return cls(
            preset=data.get("preset", "colab_l4_18m"),
            model=ModelConfig(**data.get("model", {})),
            ppo=PPOConfig(**data.get("ppo", {})),
            device=data.get("device", "auto"),
            text_encoder=data.get("text_encoder", "hash"),
            notes=data.get("notes", ""),
        )


PRESETS: dict[PresetName, TrainConfig] = {
    "smoke": TrainConfig(
        preset="smoke",
        model=ModelConfig(
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            card_id_dim=32,
            text_emb_dim=64,
        ),
        ppo=PPOConfig(
            n_games=4,
            threads=2,
            controlled_seats=6,
            learner_seats=3,
            rollout_steps=24,
            ppo_epochs=2,
            minibatch_size=64,
            grad_accum_steps=1,
            use_bf16=False,
            store_obs_fp16=True,
            total_iterations=3,
            eval_interval=2,
            eval_games=2,
            save_interval=2,
            snapshot_interval=2,
            run_dir="runs/smoke",
        ),
        device="auto",
        text_encoder="hash",
        notes="Fast CPU/GPU smoke preset (~0.3M params) to verify PFSP PPO, Gate G2, ONNX export & resume.",
    ),
    "rtx4060_18m": TrainConfig(
        preset="rtx4060_18m",
        model=ModelConfig(
            d_model=384,
            n_layers=8,
            n_heads=8,
            d_ff=1280,
            card_id_dim=128,
            text_emb_dim=128,
        ),
        ppo=PPOConfig(
            n_games=32,
            threads=6,
            controlled_seats=6,
            learner_seats=3,
            rollout_steps=256,
            lr=1.5e-4,
            min_lr=1.5e-5,
            ppo_epochs=2,
            minibatch_size=256,
            grad_accum_steps=8,  # Effective minibatch 2048 within ~3.0GB VRAM
            target_kl=0.05,
            use_bf16=True,
            store_obs_fp16=True,
            total_iterations=1000,
            eval_interval=20,
            eval_games=16,
            save_interval=10,
            snapshot_interval=10,
            run_dir="runs/rtx4060_18m",
        ),
        device="auto",
        text_encoder="hash",
        notes="Full 18M Entity Transformer adapted for local RTX 4060 (8GB VRAM, ~3.5GB peak) + 8-core / 16GB RAM.",
    ),
    "rtx4060_recovery": TrainConfig(
        preset="rtx4060_recovery",
        ppo=PPOConfig(
            n_games=8,
            threads=4,
            controlled_seats=3,
            learner_seats=1,
            rollout_steps=2048,
            complete_episode_batches=True,
            lr=3e-5,
            min_lr=1e-5,
            ppo_epochs=2,
            minibatch_size=128,
            grad_accum_steps=8,
            target_kl=0.05,
            eval_games=64,
            save_interval=20,
            max_pool_size=4,
            run_dir="runs/rtx4060_recovery",
        ),
        device="cuda",
        notes="Complete-episode paired-experiment baseline on RTX 4060.",
    ),
    "colab_l4_18m": TrainConfig(
        preset="colab_l4_18m",
        model=ModelConfig(
            d_model=384,
            n_layers=8,
            n_heads=8,
            d_ff=1280,
            card_id_dim=128,
            text_emb_dim=128,
        ),
        ppo=PPOConfig(
            n_games=96,
            threads=10,
            controlled_seats=6,
            learner_seats=3,
            rollout_steps=512,
            lr=1.5e-4,
            min_lr=1.5e-5,
            ppo_epochs=2,
            minibatch_size=1024,
            grad_accum_steps=4,  # Effective batch 4096 while keeping L4 peak VRAM ~11 GB (50%)
            target_kl=0.05,
            use_bf16=True,
            store_obs_fp16=True,
            torch_compile=True,
            total_iterations=500,
            eval_interval=25,
            eval_games=32,
            save_interval=10,
            snapshot_interval=10,
            run_dir="runs/colab_l4_18m",
        ),
        device="cuda",
        text_encoder="hash",
        notes="Primary training preset: full 18M model on Google AI Pro Colab L4 (24GB VRAM, 12 CPU cores, 52GB RAM).",
    ),
    "cloud_a100_18m": TrainConfig(
        preset="cloud_a100_18m",
        model=ModelConfig(
            d_model=384,
            n_layers=8,
            n_heads=8,
            d_ff=1280,
            card_id_dim=128,
            text_emb_dim=384,
        ),
        ppo=PPOConfig(
            n_games=256,
            threads=24,
            controlled_seats=6,
            learner_seats=3,
            rollout_steps=512,
            ppo_epochs=4,
            minibatch_size=4096,
            grad_accum_steps=1,
            use_bf16=True,
            store_obs_fp16=True,
            torch_compile=True,
            total_iterations=1000,
            eval_interval=25,
            eval_games=256,
            save_interval=10,
            snapshot_interval=15,
            run_dir="runs/cloud_a100_18m",
        ),
        device="cuda",
        text_encoder="BAAI/bge-small-en-v1.5",
        notes="High-throughput 18M paper-scale training on A100/H100 cloud instances.",
    ),
}


def get_preset(name: PresetName) -> TrainConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")
    cfg = PRESETS[name]
    return TrainConfig(
        preset=cfg.preset,
        model=ModelConfig(**asdict(cfg.model)),
        ppo=PPOConfig(**asdict(cfg.ppo)),
        device=cfg.device,
        text_encoder=cfg.text_encoder,
        notes=cfg.notes,
    )
