"""Option A self-simulation RL engine: async multi-seat RolloutBuffer, PFSP League, PPO Trainer, and Policy Distillation."""

from .league import OpponentLibraryAdapter, PFSPPool
from .ppo_trainer import PPOTrainer
from .rollout_buffer import AsyncSlotRolloutBuffer

__all__ = ["AsyncSlotRolloutBuffer", "PFSPPool", "OpponentLibraryAdapter", "PPOTrainer"]
