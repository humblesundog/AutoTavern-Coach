"""Memory-efficient rollout buffer for TavernGym BatchEnv's asynchronous multi-seat turns.

Key invariant of TavernGym BatchEnv:
- A controlled slot may act (`ready=True`), then wait (`ready=False`) while other seats act,
  and receive its terminal `(reward, done=True, placement)` on a later step.
- This buffer maintains per-slot episode trajectories, stores obs floats in float16 to keep
  16GB-RAM machines safe, and computes exact per-episode GAE + terminal placement targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class FlatBatch:
    features: torch.Tensor  # [N, OBS_FLOATS] float16 or float32
    cards: torch.Tensor  # [N, OBS_CARDS] int32
    action_mask: torch.Tensor  # [N, N_ACTIONS] bool
    actions: torch.Tensor  # [N] int64
    old_log_probs: torch.Tensor  # [N] float32
    old_values: torch.Tensor  # [N] float32
    returns: torch.Tensor  # [N] float32
    advantages: torch.Tensor  # [N] float32
    placements: torch.Tensor  # [N] int64 (0..7 for 1st..8th, -1 if episode incomplete)


class AsyncSlotRolloutBuffer:
    def __init__(self, n_slots: int, gamma: float = 0.995, gae_lambda: float = 0.95, store_fp16: bool = True):
        self.n_slots = n_slots
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.feat_dtype = np.float16 if store_fp16 else np.float32
        self._open: list[list[dict]] = [[] for _ in range(n_slots)]
        self._ready_chunks: list[dict] = []
        self.completed_placements: list[int] = []
        self.completed_rewards: list[float] = []
        self.n_transitions = 0
        self.orphan_terminals = 0
        self.truncated_episodes = 0

    def reset_batch(self) -> None:
        self._ready_chunks.clear()
        self.completed_placements.clear()
        self.completed_rewards.clear()
        self.n_transitions = 0
        self.orphan_terminals = 0
        self.truncated_episodes = 0

    def add_step(
        self,
        slot_indices: np.ndarray,
        features: np.ndarray,
        cards: np.ndarray,
        action_mask: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Record decisions for slots that were ready on this step."""
        if self.feat_dtype == np.float16:
            f_clean = np.clip(
                np.nan_to_num(features, nan=0.0, posinf=60000.0, neginf=-60000.0),
                -60000.0,
                60000.0,
            )
        else:
            f_clean = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        f_cast = f_clean.astype(self.feat_dtype, copy=False)
        for idx, s in enumerate(slot_indices):
            self._open[int(s)].append(
                {
                    "f": f_cast[idx].copy(),
                    "c": cards[idx].astype(np.int32, copy=True),
                    "m": action_mask[idx].astype(np.bool_, copy=True),
                    "a": int(actions[idx]),
                    "lp": float(log_probs[idx]),
                    "v": float(values[idx]),
                    "r": 0.0,
                }
            )
            self.n_transitions += 1

    def apply_outcomes(
        self,
        slot_mask: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        placements: np.ndarray,
        *,
        require_placement: bool = False,
    ) -> None:
        """Apply step rewards and flush completed trajectories with exact terminal placement labels."""
        for s in np.flatnonzero(slot_mask):
            s_int = int(s)
            traj = self._open[s_int]
            r = float(rewards[s_int])
            if traj and r != 0.0:
                traj[-1]["r"] += r
            if dones[s_int]:
                pl = int(placements[s_int])
                valid_placement = 1 <= pl <= 8
                if not valid_placement:
                    self.truncated_episodes += 1
                if not traj and valid_placement:
                    self.orphan_terminals += 1
                if traj and (valid_placement or not require_placement):
                    self._flush_trajectory(traj, bootstrap_value=0.0, placement=pl)
                self._open[s_int] = []
                if valid_placement:
                    self.completed_placements.append(pl)
                    self.completed_rewards.append(r)

    def _flush_trajectory(self, traj: list[dict], bootstrap_value: float, placement: int) -> None:
        T = len(traj)
        if T == 0:
            return
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_v = bootstrap_value if t == T - 1 else traj[t + 1]["v"]
            delta = traj[t]["r"] + self.gamma * next_v - traj[t]["v"]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            adv[t] = last_gae
        vals = np.array([step["v"] for step in traj], dtype=np.float32)
        rets = adv + vals
        pl_idx = placement - 1 if 1 <= placement <= 8 else -1
        self._ready_chunks.append(
            {
                "f": np.stack([step["f"] for step in traj], axis=0),
                "c": np.stack([step["c"] for step in traj], axis=0),
                "m": np.stack([step["m"] for step in traj], axis=0),
                "a": np.array([step["a"] for step in traj], dtype=np.int64),
                "lp": np.array([step["lp"] for step in traj], dtype=np.float32),
                "v": vals,
                "ret": rets,
                "adv": adv,
                "pl": np.full(T, pl_idx, dtype=np.int64),
            }
        )

    def build_batch(self, bootstrap_values: dict[int, float] | None = None) -> FlatBatch | None:
        """Flush all open partial trajectories with bootstrap values and return a FlatBatch."""
        bvals = bootstrap_values or {}
        for s in range(self.n_slots):
            if self._open[s]:
                self._flush_trajectory(self._open[s], bootstrap_value=bvals.get(s, 0.0), placement=0)
                self._open[s] = []
        if not self._ready_chunks:
            return None

        f = np.concatenate([c["f"] for c in self._ready_chunks], axis=0)
        c = np.concatenate([c["c"] for c in self._ready_chunks], axis=0)
        m = np.concatenate([c["m"] for c in self._ready_chunks], axis=0)
        a = np.concatenate([c["a"] for c in self._ready_chunks], axis=0)
        lp = np.concatenate([c["lp"] for c in self._ready_chunks], axis=0)
        v = np.concatenate([c["v"] for c in self._ready_chunks], axis=0)
        ret = np.concatenate([c["ret"] for c in self._ready_chunks], axis=0)
        adv = np.concatenate([c["adv"] for c in self._ready_chunks], axis=0)
        pl = np.concatenate([c["pl"] for c in self._ready_chunks], axis=0)

        # Normalize advantages safely
        if adv.size > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        return FlatBatch(
            features=torch.from_numpy(f),
            cards=torch.from_numpy(c),
            action_mask=torch.from_numpy(m),
            actions=torch.from_numpy(a),
            old_log_probs=torch.from_numpy(lp),
            old_values=torch.from_numpy(v),
            returns=torch.from_numpy(ret),
            advantages=torch.from_numpy(adv),
            placements=torch.from_numpy(pl),
        )
