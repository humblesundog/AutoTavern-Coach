"""Option A PFSP (Prioritized Fictitious Self-Play) league pool + optional Power.log opponent library."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models.entity_transformer import EntityTransformer


@dataclass
class LeagueSnapshot:
    snap_id: str
    iteration: int
    state_dict: dict[str, torch.Tensor]
    games_played: int = 0
    learner_wins: float = 0.0  # EMA of learner's winrate vs this snapshot

    @property
    def learner_winrate(self) -> float:
        if self.games_played == 0:
            return 0.5
        return float(np.clip(self.learner_wins / self.games_played, 0.05, 0.95))


class PFSPPool:
    """Maintains historical learner snapshots on CPU and serves prioritized opponents for 8-seat self-play."""

    def __init__(self, max_size: int = 16, pfsp_power: float = 2.0, seed: int = 0):
        self.max_size = max_size
        self.pfsp_power = pfsp_power
        self.rng = np.random.default_rng(seed)
        self.snapshots: list[LeagueSnapshot] = []
        self._active_id: str | None = None
        self._opponent_model: EntityTransformer | None = None

    def add_snapshot(self, model: EntityTransformer, iteration: int) -> str:
        snap_id = f"iter_{iteration:05d}"
        cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.snapshots.append(LeagueSnapshot(snap_id=snap_id, iteration=iteration, state_dict=cpu_state))
        if len(self.snapshots) > self.max_size:
            # Keep the oldest anchor (idx 0) and drop the weakest/oldest mid entry
            self.snapshots.pop(1)
        return snap_id

    def sample_opponent(
        self, template_model: EntityTransformer, device: torch.device
    ) -> tuple[EntityTransformer, str]:
        """Select a historical snapshot via PFSP weighting: harder opponents get sampled more often."""
        if not self.snapshots:
            return template_model, "self_latest"

        weights = np.array(
            [(1.0 - s.learner_winrate) ** self.pfsp_power + 0.05 for s in self.snapshots],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        idx = int(self.rng.choice(len(self.snapshots), p=probs))
        snap = self.snapshots[idx]

        if self._opponent_model is None:
            self._opponent_model = copy.deepcopy(template_model).to(device)
            self._opponent_model.eval()
            for p in self._opponent_model.parameters():
                p.requires_grad_(False)

        if self._active_id != snap.snap_id:
            self._opponent_model.load_state_dict(snap.state_dict, strict=True)
            self._opponent_model.eval()
            self._active_id = snap.snap_id
        return self._opponent_model, snap.snap_id

    def record_result(self, snap_id: str, learner_avg_place: float, opponent_avg_place: float) -> None:
        for s in self.snapshots:
            if s.snap_id == snap_id:
                s.games_played += 1
                win = 1.0 if learner_avg_place < opponent_avg_place else (0.5 if learner_avg_place == opponent_avg_place else 0.0)
                s.learner_wins += win
                break

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.bit_generator.state,
            "snapshots": [vars(s).copy() for s in self.snapshots],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rng.bit_generator.state = state["rng"]
        self.snapshots = [LeagueSnapshot(**row) for row in state["snapshots"]]
        self._active_id = None

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "snap_id": s.snap_id,
                "iteration": s.iteration,
                "games_played": s.games_played,
                "learner_winrate": round(s.learner_winrate, 3),
            }
            for s in self.snapshots
        ]


class OpponentLibraryAdapter:
    """Optional adapter for real Battlegrounds opponent boards collected from Power.log."""

    def __init__(
        self, jsonl_path: str | Path | None = None, *,
        require_combat_observation: bool = False, patch_version: str | None = None,
    ):
        self.by_turn: dict[int, list[dict]] = {}
        self.total_entries = 0
        self.require_combat_observation = require_combat_observation
        self.patch_version = patch_version
        if jsonl_path and Path(jsonl_path).is_file():
            self.load(jsonl_path)

    def load(self, jsonl_path: str | Path) -> int:
        self.by_turn.clear()
        self.total_entries = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if self.patch_version is not None and rec.get("patch_version") != self.patch_version:
                    continue
                t = int(rec.get("turn", 1))
                if self.require_combat_observation and (
                    rec.get("observation_source") != "combat_log"
                    or rec.get("observed_turn") != t or rec.get("snapshot_turn") != t
                    or not rec.get("player_id")
                ):
                    continue
                self.by_turn.setdefault(t, []).append(rec)
                self.total_entries += 1
        return self.total_entries

    def sample_board(self, turn: int, rng: np.random.Generator, *, exact_turn: bool = False) -> dict | None:
        bucket = self.by_turn.get(turn)
        if not bucket:
            # Fall back to closest available turn
            if exact_turn or not self.by_turn:
                return None
            closest = min(self.by_turn.keys(), key=lambda k: abs(k - turn))
            bucket = self.by_turn[closest]
        return bucket[int(rng.integers(0, len(bucket)))]
