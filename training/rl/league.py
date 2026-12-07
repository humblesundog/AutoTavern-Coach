"""Option A PFSP (Prioritized Fictitious Self-Play) league pool + optional Power.log opponent library."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models.checkpoint import load_checkpoint
from training.models.entity_transformer import EntityTransformer


def file_sha256(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest for a checkpoint file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 fingerprint over CPU model weights."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        # View raw bytes safely for all dtypes/shapes including 0-D scalars and bfloat16
        if tensor.numel() > 0:
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            digest.update(raw)
    return digest.hexdigest()


@dataclass
class LeagueSnapshot:
    snap_id: str
    iteration: int
    state_dict: dict[str, torch.Tensor]
    games_played: int = 0
    learner_wins: float = 0.0  # Cumulative wins of learner vs this snapshot
    sha256: str = ""
    pinned: bool = False  # Pinned external seed opponents are never evicted by rolling self-play

    @property
    def learner_winrate(self) -> float:
        if self.games_played == 0:
            return 0.5
        return float(np.clip(self.learner_wins / self.games_played, 0.05, 0.95))


class PFSPPool:
    """Maintains historical learner snapshots and pinned external seeds on CPU for 8-seat PFSP self-play."""

    def __init__(self, max_size: int = 16, pfsp_power: float = 2.0, seed: int = 0):
        self.max_size = max_size
        self.pfsp_power = pfsp_power
        self.rng = np.random.default_rng(seed)
        self.snapshots: list[LeagueSnapshot] = []
        self._active_ids: list[tuple[str, str] | None] = []
        self._opponent_models: list[EntityTransformer] = []

    def add_snapshot(
        self,
        model: EntityTransformer,
        iteration: int,
        *,
        snap_id: str | None = None,
        sha256: str = "",
        pinned: bool = False,
    ) -> str:
        cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        digest = sha256 or state_dict_sha256(cpu_state)
        if pinned:
            for existing in self.snapshots:
                if existing.sha256 and existing.sha256 == digest:
                    return existing.snap_id
        sid = snap_id or f"iter_{iteration:05d}"
        existing_ids = {s.snap_id for s in self.snapshots}
        if sid in existing_ids:
            sid = f"{sid}_{digest[:8]}"
        self.snapshots.append(
            LeagueSnapshot(
                snap_id=sid,
                iteration=iteration,
                state_dict=cpu_state,
                sha256=digest,
                pinned=pinned,
            )
        )
        n_pinned = sum(1 for s in self.snapshots if s.pinned)
        effective_max = max(self.max_size, n_pinned + 2) if n_pinned else max(1, self.max_size)
        while len(self.snapshots) > effective_max:
            unpinned = [i for i, s in enumerate(self.snapshots) if not s.pinned]
            if len(unpinned) > 1:
                # Keep the earliest self-play anchor (unpinned[0]) and all pinned external seeds
                self.snapshots.pop(unpinned[1])
            elif unpinned:
                self.snapshots.pop(unpinned[0])
            else:
                break
        return sid

    def add_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        snap_id: str | None = None,
        pinned: bool = True,
        strict_contract: bool = True,
        expected_model_cfg: Any | None = None,
        expected_shapes: dict[str, tuple[int, ...]] | None = None,
    ) -> tuple[str, str]:
        """Load a Gate-G2-verified checkpoint into the PFSP pool as a pinned heterogeneous opponent."""
        path = Path(ckpt_path)
        digest = file_sha256(path)
        for existing in self.snapshots:
            if existing.sha256 and existing.sha256 == digest:
                return existing.snap_id, digest
        model, payload = load_checkpoint(path, device="cpu", strict_contract=strict_contract)
        if expected_model_cfg is not None:
            structural_fields = (
                "d_model",
                "n_layers",
                "n_heads",
                "d_ff",
                "card_id_dim",
                "text_emb_dim",
                "use_text_emb",
                "opponent_slot_encoding",
            )
            cfg_diffs = {
                f: (getattr(model.cfg, f, None), getattr(expected_model_cfg, f, None))
                for f in structural_fields
                if getattr(model.cfg, f, None) != getattr(expected_model_cfg, f, None)
            }
            if cfg_diffs:
                raise ValueError(f"Seed-pool checkpoint {path} ModelConfig mismatch with learner: {cfg_diffs}")
        if expected_shapes is not None:
            snap_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
            if snap_shapes != expected_shapes:
                missing = sorted(set(expected_shapes) - set(snap_shapes))
                extra = sorted(set(snap_shapes) - set(expected_shapes))
                shape_mismatches = {
                    k: (snap_shapes[k], expected_shapes[k])
                    for k in sorted(expected_shapes.keys() & snap_shapes.keys())
                    if snap_shapes[k] != expected_shapes[k]
                }
                raise ValueError(
                    f"Seed-pool checkpoint {path} architecture mismatch with learner model "
                    f"(missing={missing}, extra={extra}, shape_mismatches={shape_mismatches})"
                )
        sid = snap_id or f"seed_{path.stem}_{digest[:8]}"
        added_id = self.add_snapshot(
            model,
            int(payload.get("iteration", -1)),
            snap_id=sid,
            sha256=digest,
            pinned=pinned,
        )
        return added_id, digest

    def snapshot_digest(self, snap_id: str) -> str:
        for s in self.snapshots:
            if s.snap_id == snap_id:
                return s.sha256
        return ""

    def _pfsp_probs(self) -> np.ndarray:
        weights = np.array(
            [(1.0 - s.learner_winrate) ** self.pfsp_power + 0.05 for s in self.snapshots],
            dtype=np.float64,
        )
        return weights / weights.sum()

    def sample_opponents(
        self, template_model: EntityTransformer, device: torch.device, k: int = 1
    ) -> list[tuple[EntityTransformer, str]]:
        """Sample k PFSP opponents (distinct without replacement whenever pool size >= k)."""
        k = max(1, int(k))
        if not self.snapshots:
            return [(template_model, "self_latest")] * k

        n_snaps = len(self.snapshots)
        probs = self._pfsp_probs()
        if k == 1:
            indices = [int(self.rng.choice(n_snaps, p=probs))]
        elif n_snaps >= k:
            raw = self.rng.choice(n_snaps, size=k, replace=False, p=probs)
            indices = [int(x) for x in np.atleast_1d(raw)]
        else:
            base = [int(x) for x in np.atleast_1d(self.rng.choice(n_snaps, size=n_snaps, replace=False, p=probs))]
            extra = [int(x) for x in np.atleast_1d(self.rng.choice(n_snaps, size=k - n_snaps, replace=True, p=probs))]
            indices = base + extra
        while len(indices) < k:
            indices.append(indices[-1])

        while len(self._opponent_models) < k:
            opp = copy.deepcopy(template_model).to(device)
            opp.eval()
            for p in opp.parameters():
                p.requires_grad_(False)
            self._opponent_models.append(opp)
            self._active_ids.append(None)

        chosen: list[tuple[EntityTransformer, str]] = []
        for slot_idx, snap_idx in enumerate(indices[:k]):
            snap = self.snapshots[snap_idx]
            active_key = (snap.snap_id, snap.sha256)
            if self._active_ids[slot_idx] != active_key:
                self._opponent_models[slot_idx].load_state_dict(snap.state_dict, strict=True)
                self._opponent_models[slot_idx].eval()
                self._active_ids[slot_idx] = active_key
            chosen.append((self._opponent_models[slot_idx], snap.snap_id))
        return chosen

    def sample_opponent(
        self, template_model: EntityTransformer, device: torch.device
    ) -> tuple[EntityTransformer, str]:
        """Select a single historical snapshot via PFSP weighting: harder opponents get sampled more often."""
        return self.sample_opponents(template_model, device, k=1)[0]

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
        self._active_ids = [None] * len(self._opponent_models)

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "snap_id": s.snap_id,
                "iteration": s.iteration,
                "sha256": s.sha256[:12],
                "pinned": s.pinned,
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
