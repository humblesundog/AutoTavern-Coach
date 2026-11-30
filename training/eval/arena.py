"""Unseen-seed arena evaluation implementing AutoTavern Gates G3/G4."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from taverngym import BatchEnv
from training.models.entity_transformer import EntityTransformer


DEFAULT_ACTION_CAPS = [15, 20, 25, 30, 40, 50, 60, 75, 90]


@torch.no_grad()
def evaluate_vs_bots(
    model: EntityTransformer,
    n_games: int = 32,
    seed: int = 900_000,
    threads: int = 4,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Evaluate seat 0 (model) against 7 scripted bots on unseen fixed seeds."""
    model.eval()
    device = next(model.parameters()).device
    env = BatchEnv(
        n_games=n_games,
        seed=seed,
        controlled=(0,),
        config={"turn_action_caps": DEFAULT_ACTION_CAPS},
        threads=threads,
    )
    placements: list[int] = []
    done_once = np.zeros(n_games, dtype=bool)
    t0 = time.perf_counter()

    obs = env.observe()
    while not done_once.all():
        ready = obs["ready"]
        actions = np.zeros(env.n_slots, dtype=np.int64)
        idx = np.flatnonzero(ready)
        if idx.size > 0:
            f = torch.from_numpy(obs["features"][idx]).to(device)
            c = torch.from_numpy(obs["cards"][idx]).to(device)
            m = torch.from_numpy(obs["action_mask"][idx]).to(device)
            act, _, _, _ = model.act(f, c, m, deterministic=deterministic)
            actions[idx] = act.cpu().numpy()
        _, dones, info = env.step(actions)
        for i in np.flatnonzero(dones):
            if not done_once[i]:
                done_once[i] = True
                pl = int(info["placement"][i])
                if 1 <= pl <= 8:
                    placements.append(pl)
        obs = env.observe()

    elapsed = max(1e-6, time.perf_counter() - t0)
    arr = np.array(placements, dtype=np.float64) if placements else np.array([8.0])
    return {
        "mode": "vs_bots",
        "seed": seed,
        "games": len(placements),
        "avg_place": round(float(arr.mean()), 3),
        "std_place": round(float(arr.std()), 3),
        "first_rate": round(float((arr == 1).mean()), 4),
        "top4_rate": round(float((arr <= 4).mean()), 4),
        "elapsed_s": round(elapsed, 2),
    }


@torch.no_grad()
def evaluate_head_to_head(
    candidate: EntityTransformer,
    baseline: EntityTransformer,
    n_games: int = 32,
    seed: int = 950_000,
    threads: int = 4,
) -> dict[str, Any]:
    """Gate G3/G4 paired evaluation: 4 candidate seats vs 4 baseline seats on unseen seeds."""
    candidate.eval()
    baseline.eval()
    device = next(candidate.parameters()).device
    env = BatchEnv(
        n_games=n_games,
        seed=seed,
        controlled=tuple(range(8)),
        config={"turn_action_caps": DEFAULT_ACTION_CAPS},
        threads=threads,
    )
    cand_mask = (np.arange(env.n_slots) % 8) < 4
    base_mask = ~cand_mask

    cand_places: list[int] = []
    base_places: list[int] = []
    game_done_seats = np.zeros((n_games, 8), dtype=bool)
    t0 = time.perf_counter()

    obs = env.observe()
    while not game_done_seats.all():
        ready = obs["ready"]
        actions = np.zeros(env.n_slots, dtype=np.int64)
        for mask, m_net in ((cand_mask, candidate), (base_mask, baseline)):
            idx = np.flatnonzero(ready & mask)
            if idx.size > 0:
                f = torch.from_numpy(obs["features"][idx]).to(device)
                c = torch.from_numpy(obs["cards"][idx]).to(device)
                m = torch.from_numpy(obs["action_mask"][idx]).to(device)
                act, _, _, _ = m_net.act(f, c, m, deterministic=True)
                actions[idx] = act.cpu().numpy()
        _, dones, info = env.step(actions)
        for s in np.flatnonzero(dones):
            g, p = divmod(int(s), 8)
            if not game_done_seats[g, p]:
                game_done_seats[g, p] = True
                pl = int(info["placement"][s])
                if 1 <= pl <= 8:
                    (cand_places if p < 4 else base_places).append(pl)
        obs = env.observe()

    c_arr = np.array(cand_places, dtype=np.float64) if cand_places else np.array([4.5])
    b_arr = np.array(base_places, dtype=np.float64) if base_places else np.array([4.5])
    return {
        "mode": "head_to_head",
        "seed": seed,
        "games": n_games,
        "candidate_avg_place": round(float(c_arr.mean()), 3),
        "baseline_avg_place": round(float(b_arr.mean()), 3),
        "delta_place": round(float(b_arr.mean() - c_arr.mean()), 3),  # positive = candidate better
        "candidate_first_rate": round(float((c_arr == 1).mean()), 4),
        "candidate_top4_rate": round(float((c_arr <= 4).mean()), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
