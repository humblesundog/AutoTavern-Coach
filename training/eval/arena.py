"""Unseen-seed arena evaluation implementing AutoTavern Gates G3/G4."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from taverngym import BatchEnv
from training.data.obs_parser import ObsLayout
from training.models.entity_transformer import EntityTransformer


DEFAULT_ACTION_CAPS = [15, 20, 25, 30, 40, 50, 60, 75, 90]


def _recruit_action_mask(mask: np.ndarray, layout: ObsLayout) -> np.ndarray:
    """Match the coach's strategy mask, with positioning delegated separately."""
    result = mask.copy()
    has_recruit_action = result[:, :layout.a_move].any(axis=1)
    result[has_recruit_action, layout.a_move:] = False
    return result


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
def evaluate_vs_pressure(
    model: EntityTransformer, n_games: int = 32, seed: int = 937_202, threads: int = 4,
) -> dict[str, Any]:
    """Evaluate against two held-out scaling profiles and five native bots."""
    from training.rl.pressure import pressure_action

    if n_games < 1:
        raise ValueError("n_games must be positive")
    model.eval()
    device = next(model.parameters()).device
    layout = ObsLayout.from_engine()
    placements = []
    for offset in range(0, n_games, 16):
        count = min(n_games - offset, 16)
        batch_seed = int(np.random.SeedSequence([seed, offset]).generate_state(1)[0])
        env = BatchEnv(count, seed=batch_seed, controlled=(0, 1, 2),
                       config={"turn_action_caps": DEFAULT_ACTION_CAPS}, threads=threads)
        seat = np.arange(env.n_slots) % 3
        learner_done = np.zeros(count, dtype=bool)
        while not learner_done.all():
            obs = env.observe()
            ready = obs["ready"] & ~np.repeat(learner_done, 3)
            actions = obs["action_mask"].argmax(axis=1)
            learner = np.flatnonzero(ready & (seat == 0))
            if learner.size:
                f = torch.from_numpy(obs["features"][learner]).to(device)
                c = torch.from_numpy(obs["cards"][learner]).to(device)
                mask = torch.from_numpy(obs["action_mask"][learner]).to(device)
                actions[learner] = model.act(f, c, mask, deterministic=True)[0].cpu().numpy()
            games = {}
            for i in np.flatnonzero(ready & (seat != 0)):
                g, opponent = env.slot(int(i))
                if g not in games:
                    games[g] = env.game(g)
                actions[i] = pressure_action(games[g], opponent, obs["action_mask"][i], layout, "scaling")
            _, dones, info = env.step(actions)
            first_dones = dones[::3] & ~learner_done
            placements.extend(info["placement"][::3][first_dones].tolist())
            learner_done |= first_dones
    valid = np.array([p for p in placements if 1 <= p <= 8])
    return {
        "mode": "vs_heldout_scaling",
        "seed": seed,
        "games": len(valid),
        "truncated": n_games - len(valid),
        "avg_place": round(float(valid.mean()), 3) if valid.size else None,
        "first_rate": round(float((valid == 1).mean()), 4) if valid.size else None,
        "top4_rate": round(float((valid <= 4).mean()), 4) if valid.size else None,
    }


def _play_seating(
    candidate: EntityTransformer,
    baseline: EntityTransformer,
    n_games: int,
    seed: int,
    threads: int,
    swap: bool,
    heldout_pressure: bool = False,
    coach_recruit_mask: bool = False,
) -> np.ndarray:
    device = next(candidate.parameters()).device
    per_model = 1 if heldout_pressure else 4
    control_count = 4 if heldout_pressure else 8
    env = BatchEnv(
        n_games=n_games,
        seed=seed,
        controlled=tuple(range(control_count)),
        config={"turn_action_caps": DEFAULT_ACTION_CAPS},
        threads=threads,
    )
    seats = np.arange(env.n_slots) % control_count
    model_seats = seats < 2 * per_model
    cand_mask = model_seats & ((seats < per_model) != swap)
    baseline_mask = model_seats & ~cand_mask
    layout = ObsLayout.from_engine() if heldout_pressure or coach_recruit_mask else None
    if heldout_pressure:
        from training.rl.pressure import pressure_action
    done_once = np.zeros(env.n_slots, dtype=bool)
    placements = np.zeros(env.n_slots, dtype=np.uint8)
    while not done_once.all():
        obs = env.observe()
        ready = obs["ready"] & ~done_once
        actions = obs["action_mask"].argmax(axis=1)
        for seat_mask, model in ((cand_mask, candidate), (baseline_mask, baseline)):
            idx = np.flatnonzero(ready & seat_mask)
            if idx.size > 0:
                f = torch.from_numpy(obs["features"][idx]).to(device)
                c = torch.from_numpy(obs["cards"][idx]).to(device)
                available = obs["action_mask"][idx]
                if coach_recruit_mask:
                    available = _recruit_action_mask(available, layout)
                mask = torch.from_numpy(available).to(device)
                act, _, _, _ = model.act(f, c, mask, deterministic=True)
                actions[idx] = act.cpu().numpy()
        if heldout_pressure:
            games = {}
            for i in np.flatnonzero(ready & ~model_seats):
                game_index, seat = env.slot(int(i))
                if game_index not in games:
                    games[game_index] = env.game(game_index)
                actions[i] = pressure_action(games[game_index], seat, obs["action_mask"][i], layout, "scaling")
        _, dones, info = env.step(actions)
        new = dones & ~done_once
        placements[new] = info["placement"][new]
        done_once |= dones
    result = placements.reshape(n_games, control_count)[:, :2 * per_model]
    return np.roll(result, per_model, axis=1) if swap else result


@torch.no_grad()
def evaluate_head_to_head(
    candidate: EntityTransformer,
    baseline: EntityTransformer,
    n_games: int = 32,
    seed: int = 950_000,
    threads: int = 4,
    *,
    heldout_pressure: bool = False,
    coach_recruit_mask: bool = False,
) -> dict[str, Any]:
    """Evaluate each lobby seed twice with swapped candidate and baseline seats."""
    if n_games < 1:
        raise ValueError("n_games must be positive")
    candidate.eval()
    baseline.eval()
    t0 = time.perf_counter()
    pairs = []
    for offset in range(0, n_games, 16):
        size = min(n_games - offset, 16)
        serial_seed = int(np.random.SeedSequence([seed, offset]).generate_state(1)[0])
        options = {"heldout_pressure": heldout_pressure, "coach_recruit_mask": coach_recruit_mask}
        first = _play_seating(candidate, baseline, size, serial_seed, threads, swap=False, **options)
        second = _play_seating(candidate, baseline, size, serial_seed, threads, swap=True, **options)
        pairs.append(np.stack((first, second), axis=1))
    results = np.concatenate(pairs)
    valid = results[(results > 0).all(axis=(1, 2))]
    c_arr, b_arr = (arm.astype(float) for arm in np.split(valid, 2, axis=2))
    delta = b_arr.mean(axis=(1, 2)) - c_arr.mean(axis=(1, 2))
    mean_delta = float(delta.mean()) if delta.size else None
    ci = None
    if delta.size > 1:
        rng = np.random.default_rng(seed + 1)
        boot_means = [
            float(rng.choice(delta, size=delta.size, replace=True).mean()) for _ in range(2000)
        ]
        ci = [round(float(v), 4) for v in np.quantile(boot_means, (0.025, 0.975))]
    return {
        "mode": "head_to_head_heldout_scaling" if heldout_pressure else "head_to_head",
        "allows_board_moves": not coach_recruit_mask,
        "seed": seed,
        "games": 2 * n_games,
        "seed_pairs": n_games,
        "valid_seed_pairs": len(valid),
        "candidate_avg_place": round(float(c_arr.mean()), 3) if c_arr.size else None,
        "baseline_avg_place": round(float(b_arr.mean()), 3) if b_arr.size else None,
        "delta_place": round(mean_delta, 3) if mean_delta is not None else None,
        "delta_place_ci95": ci,
        "candidate_first_rate": round(float((c_arr == 1).mean()), 4) if c_arr.size else None,
        "candidate_top4_rate": round(float((c_arr <= 4).mean()), 4) if c_arr.size else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
