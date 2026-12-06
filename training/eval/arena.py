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
DEFAULT_MAX_LOOP_STEPS = 4000

SCREEN_SEEDS: dict[str, int] = {
    "standard": 946_100,
    "heldout_pressure": 946_400,
}

CONFIRM_SEEDS: dict[str, int] = {
    "standard": 980_000,
    "heldout_pressure": 981_000,
    "mixed_pool": 982_000,
}


def _use_bf16(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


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
    max_loop_steps: int = DEFAULT_MAX_LOOP_STEPS,
) -> dict[str, Any]:
    """Evaluate seat 0 (model) against 7 scripted bots on unseen fixed seeds."""
    model.eval()
    device = next(model.parameters()).device
    use_bf16 = _use_bf16(device)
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
    loop_steps = 0
    while not done_once.all() and loop_steps < max_loop_steps:
        loop_steps += 1
        ready = obs["ready"]
        actions = np.zeros(env.n_slots, dtype=np.int64)
        idx = np.flatnonzero(ready)
        if idx.size > 0:
            f = torch.from_numpy(obs["features"][idx]).to(device)
            c = torch.from_numpy(obs["cards"][idx]).to(device)
            m = torch.from_numpy(obs["action_mask"][idx]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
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

    stalled_games = int((~done_once).sum())
    elapsed = max(1e-6, time.perf_counter() - t0)
    arr = np.array(placements, dtype=np.float64) if placements else np.array([8.0])
    return {
        "mode": "vs_bots",
        "seed": seed,
        "games": len(placements),
        "stalled_games": stalled_games,
        "avg_place": round(float(arr.mean()), 3),
        "std_place": round(float(arr.std()), 3),
        "first_rate": round(float((arr == 1).mean()), 4),
        "top4_rate": round(float((arr <= 4).mean()), 4),
        "elapsed_s": round(elapsed, 2),
    }


@torch.no_grad()
def evaluate_vs_pressure(
    model: EntityTransformer,
    n_games: int = 32,
    seed: int = 937_202,
    threads: int = 4,
    max_loop_steps: int = DEFAULT_MAX_LOOP_STEPS,
) -> dict[str, Any]:
    """Evaluate against two held-out scaling profiles and five native bots."""
    from training.rl.pressure import pressure_action

    if n_games < 1:
        raise ValueError("n_games must be positive")
    model.eval()
    device = next(model.parameters()).device
    use_bf16 = _use_bf16(device)
    layout = ObsLayout.from_engine()
    placements = []
    stalled_games = 0
    for offset in range(0, n_games, 16):
        count = min(n_games - offset, 16)
        batch_seed = int(np.random.SeedSequence([seed, offset]).generate_state(1)[0])
        env = BatchEnv(count, seed=batch_seed, controlled=(0, 1, 2),
                       config={"turn_action_caps": DEFAULT_ACTION_CAPS}, threads=threads)
        seat = np.arange(env.n_slots) % 3
        learner_done = np.zeros(count, dtype=bool)
        loop_steps = 0
        while not learner_done.all() and loop_steps < max_loop_steps:
            loop_steps += 1
            obs = env.observe()
            ready = obs["ready"] & ~np.repeat(learner_done, 3)
            actions = obs["action_mask"].argmax(axis=1)
            learner = np.flatnonzero(ready & (seat == 0))
            if learner.size:
                f = torch.from_numpy(obs["features"][learner]).to(device)
                c = torch.from_numpy(obs["cards"][learner]).to(device)
                mask = torch.from_numpy(obs["action_mask"][learner]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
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
        stalled_games += int((~learner_done).sum())
    valid = np.array([p for p in placements if 1 <= p <= 8])
    return {
        "mode": "vs_heldout_scaling",
        "seed": seed,
        "games": len(valid),
        "truncated": n_games - len(valid),
        "stalled_games": stalled_games,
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
    *,
    arena_mode: str = "standard",
    pool_models: list[EntityTransformer] | None = None,
    opponent_tiers: dict[str, dict[int, int]] | None = None,
    max_loop_steps: int = DEFAULT_MAX_LOOP_STEPS,
) -> tuple[np.ndarray, int]:
    mode = "heldout_pressure" if heldout_pressure and arena_mode == "standard" else arena_mode
    if mode not in ("standard", "heldout_pressure", "mixed_pool"):
        raise ValueError(f"Unknown arena_mode: {mode!r}")

    device = next(candidate.parameters()).device
    use_bf16 = _use_bf16(device)
    if mode == "standard":
        per_model = 4
        control_count = 8
    elif mode == "heldout_pressure":
        per_model = 1
        control_count = 4
    else:  # mixed_pool: 1 cand + 1 base + 6 strong opponents (pool models + 3 curve archetypes)
        per_model = 1
        control_count = 8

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
    layout = ObsLayout.from_engine() if mode != "standard" or coach_recruit_mask else None
    if mode == "heldout_pressure":
        from training.rl.pressure import pressure_action
    elif mode == "mixed_pool":
        from training.rl.pressure import fast_pressure_action

    # Assign seats 2..7 in mixed_pool: up to 3 pool_models (if provided), rest fast curve profiles.
    pool_list = list(pool_models or [])
    curve_profiles = ("scaling", "economy", "tempo")

    done_once = np.zeros(env.n_slots, dtype=bool)
    placements = np.zeros(env.n_slots, dtype=np.uint8)
    loop_steps = 0
    while not done_once.all() and loop_steps < max_loop_steps:
        loop_steps += 1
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
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    act, _, _, _ = model.act(f, c, mask, deterministic=True)
                actions[idx] = act.cpu().numpy()
        if mode == "heldout_pressure":
            games = {}
            for i in np.flatnonzero(ready & ~model_seats):
                game_index, seat = env.slot(int(i))
                if game_index not in games:
                    games[game_index] = env.game(game_index)
                actions[i] = pressure_action(games[game_index], seat, obs["action_mask"][i], layout, "scaling")
        elif mode == "mixed_pool":
            # Neural pool seats (seats 2 .. 2+min(len(pool_list), 3)-1)
            n_pool_seats = min(len(pool_list), 3)
            for offset_s in range(n_pool_seats):
                seat_id = 2 + offset_s
                idx = np.flatnonzero(ready & (seats == seat_id))
                if idx.size > 0:
                    f = torch.from_numpy(obs["features"][idx]).to(device)
                    c = torch.from_numpy(obs["cards"][idx]).to(device)
                    available = obs["action_mask"][idx]
                    if coach_recruit_mask:
                        available = _recruit_action_mask(available, layout)
                    mask = torch.from_numpy(available).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        act, _, _, _ = pool_list[offset_s].act(f, c, mask, deterministic=True)
                    actions[idx] = act.cpu().numpy()
            # Remaining seats: calibrated fast curve opponents (scaling / economy / tempo)
            games = {}
            for seat_id in range(2 + n_pool_seats, control_count):
                profile = curve_profiles[(seat_id - 2) % len(curve_profiles)]
                for i in np.flatnonzero(ready & (seats == seat_id)):
                    act = fast_pressure_action(
                        obs["features"][i], obs["action_mask"][i], layout, profile, opponent_tiers
                    )
                    if act is None:
                        game_index, seat = env.slot(int(i))
                        if game_index not in games:
                            games[game_index] = env.game(game_index)
                        act = games[game_index].bot_action(seat)
                    actions[i] = act
        _, dones, info = env.step(actions)
        new = dones & ~done_once
        placements[new] = info["placement"][new]
        done_once |= dones

    stalled_games = int((~done_once.reshape(n_games, control_count)).any(axis=1).sum())
    result = placements.reshape(n_games, control_count)[:, :2 * per_model]
    return (np.roll(result, per_model, axis=1) if swap else result), stalled_games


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
    arena_mode: str = "standard",
    pool_models: list[EntityTransformer] | None = None,
    opponent_tiers: dict[str, dict[int, int]] | None = None,
    max_loop_steps: int = DEFAULT_MAX_LOOP_STEPS,
) -> dict[str, Any]:
    """Evaluate each lobby seed twice with swapped candidate and baseline seats."""
    if n_games < 1:
        raise ValueError("n_games must be positive")
    mode = "heldout_pressure" if heldout_pressure and arena_mode == "standard" else arena_mode
    candidate.eval()
    baseline.eval()
    for pm in pool_models or []:
        pm.eval()
    t0 = time.perf_counter()
    pairs = []
    stalled_games = 0
    for offset in range(0, n_games, 16):
        size = min(n_games - offset, 16)
        serial_seed = int(np.random.SeedSequence([seed, offset]).generate_state(1)[0])
        options = {
            "heldout_pressure": heldout_pressure,
            "coach_recruit_mask": coach_recruit_mask,
            "arena_mode": mode,
            "pool_models": pool_models,
            "opponent_tiers": opponent_tiers,
            "max_loop_steps": max_loop_steps,
        }
        first, stalled_first = _play_seating(candidate, baseline, size, serial_seed, threads, swap=False, **options)
        second, stalled_second = _play_seating(candidate, baseline, size, serial_seed, threads, swap=True, **options)
        stalled_games += stalled_first + stalled_second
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
    cand_top4 = round(float((c_arr <= 4).mean()), 4) if c_arr.size else None
    base_top4 = round(float((b_arr <= 4).mean()), 4) if b_arr.size else None
    top4_delta = round(cand_top4 - base_top4, 4) if (cand_top4 is not None and base_top4 is not None) else None
    mode_name = {
        "standard": "head_to_head",
        "heldout_pressure": "head_to_head_heldout_scaling",
        "mixed_pool": "head_to_head_mixed_pool",
    }[mode]
    return {
        "mode": mode_name,
        "allows_board_moves": not coach_recruit_mask,
        "seed": seed,
        "games": 2 * n_games,
        "seed_pairs": n_games,
        "valid_seed_pairs": len(valid),
        "stalled_games": stalled_games,
        "candidate_avg_place": round(float(c_arr.mean()), 3) if c_arr.size else None,
        "baseline_avg_place": round(float(b_arr.mean()), 3) if b_arr.size else None,
        "delta_place": round(mean_delta, 3) if mean_delta is not None else None,
        "delta_place_ci95": ci,
        "candidate_first_rate": round(float((c_arr == 1).mean()), 4) if c_arr.size else None,
        "baseline_first_rate": round(float((b_arr == 1).mean()), 4) if b_arr.size else None,
        "candidate_top4_rate": cand_top4,
        "baseline_top4_rate": base_top4,
        "top4_rate_delta": top4_delta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def summarize_gate_verdict(stage: str, arenas: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate formal promotion/screening criteria across paired arena reports."""
    if stage not in ("screen", "confirm"):
        raise ValueError(f"Unknown gate stage: {stage!r}")
    required = ("standard", "heldout_pressure") if stage == "screen" else ("standard", "heldout_pressure", "mixed_pool")
    reasons: list[str] = []
    for req_key in required:
        if req_key not in arenas or not arenas[req_key]:
            reasons.append(f"missing required arena: {req_key}")
    total_stalled = sum(int(r.get("stalled_games", 0)) for r in arenas.values())
    if total_stalled > 0:
        reasons.append(f"stalled_games={total_stalled} (>0)")
    for name, rep in arenas.items():
        if int(rep.get("valid_seed_pairs", 0)) < int(rep.get("seed_pairs", 0)):
            reasons.append(f"{name}: incomplete seed pairs ({rep.get('valid_seed_pairs')}/{rep.get('seed_pairs')})")

    std = arenas.get("standard") or {}
    prs = arenas.get("heldout_pressure") or {}
    pool = arenas.get("mixed_pool") or {}

    if stage == "screen":
        for name, rep in arenas.items():
            ci = rep.get("delta_place_ci95")
            if ci and ci[1] < 0.0:
                reasons.append(f"{name}: confirmed regression (ci95={ci})")
        if prs.get("delta_place") is not None and std.get("delta_place") is not None:
            if prs["delta_place"] <= 0.0 and std["delta_place"] <= 0.0:
                reasons.append(
                    f"no positive signal (standard={std['delta_place']}, heldout_pressure={prs['delta_place']})"
                )
        passed = len(reasons) == 0
        return {
            "stage": "screen",
            "passed": passed,
            "stalled_games": total_stalled,
            "reasons": reasons,
        }

    prs_ci = prs.get("delta_place_ci95")
    prs_delta = prs.get("delta_place")
    if not prs_ci or prs_ci[0] <= 0.0:
        reasons.append(f"heldout_pressure: ci95 lower bound <= 0 ({prs_ci})")
    if prs_delta is None or prs_delta < 0.15:
        reasons.append(f"heldout_pressure: delta_place {prs_delta} < 0.15")

    std_top4_delta = std.get("top4_rate_delta")
    std_ci = std.get("delta_place_ci95")
    if std_top4_delta is None or std_top4_delta < -0.03:
        reasons.append(f"standard: top4_rate_delta {std_top4_delta} < -0.03")
    if std_ci and std_ci[1] < 0.0:
        reasons.append(f"standard: confirmed regression (ci95={std_ci})")

    pool_ci = pool.get("delta_place_ci95")
    if not pool_ci or pool_ci[0] <= 0.0:
        reasons.append(f"mixed_pool: ci95 lower bound <= 0 ({pool_ci})")

    passed = len(reasons) == 0
    return {
        "stage": "confirm",
        "promoted": passed,
        "passed": passed,
        "stalled_games": total_stalled,
        "reasons": reasons,
    }


@torch.no_grad()
def evaluate_gate(
    candidate: EntityTransformer,
    baseline: EntityTransformer,
    *,
    stage: str = "screen",
    n_games: int | None = None,
    threads: int = 4,
    coach_recruit_mask: bool = True,
    pool_models: list[EntityTransformer] | None = None,
    opponent_tiers: dict[str, dict[int, int]] | None = None,
    max_loop_steps: int = DEFAULT_MAX_LOOP_STEPS,
    seed_overrides: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run the two-stage sequential evaluation gate (64-pair screen / 256-pair confirm)."""
    if stage not in ("screen", "confirm"):
        raise ValueError(f"stage must be 'screen' or 'confirm', got {stage!r}")
    default_pairs = 64 if stage == "screen" else 256
    pairs = default_pairs if n_games is None else n_games
    seeds = dict(SCREEN_SEEDS if stage == "screen" else CONFIRM_SEEDS)
    if seed_overrides:
        seeds.update(seed_overrides)

    arenas: dict[str, dict[str, Any]] = {}
    arenas["standard"] = evaluate_head_to_head(
        candidate,
        baseline,
        n_games=pairs,
        seed=seeds["standard"],
        threads=threads,
        arena_mode="standard",
        coach_recruit_mask=coach_recruit_mask,
        max_loop_steps=max_loop_steps,
    )
    arenas["heldout_pressure"] = evaluate_head_to_head(
        candidate,
        baseline,
        n_games=pairs,
        seed=seeds["heldout_pressure"],
        threads=threads,
        arena_mode="heldout_pressure",
        coach_recruit_mask=coach_recruit_mask,
        max_loop_steps=max_loop_steps,
    )
    if stage == "confirm":
        arenas["mixed_pool"] = evaluate_head_to_head(
            candidate,
            baseline,
            n_games=pairs,
            seed=seeds["mixed_pool"],
            threads=threads,
            arena_mode="mixed_pool",
            coach_recruit_mask=coach_recruit_mask,
            pool_models=pool_models,
            opponent_tiers=opponent_tiers,
            max_loop_steps=max_loop_steps,
        )

    return {
        "stage": stage,
        "seed_pairs_per_arena": pairs,
        "seeds": seeds,
        "coach_recruit_mask": coach_recruit_mask,
        "arenas": arenas,
        "verdict": summarize_gate_verdict(stage, arenas),
    }
