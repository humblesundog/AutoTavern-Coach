"""Behavior Cloning (BC) warm-start from TavernGym's native Rust scripted bot."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import taverngym
from training.config import TrainConfig
from training.data.card_features import prepare_card_table
from training.data.obs_parser import ObsLayout
from training.eval.arena import evaluate_vs_bots
from training.models.checkpoint import load_checkpoint, save_checkpoint
from training.models.entity_transformer import EntityTransformer


def _placement_reward(place: int, n_players: int = 8) -> float:
    if place <= 0 or n_players < 2:
        return 0.0
    return 1.0 - 2.0 * float(place - 1) / float(n_players - 1)


def _collect_single_game(
    seed: int,
    record_seats: int,
    gamma: float,
    freeze_presses_per_turn: int,
) -> tuple[list[dict[str, Any]], int]:
    cfg_json = json.dumps(
        {
            "turn_action_caps": [15, 20, 25, 30, 40, 50, 60, 75, 90],
            "freeze_presses_per_turn": freeze_presses_per_turn,
        }
    )
    g = taverngym.Game(seed=seed, config_json=cfg_json)
    n_players = g.num_players
    rec_n = max(1, min(record_seats, n_players))
    trajs: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = [[] for _ in range(rec_n)]

    rounds = 0
    while not g.is_over() and rounds < 10_000:
        rounds += 1
        progressed = False
        for p in range(n_players):
            if g.is_over() or not g.needs_action(p):
                continue
            if p >= rec_n:
                g.bot_play(p)
                progressed = True
                continue

            turn_before = g.turn
            step_guard = 0
            while not g.is_over() and g.needs_action(p) and g.turn == turn_before and step_guard < 120:
                step_guard += 1
                fb, cb = g.observe(p)
                mb = g.legal_mask(p)
                f_arr = np.frombuffer(fb, dtype="<f4").copy()
                c_arr = np.frombuffer(cb, dtype="<i4").copy()
                m_arr = np.frombuffer(mb, dtype=np.uint8).astype(bool).copy()
                if not m_arr.any():
                    break

                act = int(g.bot_action(p))
                if not (0 <= act < m_arr.shape[0] and m_arr[act]):
                    legal = np.flatnonzero(m_arr)
                    act = int(legal[0])

                f_clean = np.clip(
                    np.nan_to_num(f_arr, nan=0.0, posinf=60000.0, neginf=-60000.0),
                    -60000.0,
                    60000.0,
                ).astype(np.float16)

                try:
                    g.step(p, act)
                except ValueError:
                    legal = np.flatnonzero(m_arr)
                    fallback = 0 if m_arr[0] else int(legal[0])
                    g.step(p, fallback)
                    act = fallback

                trajs[p].append((f_clean, c_arr, m_arr, act))
                progressed = True
                if act == 0 or g.turn != turn_before:
                    break

        if not progressed:
            break

    placements = g.placements()
    chunks: list[dict[str, Any]] = []
    valid_games = 0
    for p in range(rec_n):
        pl = int(placements[p]) if p < len(placements) else 0
        traj = trajs[p]
        if not traj or not (1 <= pl <= n_players):
            continue
        valid_games += 1
        T = len(traj)
        term_r = _placement_reward(pl, n_players)
        rets = np.array([term_r * (gamma ** (T - 1 - t)) for t in range(T)], dtype=np.float32)
        chunks.append(
            {
                "f": np.stack([x[0] for x in traj], axis=0),
                "c": np.stack([x[1] for x in traj], axis=0),
                "m": np.stack([x[2] for x in traj], axis=0),
                "a": np.array([x[3] for x in traj], dtype=np.int64),
                "ret": rets,
                "pl": np.full(T, pl - 1, dtype=np.int64),
            }
        )
    return chunks, valid_games


def run_bc_warmstart(
    cfg: TrainConfig,
    out_ckpt: str | Path,
    *,
    init_ckpt: str | Path | None = None,
    card_cache_path: str | Path = "data/card_features.pt",
    n_games: int = 200,
    record_seats: int = 4,
    epochs: int = 3,
    batch_size: int = 256,
    lr: float = 3e-4,
    seed: int = 10_000,
    threads: int | None = None,
    eval_games: int = 16,
    export_onnx: str | Path | None = None,
) -> dict[str, Any]:
    """Generate bot trajectories and supervised-train policy, value, and placement heads."""
    t0 = time.perf_counter()
    workers = max(1, threads or cfg.ppo.threads)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    )
    use_bf16 = cfg.ppo.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    if init_ckpt is not None and Path(init_ckpt).is_file():
        model, _ = load_checkpoint(init_ckpt, device=device, strict_contract=True)
    else:
        layout = ObsLayout.from_engine()
        card_table = prepare_card_table(
            cache_path=card_cache_path,
            text_encoder=cfg.text_encoder,
            text_dim=cfg.model.text_emb_dim,
        )
        model = EntityTransformer(
            cfg.model,
            layout,
            card_table["static"],
            card_table["text_emb"] if cfg.model.use_text_emb else None,
        ).to(device)

    all_chunks: list[dict[str, Any]] = []
    valid_trajs = 0
    seeds = [seed + i for i in range(n_games)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(
                _collect_single_game,
                s,
                record_seats,
                cfg.ppo.gamma,
                cfg.ppo.freeze_presses_per_turn,
            )
            for s in seeds
        ]
        for fut in futs:
            chunks, n_valid = fut.result()
            all_chunks.extend(chunks)
            valid_trajs += n_valid

    if not all_chunks:
        raise RuntimeError("BC trajectory collection yielded zero valid samples.")

    f_all = torch.from_numpy(np.concatenate([c["f"] for c in all_chunks], axis=0))
    c_all = torch.from_numpy(np.concatenate([c["c"] for c in all_chunks], axis=0))
    m_all = torch.from_numpy(np.concatenate([c["m"] for c in all_chunks], axis=0))
    a_all = torch.from_numpy(np.concatenate([c["a"] for c in all_chunks], axis=0))
    ret_all = torch.from_numpy(np.concatenate([c["ret"] for c in all_chunks], axis=0))
    pl_all = torch.from_numpy(np.concatenate([c["pl"] for c in all_chunks], axis=0))
    n_samples = int(a_all.shape[0])
    collect_s = round(time.perf_counter() - t0, 2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.ppo.weight_decay)
    steps_per_epoch = max(1, (n_samples + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=max(1e-6, lr * 0.1)
    )

    t_train = time.perf_counter()
    model.train()
    last_loss = 0.0
    last_acc = 0.0
    for ep in range(epochs):
        perm = torch.randperm(n_samples)
        ep_losses, ep_accs = [], []
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            fb = f_all[idx].to(device, dtype=torch.float32, non_blocking=True)
            cb = c_all[idx].to(device, non_blocking=True)
            mb = m_all[idx].to(device, non_blocking=True)
            ab = a_all[idx].to(device, non_blocking=True)
            rb = ret_all[idx].to(device, non_blocking=True)
            pb = pl_all[idx].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                logits, val, place_logits = model(fb, cb, mb)
                ce_pi = F.cross_entropy(logits, ab)
                mse_v = F.mse_loss(val, rb)
                ce_pl = F.cross_entropy(place_logits, pb)
                loss = ce_pi + 0.5 * mse_v + 0.2 * ce_pl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.ppo.max_grad_norm)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                acc = float((logits.argmax(dim=-1) == ab).float().mean().item())
            ep_losses.append(float(loss.item()))
            ep_accs.append(acc)

        last_loss = float(np.mean(ep_losses))
        last_acc = float(np.mean(ep_accs))
        print(
            f"[BC epoch {ep + 1}/{epochs}] samples={n_samples:,} loss={last_loss:.4f} acc={last_acc:.3f}",
            flush=True,
        )

    train_s = round(time.perf_counter() - t_train, 2)
    eval_res: dict[str, Any] | None = None
    if eval_games > 0:
        eval_res = evaluate_vs_bots(
            model, n_games=eval_games, seed=900_000, threads=workers, deterministic=True
        )

    metrics = {
        "bc_samples": n_samples,
        "bc_trajectories": valid_trajs,
        "bc_final_loss": round(last_loss, 5),
        "bc_action_acc": round(last_acc, 4),
        "bc_avg_place": eval_res["avg_place"] if eval_res else None,
        "bc_top4_rate": eval_res["top4_rate"] if eval_res else None,
    }
    saved = save_checkpoint(
        out_ckpt,
        model,
        optimizer=None,
        iteration=0,
        total_steps=0,
        train_cfg=cfg,
        metrics=metrics,
        extra={"bc_warmstart": True, "n_games": n_games, "epochs": epochs},
    )
    onnx_out: str | None = None
    if export_onnx:
        onnx_out = str(model.export_onnx(export_onnx))

    return {
        "out_ckpt": str(saved),
        "onnx_path": onnx_out,
        "collect_s": collect_s,
        "train_s": train_s,
        **metrics,
        "eval_vs_bots": eval_res,
    }
