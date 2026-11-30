"""Policy & Value KL Distillation for transferring knowledge across model sizes or game patches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from taverngym import BatchEnv
from training.config import ModelConfig, TrainConfig
from training.data.card_features import prepare_card_table
from training.data.obs_parser import ObsLayout
from training.models.checkpoint import load_checkpoint, save_checkpoint
from training.models.entity_transformer import EntityTransformer


def distill_policy(
    teacher_ckpt: str | Path,
    student_model_cfg: ModelConfig,
    out_ckpt: str | Path,
    steps: int = 200,
    n_games: int = 16,
    batch_size: int = 256,
    lr: float = 3e-4,
    temperature: float = 1.0,
    device_str: str = "auto",
) -> dict:
    """Distill a trained teacher policy/value/placement head into a new student architecture."""
    device = torch.device("cuda" if device_str == "auto" and torch.cuda.is_available() else "cpu")
    teacher, _ = load_checkpoint(teacher_ckpt, device=device, strict_contract=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    layout = ObsLayout.from_engine()
    card_table = prepare_card_table(text_dim=student_model_cfg.text_emb_dim)
    student = EntityTransformer(
        student_model_cfg,
        layout,
        card_table["static"],
        card_table["text_emb"] if student_model_cfg.use_text_emb else None,
    ).to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    env = BatchEnv(
        n_games=n_games,
        seed=101,
        controlled=tuple(range(8)),
        config={"turn_action_caps": [15, 20, 25, 30, 40, 50, 60, 75, 90]},
        threads=4,
    )
    obs = env.observe()
    losses = []

    for _ in range(steps):
        ready_idx = np.flatnonzero(obs["ready"])
        if ready_idx.size == 0:
            env.step(np.zeros(env.n_slots, dtype=np.int64))
            obs = env.observe()
            continue

        sel = ready_idx[:batch_size]
        f = torch.from_numpy(obs["features"][sel]).to(device)
        c = torch.from_numpy(obs["cards"][sel]).to(device)
        m = torch.from_numpy(obs["action_mask"][sel]).to(device)

        with torch.no_grad():
            t_logits, t_val, t_place = teacher(f, c, m)
            t_probs = F.softmax(t_logits / temperature, dim=-1)
            t_place_probs = F.softmax(t_place, dim=-1)

        s_logits, s_val, s_place = student(f, c, m)
        kl_pi = F.kl_div(F.log_softmax(s_logits / temperature, dim=-1), t_probs, reduction="batchmean") * (
            temperature**2
        )
        mse_v = F.mse_loss(s_val, t_val)
        kl_pl = F.kl_div(F.log_softmax(s_place, dim=-1), t_place_probs, reduction="batchmean")
        loss = kl_pi + 0.5 * mse_v + 0.2 * kl_pl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

        # Step env using teacher actions
        actions = np.zeros(env.n_slots, dtype=np.int64)
        with torch.no_grad():
            f_all = torch.from_numpy(obs["features"][ready_idx]).to(device)
            c_all = torch.from_numpy(obs["cards"][ready_idx]).to(device)
            m_all = torch.from_numpy(obs["action_mask"][ready_idx]).to(device)
            t_act, _, _, _ = teacher.act(f_all, c_all, m_all, deterministic=False)
        actions[ready_idx] = t_act.cpu().numpy()
        env.step(actions)
        obs = env.observe()

    save_checkpoint(
        out_ckpt,
        student,
        optimizer=None,
        iteration=0,
        total_steps=steps,
        train_cfg=TrainConfig(model=student_model_cfg),
        metrics={"distill_final_loss": losses[-1] if losses else 0.0},
    )
    return {"out_ckpt": str(out_ckpt), "steps": steps, "final_loss": losses[-1] if losses else 0.0}
