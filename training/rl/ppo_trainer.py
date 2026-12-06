"""High-throughput Masked PPO Trainer with Option A 8-seat PFSP League, BF16, Grad Accum & Colab Auto-Resume."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

import taverngym
from taverngym import BatchEnv
from training.config import TrainConfig
from training.data.card_features import prepare_card_table
from training.data.obs_parser import ObsLayout
from training.eval.arena import evaluate_vs_bots
from training.models.checkpoint import load_checkpoint, save_checkpoint
from training.models.entity_transformer import EntityTransformer
from training.rl.league import OpponentLibraryAdapter, PFSPPool
from training.rl.pressure import pressure_action
from training.rl.rollout_buffer import AsyncSlotRolloutBuffer, FlatBatch


def resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


class PPOTrainer:
    """Self-simulation PPO trainer supporting 18M models on Colab L4 and local RTX 4060."""

    def __init__(
        self,
        cfg: TrainConfig,
        card_cache_path: str | Path = "data/card_features.pt",
        kl_anchor_ckpt: str | Path | None = None,
        on_metric: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.use_bf16 = cfg.ppo.use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.on_metric = on_metric

        self.run_dir = Path(cfg.ppo.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"

        torch.manual_seed(cfg.ppo.seed)
        np.random.seed(cfg.ppo.seed)

        self.layout = ObsLayout.from_engine()
        card_table = prepare_card_table(
            cache_path=card_cache_path,
            text_encoder=cfg.text_encoder,
            text_dim=cfg.model.text_emb_dim,
        )
        self.model = EntityTransformer(
            cfg.model,
            self.layout,
            card_table["static"],
            card_table["text_emb"] if cfg.model.use_text_emb else None,
        ).to(self.device)

        if cfg.ppo.torch_compile and hasattr(torch, "compile") and self.device.type == "cuda":
            self.model_exec = torch.compile(self.model, dynamic=True)
        else:
            self.model_exec = self.model

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.ppo.lr,
            weight_decay=cfg.ppo.weight_decay,
            eps=1e-5,
        )

        # Optional KL anchor reference policy for stage-to-stage continual training
        self.anchor_model: EntityTransformer | None = None
        self._anchor_digest: str | None = None
        if kl_anchor_ckpt and cfg.ppo.kl_anchor_coef > 0:
            digest = hashlib.sha256()
            with Path(kl_anchor_ckpt).open("rb") as anchor_file:
                for block in iter(lambda: anchor_file.read(1 << 20), b""):
                    digest.update(block)
            self._anchor_digest = digest.hexdigest()
            self.anchor_model, _ = load_checkpoint(kl_anchor_ckpt, device=self.device, strict_contract=True)
            self.anchor_model.eval()
            for p in self.anchor_model.parameters():
                p.requires_grad_(False)

        # Build BatchEnv: controlled seats play learner + PFSP pool; remaining seats run Rust bots.
        controlled = tuple(range(cfg.ppo.controlled_seats))
        self.controlled = controlled
        self.env = self._new_env(cfg.ppo.seed)

        # Seat masks across flattened slots: slot i belongs to seat (i % k)
        k = len(controlled)
        seat_ids = np.arange(self.env.n_slots) % k
        if cfg.ppo.league_enabled and k > 1:
            n_learn = max(1, min(cfg.ppo.learner_seats, k))
            self.learner_slot_mask = seat_ids < n_learn
        else:
            self.learner_slot_mask = np.ones(self.env.n_slots, dtype=bool)
        self.opp_slot_mask = ~self.learner_slot_mask
        self.anchor_slot_mask = self.opp_slot_mask & (seat_ids == cfg.ppo.learner_seats)
        if cfg.ppo.anchor_opponent and (
            self.anchor_model is None or not cfg.ppo.pressure_opponents
            or not self.anchor_slot_mask.any() or cfg.ppo.controlled_seats - cfg.ppo.learner_seats < 2
        ):
            raise ValueError("Anchor-opponent mode requires a frozen model and at least two controlled opponent seats")

        self.league = PFSPPool(
            max_size=cfg.ppo.max_pool_size,
            pfsp_power=cfg.ppo.pfsp_power,
            seed=cfg.ppo.seed + 17,
        )
        self.opp_library = OpponentLibraryAdapter(
            cfg.ppo.opponent_library_path or None, require_combat_observation=True,
            patch_version=taverngym.game_version(),
        )
        self.buffer = AsyncSlotRolloutBuffer(
            n_slots=self.env.n_slots,
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
            store_fp16=cfg.ppo.store_obs_fp16,
        )

        self.iteration = 0
        self.total_steps = 0
        self.best_avg_place = 9.0
        self.best_eval_place = 9.0
        self._stop_requested = False
        self._slot_freezes = np.zeros(self.env.n_slots, dtype=np.int32)
        self._slot_moves = np.zeros(self.env.n_slots, dtype=np.int32)
        self._slot_prev_move: list[tuple[int, int] | None] = [None] * self.env.n_slots

    def _new_env(self, seed: int) -> BatchEnv:
        ppo = self.cfg.ppo
        return BatchEnv(
            n_games=ppo.n_games,
            seed=seed,
            controlled=self.controlled,
            config={
                "turn_action_caps": list(ppo.turn_action_caps),
                "freeze_presses_per_turn": ppo.freeze_presses_per_turn,
            },
            threads=ppo.threads,
        )

    def request_stop(self) -> None:
        self._stop_requested = True

    def resume_if_available(self, resume_path: str | Path | None = "auto") -> bool:
        """Resume from latest checkpoint (essential for Google Colab reconnects)."""
        if not resume_path:
            return False
        target = self.ckpt_dir / "latest.pt" if str(resume_path) == "auto" else Path(resume_path)
        if not target.is_file():
            return False
        loaded_model, payload = load_checkpoint(target, device="cpu", strict_contract=True)
        saved_ppo = (payload.get("train_config") or {}).get("ppo", {})
        extra = payload.get("extra") or {}
        league_state = extra.get("league")
        if bool(saved_ppo.get("complete_episode_batches")) != self.cfg.ppo.complete_episode_batches:
            raise RuntimeError("Checkpoint sampling mode differs; use the original recipe or --init")
        if self.cfg.ppo.complete_episode_batches:
            if league_state is None:
                raise RuntimeError("Complete-episode resume requires saved opponents; use --init for weights only")
            runtime_keys = {"run_dir", "eval_interval", "eval_games", "save_interval"}
            for key, value in self.cfg.to_dict()["ppo"].items():
                if key not in runtime_keys and saved_ppo.get(key, False) != value:
                    raise RuntimeError(f"Recovery checkpoint uses a different {key}; use its original recipe")
            if extra.get("anchor_digest") != self._anchor_digest:
                raise RuntimeError("Recovery requires the original KL anchor checkpoint")
        self.model.load_state_dict(loaded_model.state_dict(), strict=True)
        if payload.get("optimizer_state"):
            self.optimizer.load_state_dict(payload["optimizer_state"])
        self.iteration = int(payload.get("iteration", 0))
        self.total_steps = int(payload.get("total_steps", 0))
        metrics = payload.get("metrics") or {}
        self.best_avg_place = float(metrics.get("best_avg_place", 9.0))
        self.best_eval_place = float(metrics.get("best_eval_place", metrics.get("bc_avg_place") or 9.0))
        if league_state is not None:
            self.league.load_state_dict(league_state)
        else:
            self.league.add_snapshot(self.model, self.iteration)
        return True

    def _cosine_lr(self, it: int) -> float:
        total = max(1, self.cfg.ppo.total_iterations)
        frac = min(1.0, it / total)
        lr_max, lr_min = self.cfg.ppo.lr, self.cfg.ppo.min_lr
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))

    @torch.no_grad()
    def _collect_rollout(self) -> tuple[FlatBatch | None, dict[str, Any]]:
        self.model.eval()
        self.buffer.reset_batch()
        if self.cfg.ppo.pressure_opponents:
            opp_model = self.anchor_model
            opp_id = "fixed_anchor_and_pressure" if self.cfg.ppo.anchor_opponent else "pressure_tempo_economy"
        else:
            opp_model, opp_id = self.league.sample_opponent(self.model, self.device)
        opp_placements: list[int] = []
        n_learner_acts = 0
        n_freeze_move = 0
        n_loop_penalized = 0
        loop_pen = float(self.cfg.ppo.loop_penalty)
        t0 = time.perf_counter()
        complete = self.cfg.ppo.complete_episode_batches
        remaining = np.ones(self.env.n_slots, dtype=bool)
        rollout_seed = None
        if complete:
            seeds = np.random.SeedSequence([self.cfg.ppo.seed, self.iteration]).generate_state(2)
            rollout_seed = int(seeds[0])
            self.env = self._new_env(rollout_seed)
            torch.manual_seed(int(seeds[1]))
            self._slot_freezes.fill(0)
            self._slot_moves.fill(0)
            self._slot_prev_move[:] = [None] * self.env.n_slots

        obs = self.env.observe()
        for _ in range(self.cfg.ppo.rollout_steps):
            ready = obs["ready"] & remaining
            # Reopened games still need legal actions until the last original game finishes.
            actions = obs["action_mask"].argmax(axis=1)
            loop_penalties = np.zeros(self.env.n_slots, dtype=np.float32)

            # 1) Learner slots
            l_idx = np.flatnonzero(ready & self.learner_slot_mask)
            if l_idx.size > 0:
                f_t = torch.from_numpy(obs["features"][l_idx]).to(self.device)
                c_t = torch.from_numpy(obs["cards"][l_idx]).to(self.device)
                m_t = torch.from_numpy(obs["action_mask"][l_idx]).to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                    act_t, lp_t, val_t, _ = self.model_exec.act(f_t, c_t, m_t, deterministic=False)
                act_np = act_t.cpu().numpy()
                actions[l_idx] = act_np
                for idx_i, s_raw in enumerate(l_idx):
                    s_int = int(s_raw)
                    a = int(act_np[idx_i])
                    n_learner_acts += 1
                    if a == self.layout.a_end:
                        self._slot_freezes[s_int] = 0
                        self._slot_moves[s_int] = 0
                        self._slot_prev_move[s_int] = None
                    elif a == self.layout.a_freeze:
                        n_freeze_move += 1
                        if loop_pen > 0 and self._slot_freezes[s_int] >= 1:
                            loop_penalties[s_int] = -loop_pen
                            n_loop_penalized += 1
                        self._slot_freezes[s_int] += 1
                        self._slot_prev_move[s_int] = None
                    elif self.layout.a_move <= a < self.layout.n_actions:
                        n_freeze_move += 1
                        f_pos, t_pos = divmod(a - self.layout.a_move, self.layout.n_board)
                        is_ping_pong = self._slot_prev_move[s_int] == (t_pos, f_pos)
                        if loop_pen > 0 and (self._slot_moves[s_int] >= 2 or is_ping_pong):
                            loop_penalties[s_int] = -loop_pen
                            n_loop_penalized += 1
                        self._slot_moves[s_int] += 1
                        self._slot_prev_move[s_int] = (f_pos, t_pos)
                    else:
                        self._slot_prev_move[s_int] = None
                self.buffer.add_step(
                    l_idx,
                    obs["features"][l_idx],
                    obs["cards"][l_idx],
                    obs["action_mask"][l_idx],
                    act_np,
                    lp_t.cpu().numpy(),
                    val_t.cpu().numpy(),
                )

            # 2) PFSP opponent slots (historical snapshot policy)
            o_idx = np.flatnonzero(ready & self.opp_slot_mask)
            if o_idx.size > 0 and self.cfg.ppo.pressure_opponents:
                games = {}
                active_anchors = self.anchor_slot_mask[o_idx] if self.cfg.ppo.anchor_opponent else np.zeros_like(o_idx, dtype=bool)
                for slot in o_idx[~active_anchors]:
                    game_index, seat = self.env.slot(int(slot))
                    if game_index not in games:
                        games[game_index] = self.env.game(game_index)
                    profile = "tempo" if (self.cfg.ppo.anchor_opponent or seat % 2) else "economy"
                    actions[slot] = pressure_action(
                        games[game_index], seat, obs["action_mask"][slot], self.layout, profile
                    )
                o_idx = o_idx[active_anchors]
            if o_idx.size > 0:
                f_t = torch.from_numpy(obs["features"][o_idx]).to(self.device)
                c_t = torch.from_numpy(obs["cards"][o_idx]).to(self.device)
                m_t = torch.from_numpy(obs["action_mask"][o_idx]).to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                    o_act, _, _, _ = opp_model.act(f_t, c_t, m_t, deterministic=False)
                actions[o_idx] = o_act.cpu().numpy()

            rewards, dones, info = self.env.step(actions)
            adj_rewards = rewards.astype(np.float32, copy=True)
            adj_rewards[self.learner_slot_mask] += loop_penalties[self.learner_slot_mask]
            self.buffer.apply_outcomes(
                self.learner_slot_mask & remaining,
                adj_rewards,
                dones,
                info["placement"],
                require_placement=complete,
            )
            for s_done in np.flatnonzero(dones):
                sd = int(s_done)
                self._slot_freezes[sd] = 0
                self._slot_moves[sd] = 0
                self._slot_prev_move[sd] = None

            # Track opponent placements for PFSP winrate update
            o_done = np.flatnonzero(dones & self.opp_slot_mask & remaining)
            for s in o_done:
                pl = int(info["placement"][s])
                if 1 <= pl <= 8:
                    opp_placements.append(pl)

            if complete:
                remaining &= ~dones
                if not remaining.any():
                    break
            obs = self.env.observe()

        if complete and remaining.any():
            raise RuntimeError("Complete-episode batch reached its step limit before all games ended")
        if complete and self.buffer.orphan_terminals:
            raise RuntimeError("Complete-episode batch lost terminal attribution")

        # Bootstrap remaining open learner trajectories with final V(s)
        bootstrap: dict[int, float] = {}
        l_open = np.array([s for s in np.flatnonzero(self.learner_slot_mask) if self.buffer._open[int(s)]])
        if l_open.size > 0:
            f_t = torch.from_numpy(obs["features"][l_open]).to(self.device)
            c_t = torch.from_numpy(obs["cards"][l_open]).to(self.device)
            m_t = torch.from_numpy(obs["action_mask"][l_open]).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                _, val_t, _ = self.model_exec(f_t, c_t, m_t)
            for idx, s in enumerate(l_open):
                bootstrap[int(s)] = float(val_t[idx].item())

        batch = self.buffer.build_batch(bootstrap)
        elapsed = max(1e-6, time.perf_counter() - t0)
        l_places = self.buffer.completed_placements
        l_avg = float(np.mean(l_places)) if l_places else 0.0
        o_avg = float(np.mean(opp_placements)) if opp_placements else 4.5
        if l_places and opp_placements and not self.cfg.ppo.pressure_opponents:
            self.league.record_result(opp_id, l_avg, o_avg)

        stats = {
            "rollout_s": round(elapsed, 3),
            "n_samples": int(batch.actions.shape[0]) if batch is not None else 0,
            "steps_per_sec": round((batch.actions.shape[0] if batch is not None else 0) / elapsed, 1),
            "episodes_done": len(l_places),
            "train_avg_place": round(l_avg, 3) if l_places else None,
            "train_first_rate": round(float(np.mean([p == 1 for p in l_places])), 4) if l_places else None,
            "train_top4_rate": round(float(np.mean([p <= 4 for p in l_places])), 4) if l_places else None,
            "freeze_move_frac": round(n_freeze_move / max(1, n_learner_acts), 4),
            "loop_frac": round(n_loop_penalized / max(1, n_learner_acts), 4),
            "opponent_id": opp_id,
            "rollout_seed": rollout_seed,
            "orphan_terminals": self.buffer.orphan_terminals,
            "truncated_episodes": self.buffer.truncated_episodes,
        }
        return batch, stats

    def _ppo_update(self, batch: FlatBatch) -> dict[str, float]:
        self.model.train()
        n = batch.actions.shape[0]
        mb = min(self.cfg.ppo.minibatch_size, n)
        accum = max(1, self.cfg.ppo.grad_accum_steps)

        pg_losses, vf_losses, pl_losses, entropies, approx_kls, anchor_kls = [], [], [], [], [], []
        self.optimizer.zero_grad(set_to_none=True)
        target_kl = self.cfg.ppo.target_kl
        kl_stop = False

        for _ in range(self.cfg.ppo.ppo_epochs):
            epoch_kls: list[float] = []
            perm = torch.randperm(n)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                f = batch.features[idx].to(self.device, dtype=torch.float32, non_blocking=True)
                c = batch.cards[idx].to(self.device, non_blocking=True)
                m = batch.action_mask[idx].to(self.device, non_blocking=True)
                a = batch.actions[idx].to(self.device, non_blocking=True)
                old_lp = batch.old_log_probs[idx].to(self.device, non_blocking=True)
                old_v = batch.old_values[idx].to(self.device, non_blocking=True)
                ret = batch.returns[idx].to(self.device, non_blocking=True)
                adv = batch.advantages[idx].to(self.device, non_blocking=True)
                pl = batch.placements[idx].to(self.device, non_blocking=True)

                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                    new_lp, ent, new_v, pl_logits, logits = self.model_exec.evaluate_actions(f, c, m, a)

                log_ratio = new_lp - old_lp
                ratio = log_ratio.exp()
                pg1 = -adv * ratio
                pg2 = -adv * ratio.clamp(1.0 - self.cfg.ppo.clip_coef, 1.0 + self.cfg.ppo.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                # Clipped value loss
                v_clipped = old_v + (new_v - old_v).clamp(-self.cfg.ppo.clip_coef, self.cfg.ppo.clip_coef)
                vf_loss = 0.5 * torch.max((new_v - ret).pow(2), (v_clipped - ret).pow(2)).mean()

                # Auxiliary 8-way placement classification loss on completed episodes
                valid_pl = pl >= 0
                if valid_pl.any():
                    pl_loss = F.cross_entropy(pl_logits[valid_pl], pl[valid_pl])
                else:
                    pl_loss = torch.zeros((), device=self.device)

                ent_mean = ent.mean()
                loss = (
                    pg_loss
                    + self.cfg.ppo.vf_coef * vf_loss
                    + self.cfg.ppo.placement_coef * pl_loss
                    - self.cfg.ppo.ent_coef * ent_mean
                )

                # Optional KL Anchor to previous stage checkpoint
                akl_val = 0.0
                if self.anchor_model is not None and self.cfg.ppo.kl_anchor_coef > 0:
                    with torch.no_grad():
                        ref_logits, _, _ = self.anchor_model(f, c, m)
                    p_new = F.log_softmax(logits, dim=-1)
                    p_ref = F.softmax(ref_logits, dim=-1)
                    kl = F.kl_div(p_new, p_ref, reduction="batchmean")
                    loss = loss + self.cfg.ppo.kl_anchor_coef * kl
                    akl_val = float(kl.item())

                group_start = start // (mb * accum) * (mb * accum)
                group_end = min(group_start + mb * accum, n)
                (loss * (len(idx) / (group_end - group_start))).backward()
                stepped = start + len(idx) == group_end
                if stepped:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.ppo.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                pl_losses.append(float(pl_loss.item()))
                entropies.append(float(ent_mean.item()))
                approx_kls.append(float(approx_kl))
                epoch_kls.append(float(approx_kl))
                anchor_kls.append(akl_val)

                if target_kl > 0 and stepped and len(epoch_kls) >= accum and float(np.mean(epoch_kls)) > 1.5 * target_kl:
                    kl_stop = True
                    break

            if kl_stop or (target_kl > 0 and epoch_kls and float(np.mean(epoch_kls)) > target_kl):
                break

        return {
            "pg_loss": round(float(np.mean(pg_losses)), 5),
            "vf_loss": round(float(np.mean(vf_losses)), 5),
            "placement_loss": round(float(np.mean(pl_losses)), 5),
            "entropy": round(float(np.mean(entropies)), 4),
            "approx_kl": round(float(np.mean(approx_kls)), 5),
            "anchor_kl": round(float(np.mean(anchor_kls)), 5),
        }

    def train(
        self,
        max_iterations: int | None = None,
        resume: str | Path | None = "auto",
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Run PPO + PFSP training loop with automatic checkpointing and metrics logging."""
        self.resume_if_available(resume)
        target_iters = max_iterations or self.cfg.ppo.total_iterations
        if not self.league.snapshots:
            self.league.add_snapshot(self.model, self.iteration)

        last_record: dict[str, Any] = {}
        while (
            self.iteration < target_iters
            and (max_steps is None or self.total_steps < max_steps)
            and not self._stop_requested
        ):
            self.iteration += 1
            lr = self._cosine_lr(self.iteration)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            batch, roll_stats = self._collect_rollout()
            if batch is None or batch.actions.shape[0] == 0:
                if self.cfg.ppo.complete_episode_batches:
                    raise RuntimeError(f"No valid learner samples in a full cohort: {roll_stats}")
                continue

            self.total_steps += int(batch.actions.shape[0])
            t_upd = time.perf_counter()
            upd_stats = self._ppo_update(batch)
            upd_s = round(time.perf_counter() - t_upd, 3)

            if self.iteration % self.cfg.ppo.snapshot_interval == 0 and not self.cfg.ppo.pressure_opponents:
                self.league.add_snapshot(self.model, self.iteration)

            record = {
                "iteration": self.iteration,
                "total_steps": self.total_steps,
                "lr": round(lr, 7),
                "update_s": upd_s,
                "league_size": len(self.league.snapshots),
                "params": self.model.count_parameters(),
                "timestamp": time.time(),
                **roll_stats,
                **upd_stats,
            }

            if (
                self.cfg.ppo.eval_interval > 0
                and self.cfg.ppo.eval_games > 0
                and self.iteration % self.cfg.ppo.eval_interval == 0
            ):
                ev = evaluate_vs_bots(
                    self.model,
                    n_games=self.cfg.ppo.eval_games,
                    seed=900_000,
                    threads=self.cfg.ppo.threads,
                    deterministic=True,
                )
                record["eval_avg_place"] = ev["avg_place"]
                record["eval_top4_rate"] = ev["top4_rate"]
                record["eval_first_rate"] = ev["first_rate"]
                if ev["avg_place"] < self.best_eval_place:
                    self.best_eval_place = float(ev["avg_place"])
                    record["best_eval_place"] = round(self.best_eval_place, 3)
                    save_checkpoint(
                        self.ckpt_dir / "best.pt",
                        self.model,
                        optimizer=None,
                        iteration=self.iteration,
                        total_steps=self.total_steps,
                        train_cfg=self.cfg,
                        metrics=record,
                    )
            record.setdefault("best_eval_place", round(self.best_eval_place, 3))

            hit_step_budget = max_steps is not None and self.total_steps >= max_steps
            if self.iteration % self.cfg.ppo.save_interval == 0 or self.iteration == target_iters or hit_step_budget:
                save_checkpoint(
                    self.ckpt_dir / "latest.pt",
                    self.model,
                    self.optimizer,
                    iteration=self.iteration,
                    total_steps=self.total_steps,
                    train_cfg=self.cfg,
                    metrics=record,
                    extra={"league": self.league.state_dict(), "anchor_digest": self._anchor_digest}
                    if self.cfg.ppo.complete_episode_batches else None,
                )
                save_checkpoint(
                    self.ckpt_dir / f"iter_{self.iteration:05d}.pt",
                    self.model,
                    optimizer=None,
                    iteration=self.iteration,
                    total_steps=self.total_steps,
                    train_cfg=self.cfg,
                    metrics=record,
                )

            with open(self.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            if self.on_metric:
                self.on_metric(record)
            last_record = record

        return {
            "iterations_completed": self.iteration,
            "total_steps": self.total_steps,
            "latest_checkpoint": str(self.ckpt_dir / "latest.pt"),
            "metrics_path": str(self.metrics_path),
            "last_metrics": last_record,
        }
