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
from training.config import PPOConfig, TrainConfig
from training.data.card_features import prepare_card_table
from training.data.obs_parser import ObsLayout
from training.eval.arena import evaluate_vs_bots
from training.models.checkpoint import load_checkpoint, save_checkpoint
from training.models.entity_transformer import EntityTransformer
from training.rl.league import OpponentLibraryAdapter, PFSPPool, file_sha256
from training.rl.pressure import fast_pressure_action, load_opponent_calibration, pressure_action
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

        # Optional KL anchor reference policy for stage-to-stage continual training / anchor opponent seats
        self.anchor_model: EntityTransformer | None = None
        self._anchor_digest: str | None = None
        if kl_anchor_ckpt and (
            cfg.ppo.kl_anchor_coef > 0
            or cfg.ppo.anchor_opponent
            or cfg.ppo.opponent_mix == "mixed_strong"
        ):
            digest = hashlib.sha256()
            with Path(kl_anchor_ckpt).open("rb") as anchor_file:
                for block in iter(lambda: anchor_file.read(1 << 20), b""):
                    digest.update(block)
            self._anchor_digest = digest.hexdigest()
            self.anchor_model, _ = load_checkpoint(kl_anchor_ckpt, device=self.device, strict_contract=True)
            self.anchor_model.eval()
            for p in self.anchor_model.parameters():
                p.requires_grad_(False)

        if cfg.ppo.target_batch_steps > 0 and not cfg.ppo.complete_episode_batches:
            raise ValueError("target_batch_steps requires complete_episode_batches=True")
        if cfg.ppo.opponent_mix not in ("default", "mixed_strong"):
            raise ValueError(f"Unsupported opponent_mix: {cfg.ppo.opponent_mix!r}")

        self.calibrated_tiers = load_opponent_calibration(cfg.ppo.opponent_calibration_path or None)

        # Build BatchEnv: controlled seats play learner + PFSP / mixed_strong pool; remaining seats run Rust bots.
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
            n_learn = k
            self.learner_slot_mask = np.ones(self.env.n_slots, dtype=bool)
        self.opp_slot_mask = ~self.learner_slot_mask
        self.anchor_slot_mask = self.opp_slot_mask & (seat_ids == n_learn)
        self.pfsp_slot_mask = np.zeros(self.env.n_slots, dtype=bool)
        self.curve_slot_mask = np.zeros(self.env.n_slots, dtype=bool)

        if cfg.ppo.opponent_mix == "mixed_strong":
            n_opp = k - n_learn
            if n_opp < 2:
                raise ValueError("opponent_mix='mixed_strong' requires at least 2 opponent seats")
            if self.anchor_model is not None and n_opp >= 3:
                n_anchor = max(1, n_opp // 3)
                n_pfsp = max(1, n_opp // 3)
                self.anchor_slot_mask = (seat_ids >= n_learn) & (seat_ids < n_learn + n_anchor)
                self.pfsp_slot_mask = (seat_ids >= n_learn + n_anchor) & (seat_ids < n_learn + n_anchor + n_pfsp)
                self.curve_slot_mask = seat_ids >= n_learn + n_anchor + n_pfsp
            else:
                n_pfsp = (n_opp + 1) // 2
                self.anchor_slot_mask = np.zeros(self.env.n_slots, dtype=bool)
                self.pfsp_slot_mask = (seat_ids >= n_learn) & (seat_ids < n_learn + n_pfsp)
                self.curve_slot_mask = seat_ids >= n_learn + n_pfsp
        elif cfg.ppo.anchor_opponent and (
            self.anchor_model is None or not cfg.ppo.pressure_opponents
            or not self.anchor_slot_mask.any() or cfg.ppo.controlled_seats - cfg.ppo.learner_seats < 2
        ):
            raise ValueError("Anchor-opponent mode requires a frozen model and at least two controlled opponent seats")

        self.league = PFSPPool(
            max_size=cfg.ppo.max_pool_size,
            pfsp_power=cfg.ppo.pfsp_power,
            seed=cfg.ppo.seed + 17,
        )
        self._pfsp_seat_masks: list[np.ndarray] = [
            seat_ids == int(s) for s in sorted(set(seat_ids[self.pfsp_slot_mask].tolist()))
        ]
        self._opp_seat_masks: list[np.ndarray] = [
            seat_ids == int(s) for s in sorted(set(seat_ids[self.opp_slot_mask].tolist()))
        ]
        self._seed_pool_paths: list[Path] = [Path(p) for p in cfg.ppo.seed_pool if str(p).strip()]
        self._seed_pool_digests: list[str] = []
        for sp in self._seed_pool_paths:
            if not sp.is_file():
                raise FileNotFoundError(f"Seed-pool checkpoint not found: {sp}")
            self._seed_pool_digests.append(file_sha256(sp))
        self._seed_pool_loaded = False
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

    def _ensure_seed_pool_loaded(self) -> None:
        if self._seed_pool_loaded:
            return
        expected_shapes = {k: tuple(v.shape) for k, v in self.model.state_dict().items()}
        for sp in self._seed_pool_paths:
            snap_id, _ = self.league.add_checkpoint(sp, pinned=True, strict_contract=True)
            snap = next(s for s in self.league.snapshots if s.snap_id == snap_id)
            snap_shapes = {k: tuple(v.shape) for k, v in snap.state_dict.items()}
            if snap_shapes != expected_shapes:
                raise ValueError(
                    f"Seed-pool checkpoint {sp} architecture mismatch with learner model "
                    f"(missing={sorted(set(expected_shapes) - set(snap_shapes))}, "
                    f"extra={sorted(set(snap_shapes) - set(expected_shapes))})"
                )
        self._seed_pool_loaded = True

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
            default_ppo = PPOConfig()
            runtime_keys = {"run_dir", "eval_interval", "eval_games", "save_interval", "update_best_from_eval"}
            for key, value in self.cfg.to_dict()["ppo"].items():
                if key not in runtime_keys and saved_ppo.get(key, getattr(default_ppo, key, False)) != value:
                    raise RuntimeError(f"Recovery checkpoint uses a different {key}; use its original recipe")
            if extra.get("anchor_digest") != self._anchor_digest:
                raise RuntimeError("Recovery requires the original KL anchor checkpoint")
            if extra.get("seed_pool_digests", []) != self._seed_pool_digests:
                raise RuntimeError("Recovery requires the original seed_pool checkpoints")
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
            self._seed_pool_loaded = True
        else:
            self._ensure_seed_pool_loaded()
            if not any(not s.pinned for s in self.league.snapshots):
                self.league.add_snapshot(self.model, self.iteration)
        return True

    def _cosine_lr(self, it: int) -> float:
        total = max(1, self.cfg.ppo.total_iterations)
        frac = min(1.0, it / total)
        lr_max, lr_min = self.cfg.ppo.lr, self.cfg.ppo.min_lr
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))

    def _effective_kl_coef(self) -> float:
        """Paper-aligned KL anchor schedule: active for first kl_anchor_steps, then released to 0.0."""
        if self.anchor_model is None or self.cfg.ppo.kl_anchor_coef <= 0:
            return 0.0
        if self.cfg.ppo.kl_anchor_steps > 0 and self.total_steps >= self.cfg.ppo.kl_anchor_steps:
            return 0.0
        return float(self.cfg.ppo.kl_anchor_coef)

    @torch.no_grad()
    def _collect_rollout(self) -> tuple[FlatBatch | None, dict[str, Any]]:
        self._ensure_seed_pool_loaded()
        self.model.eval()
        self.buffer.reset_batch()
        mixed_strong = self.cfg.ppo.opponent_mix == "mixed_strong"
        complete = self.cfg.ppo.complete_episode_batches
        target_steps = int(self.cfg.ppo.target_batch_steps) if complete else 0

        opp_placements: list[int] = []
        pfsp_results: list[tuple[str, list[int], list[int]]] = []
        pfsp_draw_counts: dict[str, int] = {}
        pfsp_places_total: dict[str, list[int]] = {}
        n_learner_acts = 0
        n_freeze_move = 0
        n_loop_penalized = 0
        loop_pen = float(self.cfg.ppo.loop_penalty)
        t0 = time.perf_counter()
        cohorts_collected = 0
        first_rollout_seed: int | None = None
        last_opp_id = ""
        curve_profiles = ("tempo", "economy", "scaling")

        while True:
            cohorts_collected += 1
            cohort_idx = cohorts_collected - 1
            slot_pfsp_id: dict[int, str] = {}
            unique_pfsp_groups: list[tuple[EntityTransformer, np.ndarray]] = []
            opp_model: EntityTransformer | None = None

            if mixed_strong:
                n_pfsp_seats = max(1, len(self._pfsp_seat_masks))
                pfsp_pairs = self.league.sample_opponents(self.model, self.device, k=n_pfsp_seats)
                opp_id = "mixed_strong:" + ",".join(sid for _, sid in pfsp_pairs)
                grouped: dict[str, tuple[EntityTransformer, np.ndarray]] = {}
                for seat_j, (p_model, p_sid) in enumerate(pfsp_pairs):
                    seat_mask = self._pfsp_seat_masks[seat_j] if seat_j < len(self._pfsp_seat_masks) else self.pfsp_slot_mask
                    pfsp_draw_counts[p_sid] = pfsp_draw_counts.get(p_sid, 0) + 1
                    for s_raw in np.flatnonzero(seat_mask):
                        slot_pfsp_id[int(s_raw)] = p_sid
                    if p_sid in grouped:
                        grouped[p_sid] = (grouped[p_sid][0], grouped[p_sid][1] | seat_mask)
                    else:
                        grouped[p_sid] = (p_model, seat_mask.copy())
                unique_pfsp_groups = list(grouped.values())
            elif self.cfg.ppo.pressure_opponents:
                opp_model = self.anchor_model
                opp_id = "fixed_anchor_and_pressure" if self.cfg.ppo.anchor_opponent else "pressure_tempo_economy"
            elif self._opp_seat_masks:
                pfsp_pairs = self.league.sample_opponents(self.model, self.device, k=len(self._opp_seat_masks))
                opp_id = ",".join(sid for _, sid in pfsp_pairs) if len(pfsp_pairs) > 1 else pfsp_pairs[0][1]
                grouped = {}
                for seat_j, (p_model, p_sid) in enumerate(pfsp_pairs):
                    seat_mask = self._opp_seat_masks[seat_j]
                    pfsp_draw_counts[p_sid] = pfsp_draw_counts.get(p_sid, 0) + 1
                    for s_raw in np.flatnonzero(seat_mask):
                        slot_pfsp_id[int(s_raw)] = p_sid
                    if p_sid in grouped:
                        grouped[p_sid] = (grouped[p_sid][0], grouped[p_sid][1] | seat_mask)
                    else:
                        grouped[p_sid] = (p_model, seat_mask.copy())
                unique_pfsp_groups = list(grouped.values())
            else:
                opp_id = "self_latest"
            last_opp_id = opp_id

            remaining = np.ones(self.env.n_slots, dtype=bool)
            cohort_learner_start = len(self.buffer.completed_placements)
            cohort_pfsp_places_by_id: dict[str, list[int]] = {}
            rollout_seed = None
            if complete:
                seed_key = (
                    [self.cfg.ppo.seed, self.iteration]
                    if target_steps == 0
                    else [self.cfg.ppo.seed, self.iteration, cohort_idx]
                )
                seeds = np.random.SeedSequence(seed_key).generate_state(2)
                rollout_seed = int(seeds[0])
                if first_rollout_seed is None:
                    first_rollout_seed = rollout_seed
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

                # 2) Opponent slots
                if mixed_strong:
                    # 2a) Frozen anchor seats
                    a_idx = np.flatnonzero(ready & self.anchor_slot_mask)
                    if a_idx.size > 0 and self.anchor_model is not None:
                        f_t = torch.from_numpy(obs["features"][a_idx]).to(self.device)
                        c_t = torch.from_numpy(obs["cards"][a_idx]).to(self.device)
                        m_t = torch.from_numpy(obs["action_mask"][a_idx]).to(self.device)
                        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                            a_act, _, _, _ = self.anchor_model.act(f_t, c_t, m_t, deterministic=False)
                        actions[a_idx] = a_act.cpu().numpy()

                    # 2b) Fast calibrated curve seats (zero-JSON NumPy; pending choices delegated to PFSP net)
                    c_idx = np.flatnonzero(ready & self.curve_slot_mask)
                    fallback_pfsp: list[int] = []
                    for slot in c_idx:
                        s_int = int(slot)
                        prof = curve_profiles[(s_int + cohort_idx) % len(curve_profiles)]
                        act_fast = fast_pressure_action(
                            obs["features"][s_int],
                            obs["action_mask"][s_int],
                            self.layout,
                            prof,
                            tiers=self.calibrated_tiers,
                        )
                        if act_fast is None:
                            fallback_pfsp.append(s_int)
                        else:
                            actions[s_int] = act_fast

                    # 2c) Distinct PFSP snapshot seats (+ pending fallbacks from curve seats)
                    for grp_i, (p_model, grp_mask) in enumerate(unique_pfsp_groups):
                        p_idx = np.flatnonzero(ready & grp_mask)
                        if grp_i == 0 and fallback_pfsp:
                            fb_arr = np.asarray(fallback_pfsp, dtype=np.int64)
                            p_idx = np.concatenate([p_idx, fb_arr]) if p_idx.size else fb_arr
                        if p_idx.size > 0:
                            f_t = torch.from_numpy(obs["features"][p_idx]).to(self.device)
                            c_t = torch.from_numpy(obs["cards"][p_idx]).to(self.device)
                            m_t = torch.from_numpy(obs["action_mask"][p_idx]).to(self.device)
                            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                                p_act, _, _, _ = p_model.act(f_t, c_t, m_t, deterministic=False)
                            actions[p_idx] = p_act.cpu().numpy()
                elif self.cfg.ppo.pressure_opponents:
                    o_idx = np.flatnonzero(ready & self.opp_slot_mask)
                    if o_idx.size > 0:
                        games = {}
                        active_anchors = self.anchor_slot_mask[o_idx] if self.cfg.ppo.anchor_opponent else np.zeros_like(o_idx, dtype=bool)
                        for slot in o_idx[~active_anchors]:
                            game_index, seat = self.env.slot(int(slot))
                            if game_index not in games:
                                games[game_index] = self.env.game(game_index)
                            profile = "tempo" if (self.cfg.ppo.anchor_opponent or seat % 2) else "economy"
                            actions[slot] = pressure_action(
                                games[game_index],
                                seat,
                                obs["action_mask"][slot],
                                self.layout,
                                profile,
                                tiers=self.calibrated_tiers,
                            )
                        o_idx = o_idx[active_anchors]
                    if o_idx.size > 0 and opp_model is not None:
                        f_t = torch.from_numpy(obs["features"][o_idx]).to(self.device)
                        c_t = torch.from_numpy(obs["cards"][o_idx]).to(self.device)
                        m_t = torch.from_numpy(obs["action_mask"][o_idx]).to(self.device)
                        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                            o_act, _, _, _ = opp_model.act(f_t, c_t, m_t, deterministic=False)
                        actions[o_idx] = o_act.cpu().numpy()
                else:
                    for p_model, grp_mask in unique_pfsp_groups:
                        o_idx = np.flatnonzero(ready & grp_mask)
                        if o_idx.size > 0:
                            f_t = torch.from_numpy(obs["features"][o_idx]).to(self.device)
                            c_t = torch.from_numpy(obs["cards"][o_idx]).to(self.device)
                            m_t = torch.from_numpy(obs["action_mask"][o_idx]).to(self.device)
                            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                                o_act, _, _, _ = p_model.act(f_t, c_t, m_t, deterministic=False)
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

                # Track per-opponent placements for PFSP winrate update & observability
                o_mask_track = self.pfsp_slot_mask if mixed_strong else self.opp_slot_mask
                o_done = np.flatnonzero(dones & o_mask_track & remaining)
                for s in o_done:
                    pl = int(info["placement"][s])
                    if 1 <= pl <= 8:
                        opp_placements.append(pl)
                        sid = slot_pfsp_id.get(int(s), "")
                        if sid:
                            cohort_pfsp_places_by_id.setdefault(sid, []).append(pl)
                            pfsp_places_total.setdefault(sid, []).append(pl)

                if complete:
                    remaining &= ~dones
                    if not remaining.any():
                        break
                obs = self.env.observe()

            if complete and remaining.any():
                raise RuntimeError("Complete-episode batch reached its step limit before all games ended")
            if complete and self.buffer.orphan_terminals:
                raise RuntimeError("Complete-episode batch lost terminal attribution")

            if cohort_pfsp_places_by_id:
                cohort_l_places = self.buffer.completed_placements[cohort_learner_start:]
                if cohort_l_places:
                    for sid, places in cohort_pfsp_places_by_id.items():
                        pfsp_results.append((sid, cohort_l_places, places))

            if target_steps <= 0 or self.buffer.n_transitions >= target_steps or self._stop_requested:
                break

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
        for snap_id, c_l, c_o in pfsp_results:
            if not self.cfg.ppo.pressure_opponents or mixed_strong:
                self.league.record_result(snap_id, float(np.mean(c_l)), float(np.mean(c_o)))

        n_g = max(1, self.cfg.ppo.n_games)
        seat_mix = {
            "learner": int(self.learner_slot_mask.sum()) // n_g,
            "anchor": int(self.anchor_slot_mask.sum()) // n_g if (mixed_strong or self.cfg.ppo.anchor_opponent) else 0,
            "pfsp": (
                int(self.pfsp_slot_mask.sum()) // n_g
                if mixed_strong
                else (0 if self.cfg.ppo.pressure_opponents else int(self.opp_slot_mask.sum()) // n_g)
            ),
            "curve": (
                int(self.curve_slot_mask.sum()) // n_g
                if mixed_strong
                else (
                    (int(self.opp_slot_mask.sum()) - (int(self.anchor_slot_mask.sum()) if self.cfg.ppo.anchor_opponent else 0)) // n_g
                    if self.cfg.ppo.pressure_opponents
                    else 0
                )
            ),
            "native_bot": max(0, 8 - len(self.controlled)),
        }

        pfsp_opponents_sampled = [
            {
                "id": sid,
                "sha256": self.league.snapshot_digest(sid)[:12],
                "draws": count,
                "games": len(pfsp_places_total.get(sid, ())),
                "avg_place": round(float(np.mean(pfsp_places_total[sid])), 3)
                if pfsp_places_total.get(sid)
                else None,
            }
            for sid, count in sorted(pfsp_draw_counts.items())
        ]

        stats = {
            "rollout_s": round(elapsed, 3),
            "n_samples": int(batch.actions.shape[0]) if batch is not None else 0,
            "steps_per_sec": round((batch.actions.shape[0] if batch is not None else 0) / elapsed, 1),
            "episodes_done": len(l_places),
            "cohorts_collected": cohorts_collected,
            "seat_mix": seat_mix,
            "pfsp_pool_size": len(self.league.snapshots),
            "pfsp_opponents_sampled": pfsp_opponents_sampled,
            "train_avg_place": round(l_avg, 3) if l_places else None,
            "train_first_rate": round(float(np.mean([p == 1 for p in l_places])), 4) if l_places else None,
            "train_top4_rate": round(float(np.mean([p <= 4 for p in l_places])), 4) if l_places else None,
            "freeze_move_frac": round(n_freeze_move / max(1, n_learner_acts), 4),
            "loop_frac": round(n_loop_penalized / max(1, n_learner_acts), 4),
            "opponent_id": last_opp_id,
            "rollout_seed": first_rollout_seed,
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

                # Optional KL Anchor to previous stage checkpoint (with paper-aligned release schedule)
                akl_val = 0.0
                eff_kl = self._effective_kl_coef()
                if self.anchor_model is not None and eff_kl > 0:
                    with (
                        torch.no_grad(),
                        torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16),
                    ):
                        ref_logits, _, _ = self.anchor_model(f, c, m)
                    p_new = F.log_softmax(logits.float(), dim=-1)
                    p_ref = F.softmax(ref_logits.float(), dim=-1)
                    kl = F.kl_div(p_new, p_ref, reduction="batchmean")
                    loss = loss + eff_kl * kl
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
            "effective_kl_coef": round(self._effective_kl_coef(), 5),
        }

    def train(
        self,
        max_iterations: int | None = None,
        resume: str | Path | None = "auto",
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Run PPO + PFSP training loop with automatic checkpointing and metrics logging."""
        resumed = self.resume_if_available(resume)
        target_iters = max_iterations or self.cfg.ppo.total_iterations
        if not resumed:
            self._ensure_seed_pool_loaded()
        if not any(not s.pinned for s in self.league.snapshots):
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

            t_upd = time.perf_counter()
            upd_stats = self._ppo_update(batch)
            upd_s = round(time.perf_counter() - t_upd, 3)
            self.total_steps += int(batch.actions.shape[0])

            if self.iteration % self.cfg.ppo.snapshot_interval == 0 and (
                not self.cfg.ppo.pressure_opponents or self.cfg.ppo.opponent_mix == "mixed_strong"
            ):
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
                if self.cfg.ppo.update_best_from_eval and ev["avg_place"] < self.best_eval_place:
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
            should_archive = (
                self.iteration % self.cfg.ppo.save_interval == 0
                or self.iteration == target_iters
                or hit_step_budget
            )
            should_save_latest = should_archive or self.cfg.ppo.target_batch_steps > 0
            if should_save_latest:
                save_checkpoint(
                    self.ckpt_dir / "latest.pt",
                    self.model,
                    self.optimizer,
                    iteration=self.iteration,
                    total_steps=self.total_steps,
                    train_cfg=self.cfg,
                    metrics=record,
                    extra={
                        "league": self.league.state_dict(),
                        "anchor_digest": self._anchor_digest,
                        "seed_pool_digests": self._seed_pool_digests,
                    }
                    if self.cfg.ppo.complete_episode_batches
                    else None,
                )
            if should_archive:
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
