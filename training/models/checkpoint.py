"""Gate G2 version-checked atomic checkpoint saving/loading for Colab and local resume."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

import taverngym
from training.config import ModelConfig, TrainConfig
from training.data.obs_parser import ObsLayout
from training.models.entity_transformer import EntityTransformer


def current_engine_contract() -> dict[str, Any]:
    info = taverngym.build_info()
    return {
        "source_hash": info["source_hash"],
        "game_version": taverngym.game_version(),
        "server_rules_version": taverngym.server_rules_version(),
        "n_actions": taverngym.N_ACTIONS,
        "obs_floats": taverngym.OBS_FLOATS,
        "obs_cards": taverngym.OBS_CARDS,
        "n_cards": taverngym.N_CARDS,
    }


def current_card_ids() -> list[str]:
    """Return length-N_CARDS CardID lookup table (index 0 = empty, index cid+1 = CardID)."""
    ids = [""] * taverngym.N_CARDS
    for c in json.loads(taverngym.catalog_json()):
        idx = int(c["cid"]) + 1
        if 0 < idx < len(ids):
            ids[idx] = str(c.get("id", ""))
    return ids


def save_checkpoint(
    path: str | Path,
    model: EntityTransformer,
    optimizer: torch.optim.Optimizer | None = None,
    iteration: int = 0,
    total_steps: int = 0,
    train_cfg: TrainConfig | None = None,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write checkpoint (safe against Colab disconnects mid-write)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")

    payload = {
        "contract": current_engine_contract(),
        "card_ids": current_card_ids(),
        "model_config": asdict(model.cfg),
        "train_config": train_cfg.to_dict() if train_cfg is not None else None,
        "iteration": int(iteration),
        "total_steps": int(total_steps),
        "saved_at": time.time(),
        "metrics": metrics or {},
        "extra": extra or {},
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    strict_contract: bool = True,
) -> tuple[EntityTransformer, dict[str, Any]]:
    """Load checkpoint and enforce Gate G2 contract against active TavernGym binary."""
    payload = torch.load(path, map_location=device, weights_only=False)
    saved_contract = payload.get("contract") or {}
    live_contract = current_engine_contract()

    if strict_contract and saved_contract.get("source_hash") != live_contract["source_hash"]:
        raise RuntimeError(
            "Gate G2 contract violation: checkpoint was trained on TavernGym "
            f"source_hash={saved_contract.get('source_hash')} (patch {saved_contract.get('game_version')}), "
            f"but current runtime is source_hash={live_contract['source_hash']} "
            f"(patch {live_contract['game_version']}). Pass strict_contract=False only for distillation."
        )

    mcfg = ModelConfig(**payload["model_config"])
    layout = ObsLayout.from_engine()
    state = payload["model_state"]
    card_static = state["card_enc.card_static"]
    card_text = state.get("card_enc.card_text") if mcfg.use_text_emb else None
    if card_text is not None and card_text.shape[0] != card_static.shape[0]:
        card_text = None

    model = EntityTransformer(mcfg, layout, card_static, card_text).to(device)
    model.load_state_dict(state, strict=True)
    return model, payload
