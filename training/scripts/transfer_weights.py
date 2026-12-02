"""Cross-patch weight transfer for AutoTavern EntityTransformer checkpoints.

When Battlegrounds receives a new patch (`N_CARDS` or `source_hash` changes), Gate G2
blocks direct loading of old checkpoints to prevent silent CardID misalignment.
This utility transfers all compatible backbone/head weights into a fresh model bound
to the active TavernGym patch and aligns surviving CardID embeddings by CardID string.

Usage:
    python -m training.scripts.transfer_weights --src runs/old/latest.pt --out runs/new/migrated.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from training.config import ModelConfig
from training.data.card_features import prepare_card_table
from training.data.obs_parser import ObsLayout
from training.models.checkpoint import current_card_ids, current_engine_contract, save_checkpoint
from training.models.entity_transformer import EntityTransformer


def _load_old_card_id_map(payload: dict[str, Any], old_catalog_index: str | Path | None) -> dict[str, int] | None:
    if isinstance(payload.get("card_ids"), list) and payload["card_ids"]:
        return {cid: idx for idx, cid in enumerate(payload["card_ids"]) if cid}
    if old_catalog_index is not None:
        cat_path = Path(old_catalog_index)
        if not cat_path.is_file():
            raise FileNotFoundError(f"Old catalog index not found: {cat_path}")
        raw = json.loads(cat_path.read_text(encoding="utf-8"))
        cards = raw.get("cards", raw) if isinstance(raw, dict) else {}
        mapping: dict[str, int] = {}
        if isinstance(cards, dict):
            for cid, info in cards.items():
                if isinstance(info, dict) and info.get("cid") is not None:
                    mapping[str(cid)] = int(info["cid"]) + 1
        if not mapping:
            raise ValueError(f"Old catalog index contains no valid CardID->cid entries: {cat_path}")
        return mapping
    return None


_PROJECTION_INSERTIONS = {
    "board_proj.weight": {(31, 32): (20,)},
    "opp_minion_proj.weight": {(31, 32): (20,)},
    "hand_proj.weight": {(40, 41): (29,)},
    "shop_proj.weight": {(40, 41): (29,)},
    "choice_proj.weight": {(40, 41): (29,)},
    "card_enc.static_proj.weight": {(66, 67): (49,), (66, 68): (49, 61)},
}


def _remap_projection_weight(
    key: str, src: torch.Tensor, dst_shape: tuple[int, ...],
) -> torch.Tensor | None:
    """Insert zero columns at the Patch 37.2 Resilient and optional Mission positions."""
    if src.ndim != 2 or len(dst_shape) != 2 or src.shape[0] != dst_shape[0]:
        return None
    for projection, layouts in _PROJECTION_INSERTIONS.items():
        if key == projection or key.endswith("." + projection):
            break
    else:
        return None
    insertions = layouts.get((src.shape[1], dst_shape[1]))
    if insertions is None:
        return None

    dst = src.new_zeros(dst_shape)
    src_start = dst_start = 0
    for dst_col in insertions:
        src_end = src_start + dst_col - dst_start
        dst[:, dst_start:dst_col] = src[:, src_start:src_end]
        src_start, dst_start = src_end, dst_col + 1
    dst[:, dst_start:] = src[:, src_start:]
    return dst


def transfer_checkpoint_weights(
    src_ckpt: str | Path,
    out_ckpt: str | Path,
    card_cache_path: str | Path = "data/card_features.pt",
    old_catalog_index: str | Path | None = None,
) -> dict[str, Any]:
    """Migrate a checkpoint from an older patch to the active TavernGym engine contract."""
    src_path = Path(src_ckpt)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {src_path}")

    payload = torch.load(src_path, map_location="cpu", weights_only=False)
    old_contract = payload.get("contract") or {}
    old_state: dict[str, torch.Tensor] = payload["model_state"]
    mcfg = ModelConfig(**payload["model_config"])

    layout = ObsLayout.from_engine()
    card_table = prepare_card_table(cache_path=card_cache_path)
    new_model = EntityTransformer(
        mcfg,
        layout,
        card_table["static"],
        card_table["text_emb"] if mcfg.use_text_emb else None,
    )
    new_state = new_model.state_dict()

    # Never overwrite the new patch's static/text feature buffers with old patch data
    buffer_keys = {"card_enc.card_static", "card_enc.card_text"}
    transferred = 0
    skipped: list[str] = []
    remapped: list[str] = []
    aligned_cards = 0
    new_cards = 0
    alignment_mode = "none"

    for key, target_tensor in new_state.items():
        if key in buffer_keys:
            continue
        if key == "card_enc.id_emb.weight" and key in old_state:
            old_emb = old_state[key]
            if old_emb.shape[1] == target_tensor.shape[1]:
                updated = target_tensor.clone()
                updated[0].copy_(old_emb[0])
                old_id_to_idx = _load_old_card_id_map(payload, old_catalog_index)
                if old_id_to_idx is not None:
                    alignment_mode = "card_id"
                    new_card_ids = current_card_ids()
                    for new_idx, cid in enumerate(new_card_ids):
                        if new_idx == 0 or not cid:
                            continue
                        old_idx = old_id_to_idx.get(cid)
                        if old_idx is not None and 0 < old_idx < old_emb.shape[0]:
                            updated[new_idx].copy_(old_emb[old_idx])
                            aligned_cards += 1
                        else:
                            new_cards += 1
                else:
                    alignment_mode = "index_fallback"
                    n_copy = min(old_emb.shape[0], target_tensor.shape[0])
                    updated[:n_copy].copy_(old_emb[:n_copy])
                    aligned_cards = max(0, n_copy - 1)
                    new_cards = max(0, target_tensor.shape[0] - n_copy)
                new_state[key] = updated
                transferred += 1
                continue
        src_tensor = old_state.get(key)
        if src_tensor is not None and src_tensor.shape == target_tensor.shape:
            new_state[key] = src_tensor.to(dtype=target_tensor.dtype)
            transferred += 1
            continue
        if src_tensor is not None:
            remapped_tensor = _remap_projection_weight(key, src_tensor, tuple(target_tensor.shape))
            if remapped_tensor is not None:
                new_state[key] = remapped_tensor.to(dtype=target_tensor.dtype)
                remapped.append(key)
                transferred += 1
                continue
        skipped.append(key)

    new_model.load_state_dict(new_state, strict=True)
    saved_path = save_checkpoint(
        out_ckpt,
        new_model,
        iteration=0,
        total_steps=0,
        extra={
            "transferred_from": str(src_path),
            "source_patch": old_contract.get("game_version", "unknown"),
            "source_hash_prev": old_contract.get("source_hash", "unknown"),
            "alignment_mode": alignment_mode,
            "aligned_cards": aligned_cards,
            "new_cards": new_cards,
        },
    )
    live_contract = current_engine_contract()
    return {
        "out_ckpt": str(saved_path),
        "old_patch": old_contract.get("game_version", "unknown"),
        "new_patch": live_contract["game_version"],
        "new_source_hash": live_contract["source_hash"],
        "transferred_tensors": transferred,
        "skipped_tensors": skipped,
        "remapped_tensors": remapped,
        "alignment_mode": alignment_mode,
        "aligned_cards": aligned_cards,
        "new_cards": new_cards,
        "params": new_model.count_parameters(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Transfer EntityTransformer weights across Battlegrounds patches.")
    ap.add_argument("--src", required=True, help="Source .pt checkpoint from an older patch")
    ap.add_argument("--out", required=True, help="Output migrated .pt checkpoint path")
    ap.add_argument("--card-cache", default="data/card_features.pt")
    ap.add_argument("--old-catalog", default=None, help="Optional old patch card_catalog_index.json")
    args = ap.parse_args()

    res = transfer_checkpoint_weights(
        src_ckpt=args.src,
        out_ckpt=args.out,
        card_cache_path=args.card_cache,
        old_catalog_index=args.old_catalog,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
