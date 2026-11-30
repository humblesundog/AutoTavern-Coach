"""Build and cache patch-bound card static features and rule-text embeddings for TavernGym."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

import taverngym

_TOKEN_RE = re.compile(r"[a-z0-9_+#-]+")


def load_card_static() -> torch.Tensor:
    """Return [N_CARDS, static_dim] float32 normalized static card feature matrix (row 0 = empty)."""
    cols, raw = taverngym.card_static()
    arr = np.frombuffer(raw, dtype="<f4").reshape(-1, cols).copy()
    # Normalize continuous numeric columns (indices 10..15: tier, atk, hp, cost, armor; and last col: quest_goal)
    scales = np.ones(cols, dtype=np.float32)
    scales[10] = 6.0  # tier
    scales[11] = 10.0  # atk
    scales[12] = 10.0  # hp
    scales[13] = 10.0  # cost
    scales[14] = 20.0  # armor
    scales[-1] = 10.0  # quest_goal
    arr = arr / scales
    arr[0] = 0.0
    return torch.from_numpy(arr)


def _hash_text_embeddings(texts: list[str], dim: int = 128) -> torch.Tensor:
    """Zero-dependency signed feature-hashing embedding of card rule text (L2-normalized)."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row, txt in enumerate(texts):
        if not txt:
            continue
        tokens = _TOKEN_RE.findall(txt.lower())
        if not tokens:
            continue
        # Unigrams + bigrams capture keyword phrases like "end of turn", "divine shield", "tavern spell"
        grams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for g in grams:
            h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            v = int.from_bytes(h, "little")
            idx = v % dim
            sign = 1.0 if ((v >> 63) & 1) == 0 else -1.0
            mat[row, idx] += sign
        norm = np.linalg.norm(mat[row])
        if norm > 0:
            mat[row] /= norm
    return torch.from_numpy(mat)


def _sentence_transformer_embeddings(texts: list[str], model_name: str) -> torch.Tensor:
    from sentence_transformers import SentenceTransformer  # type: ignore

    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    arr = np.asarray(emb, dtype=np.float32)
    arr[0] = 0.0
    return torch.from_numpy(arr)


def build_card_texts() -> list[str]:
    """Return list of length N_CARDS (index 0 = empty, index cid+1 = card rule text)."""
    catalog = json.loads(taverngym.catalog_json())
    texts = [""] * taverngym.N_CARDS
    for c in catalog:
        idx = int(c["cid"]) + 1
        if 0 < idx < len(texts):
            races = " ".join(c.get("races") or [])
            texts[idx] = f"{c.get('kind', '')} {races} {c.get('name', '')}: {c.get('text', '')}".strip()
    return texts


def prepare_card_table(
    cache_path: str | Path = "data/card_features.pt",
    text_encoder: str = "hash",
    text_dim: int = 128,
    force: bool = False,
) -> dict:
    """Build or load cached card feature tensors bound to the active TavernGym source_hash."""
    path = Path(cache_path)
    build = taverngym.build_info()
    source_hash = build["source_hash"]
    game_version = taverngym.game_version()

    if path.is_file() and not force:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("source_hash") == source_hash
            and payload.get("n_cards") == taverngym.N_CARDS
            and payload.get("text_encoder") == text_encoder
            and (text_encoder != "hash" or payload["text_emb"].shape[1] == text_dim)
        ):
            return payload

    static = load_card_static()
    texts = build_card_texts()
    used_encoder = text_encoder
    if text_encoder == "hash":
        text_emb = _hash_text_embeddings(texts, dim=text_dim)
    else:
        try:
            text_emb = _sentence_transformer_embeddings(texts, text_encoder)
        except Exception:
            used_encoder = "hash"
            text_emb = _hash_text_embeddings(texts, dim=text_dim)

    payload = {
        "source_hash": source_hash,
        "game_version": game_version,
        "server_rules_version": taverngym.server_rules_version(),
        "n_cards": taverngym.N_CARDS,
        "static": static,  # [N_CARDS, 66]
        "text_emb": text_emb,  # [N_CARDS, text_dim]
        "text_encoder": used_encoder,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload
