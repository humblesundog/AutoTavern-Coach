"""Prepare and cache patch-bound card static features and rule-text embeddings."""

from __future__ import annotations

import argparse
import json

from training.data.card_features import prepare_card_table


def main() -> None:
    ap = argparse.ArgumentParser(description="Build TavernGym card feature cache")
    ap.add_argument("--out", default="data/card_features.pt")
    ap.add_argument("--text-encoder", default="hash", help="'hash' or a SentenceTransformer model name")
    ap.add_argument("--text-dim", type=int, default=128)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    payload = prepare_card_table(
        cache_path=args.out,
        text_encoder=args.text_encoder,
        text_dim=args.text_dim,
        force=args.force,
    )
    print(
        json.dumps(
            {
                "cache_path": args.out,
                "game_version": payload["game_version"],
                "source_hash": payload["source_hash"],
                "n_cards": payload["n_cards"],
                "static_shape": list(payload["static"].shape),
                "text_shape": list(payload["text_emb"].shape),
                "text_encoder": payload["text_encoder"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
