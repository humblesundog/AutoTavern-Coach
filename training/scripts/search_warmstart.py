"""Imitate paired rollout labels from a same-patch simulator strategy suite."""

from __future__ import annotations

import argparse
import hashlib
from itertools import chain
import json
from pathlib import Path

import numpy as np
import torch

import taverngym
from training.config import TrainConfig
from training.models.checkpoint import load_checkpoint, save_checkpoint
from training.scripts.video_decisions import _split_groups, read_rows as read_video_rows


def conditional_search_loss(logits: torch.Tensor, compared: torch.Tensor, acceptable: torch.Tensor) -> torch.Tensor:
    """Increase acceptable mass within the options the search actually compared."""
    normalizer = torch.logsumexp(logits.masked_fill(~compared, float("-inf")), dim=-1)
    accepted = torch.logsumexp(logits.masked_fill(~acceptable, float("-inf")), dim=-1)
    return (normalizer - accepted).mean()


def train(
    cases: Path,
    initial: Path,
    output: Path,
    *,
    seed: int,
    epochs: int,
    device: str,
    corrections: Path | None = None,
    demonstrations: Path | None = None,
    samples_per_epoch: int | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError(output)
    support = []
    compared_options = []
    observations = []
    engine_hash = taverngym.build_info()["source_hash"]
    case_seeds: set[int] = set()
    base_cases = 0
    demonstration_count = 0
    candidate_hash = None
    if corrections is not None:
        with initial.open("rb") as source:
            candidate_hash = hashlib.file_digest(source, "sha256").hexdigest()
    base_rows = _read_cases(cases, False)
    extra_rows = _read_cases(corrections, True) if corrections is not None else ()
    demo_rows = _read_demonstrations(demonstrations) if demonstrations is not None else ()
    for row, is_correction in chain(base_rows, extra_rows, demo_rows):
        if is_correction is None:
            demonstration_count += 1
        elif row["seed"] in case_seeds:
            raise ValueError("Repeated simulator seed in training cases")
        else:
            case_seeds.add(row["seed"])
        if is_correction is True:
            if row.get("candidate_model_sha256") != candidate_hash or row.get("kind") != "correction":
                raise ValueError("Correction cases must come from the initial checkpoint")
        elif is_correction is False:
            base_cases += 1
        if row["source_hash"] != engine_hash:
            raise ValueError("Search labels do not match the current engine")
        game = taverngym.Game.from_json(json.dumps(row["state"]))
        legal = np.frombuffer(game.legal_mask(row["seat"]), dtype=np.uint8).astype(bool)
        label = np.zeros_like(legal)
        label[row["acceptable"]] = True
        compared = np.zeros_like(legal)
        compared[row["actions"]] = True
        if not label.any() or (label & ~compared).any() or (compared & ~legal).any():
            raise ValueError("Search labels must be nonempty and contained in legal compared actions")
        compared_options.append(compared)
        features, cards = game.observe(row["seat"])
        observations.append((
            np.frombuffer(features, dtype="<f4"),
            np.frombuffer(cards, dtype="<i4"), legal,
        ))
        support.append(label)
    if len(support) < 2:
        raise ValueError("At least two independent labelled cases are required")
    correction_count = len(support) - base_cases - demonstration_count
    if corrections is not None and (not base_cases or not correction_count):
        raise ValueError("Both the general and correction datasets must contain cases")

    model, checkpoint = load_checkpoint(initial, device="cpu")
    model.to(device)
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    obs = tuple(torch.from_numpy(np.stack(items)) for items in zip(*observations))
    labels = torch.from_numpy(np.stack(support))
    candidates = torch.from_numpy(np.stack(compared_options))
    # Cache the original distribution for a small trust penalty. It leaves the
    # teacher free to distinguish compared actions without treating every other
    # action as a demonstrated mistake.
    reference = []
    with torch.no_grad():
        for batch in zip(*(tensor.split(64) for tensor in obs), strict=True):
            logits, _, _ = model(*(tensor.to(device) for tensor in batch))
            reference.append(torch.softmax(logits, dim=-1).cpu())
    reference_probs = torch.cat(reference)
    model.train()

    losses = []
    sampled_total = 0
    sampled_demonstrations = 0
    indices = torch.arange(len(labels))
    for _ in range(epochs):
        order = indices
        if correction_count:
            n_extra = min(base_cases // 2, 5 * correction_count)
            extra = torch.randint(base_cases, base_cases + correction_count, size=(n_extra,), generator=rng)
            order = torch.cat((indices, extra))
        shuffled = order[torch.randperm(len(order), generator=rng)]
        if samples_per_epoch is not None:
            if not 1 <= samples_per_epoch <= len(shuffled):
                raise ValueError("Sample budget must be positive and cannot exceed the epoch pool")
            shuffled = shuffled[:samples_per_epoch]
        for idx in shuffled.split(64):
            sampled_total += len(idx)
            sampled_demonstrations += int((idx >= base_cases + correction_count).sum())
            features, cards, legal = (tensor[idx].to(device) for tensor in obs)
            acceptable = labels[idx].to(device)
            logits, _, _ = model(features, cards, legal)
            compared = candidates[idx].to(device)
            search_loss = conditional_search_loss(logits, compared, acceptable)
            logp = torch.log_softmax(logits, dim=-1)
            anchor = torch.nn.functional.kl_div(logp, reference_probs[idx].to(device), reduction="batchmean")
            loss = search_loss + 0.1 * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))

    cfg = TrainConfig.from_dict(checkpoint["train_config"]) if checkpoint.get("train_config") else None
    metrics = {"search_cases": len(labels), "correction_cases": correction_count,
               "demonstration_cases": demonstration_count,
               "sampled_decisions": sampled_total, "sampled_demonstrations": sampled_demonstrations,
               "search_epochs": epochs, "optimizer_steps": len(losses), "search_loss": losses[-1]}
    save_checkpoint(output, model, train_cfg=cfg, metrics=metrics, extra={
        "search_labels": str(cases),
        "correction_labels": str(corrections) if corrections is not None else None,
        "video_demonstrations": str(demonstrations) if demonstrations is not None else None,
        "samples_per_epoch": samples_per_epoch,
        "initial_checkpoint": str(initial),
        "search_seed": seed,
        "search_objective": "conditional_candidate_mass",
        "anchor_coefficient": 0.1,
    })
    return metrics


def _read_cases(path: Path, is_correction: bool):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line), is_correction


def _read_demonstrations(path: Path):
    seen = set()
    splits = {}
    for _, row in read_video_rows(path):
        _split_groups(splits, row)
        if row["status"] != "verified" or row["split"] != "train" or row["scope"] == "positioning":
            continue
        if len(row["compared_actions"]) < 2:
            continue
        key = row["source"], row["match_id"], row["before_ms"]
        if key in seen:
            raise ValueError("Repeated video decision in training cases")
        seen.add(key)
        yield {**row, "actions": row["compared_actions"], "acceptable": [row["observed_action"]]}, None
    if not seen:
        raise ValueError("Video dataset contains no verified training decisions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--init", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=37_210)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--corrections", type=Path, help="Mix confirmed correction cases into the general search corpus")
    parser.add_argument("--demonstrations", type=Path, help="Also imitate verified video decisions from the train split")
    parser.add_argument("--samples-per-epoch", type=int, help="Match optimizer budgets when comparing different data pools")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    print(json.dumps(train(args.cases, args.init, args.out, seed=args.seed, epochs=args.epochs,
                           device=args.device, corrections=args.corrections, demonstrations=args.demonstrations,
                           samples_per_epoch=args.samples_per_epoch)))


if __name__ == "__main__":
    main()
