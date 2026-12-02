from dataclasses import asdict, replace

import pytest
import torch

from training.config import ModelConfig
from training.data.obs_parser import ObsLayout
from training.models import checkpoint
from training.models.entity_transformer import EntityTransformer
from training.scripts import transfer_weights


PROJECTIONS = [
    ("board_proj.weight", 31, 32, (20,)),
    ("opp_minion_proj.weight", 31, 32, (20,)),
    ("hand_proj.weight", 40, 41, (29,)),
    ("shop_proj.weight", 40, 41, (29,)),
    ("choice_proj.weight", 40, 41, (29,)),
    ("card_enc.static_proj.weight", 66, 67, (49,)),
    ("card_enc.static_proj.weight", 66, 68, (49, 61)),
]


@pytest.mark.parametrize("key,old_cols,new_cols,insertions", PROJECTIONS)
def test_projection_remaps_exact_columns(key, old_cols, new_cols, insertions):
    source = torch.arange(1, 1 + 3 * old_cols, dtype=torch.float64).reshape(3, old_cols)
    kept = [col for col in range(new_cols) if col not in insertions]
    for name in (key, f"module.model.{key}"):
        result = transfer_weights._remap_projection_weight(name, source, (3, new_cols))
        assert result is not None
        assert result.dtype == source.dtype
        assert torch.count_nonzero(result[:, insertions]) == 0
        assert torch.equal(result[:, kept], source)


def test_unknown_projection_changes_are_rejected():
    source = torch.ones(3, 31)
    remap = transfer_weights._remap_projection_weight
    assert remap("board_proj.weight", source, (3, 35)) is None
    assert remap("board_proj.weight", source, (4, 32)) is None
    assert remap("hand_proj.weight", source, (3, 32)) is None
    assert remap("fake_board_proj.weight", source, (3, 32)) is None
    assert remap("board_proj.weight", source[0], (3, 32)) is None


def _layout_with_widths(layout, minion_f, item_f):
    minion_slots = layout.n_board * (1 + layout.n_opp)
    item_slots = layout.n_hand + layout.n_shop + layout.n_choice
    return replace(
        layout,
        minion_f=minion_f,
        item_f=item_f,
        obs_floats=layout.global_scalar_dim + layout.n_opp * layout.opp_f
        + minion_slots * minion_f + item_slots * item_f,
    )


def _insert_zero_column(values, col):
    return torch.cat((values[..., :col], torch.zeros_like(values[..., :1]), values[..., col:]), dim=-1)


@pytest.mark.parametrize("new_minion_f", [32, 35])
def test_checkpoint_transfer_with_real_entity_transformers(tmp_path, monkeypatch, new_minion_f):
    torch.manual_seed(372)
    current_layout = ObsLayout.from_engine()
    old_layout = _layout_with_widths(current_layout, 31, 40)
    new_layout = _layout_with_widths(current_layout, new_minion_f, 41)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, card_id_dim=16, use_text_emb=False)
    old_static = torch.randn(100, 66)
    new_static = torch.randn(120, 67)
    # Rotate the surviving card IDs to exercise alignment by ID across new indices.
    new_to_old = [0, 99, *range(1, 99)]
    new_static[:100] = _insert_zero_column(old_static[new_to_old], 49)
    old_ids = [""] + [f"card_{idx}" for idx in range(1, 100)]
    new_ids = [old_ids[idx] for idx in new_to_old] + [f"new_card_{idx}" for idx in range(100, 120)]
    old_model = EntityTransformer(cfg, old_layout, old_static).eval()
    source_hash = "synthetic-37.2"
    monkeypatch.setattr(ObsLayout, "from_engine", classmethod(lambda cls: new_layout))
    monkeypatch.setattr(transfer_weights, "prepare_card_table", lambda **kwargs: {"static": new_static})
    monkeypatch.setattr(transfer_weights, "current_card_ids", lambda: new_ids)
    monkeypatch.setattr(checkpoint, "current_card_ids", lambda: new_ids)
    contract = {
        **checkpoint.current_engine_contract(),
        "source_hash": source_hash,
        "game_version": "37.2",
        "n_cards": len(new_ids),
        "obs_floats": new_layout.obs_floats,
    }
    monkeypatch.setattr(checkpoint, "current_engine_contract", lambda: contract)
    monkeypatch.setattr(transfer_weights, "current_engine_contract", lambda: contract)

    src = tmp_path / "old.pt"
    dst = tmp_path / "new.pt"
    torch.save({
        "contract": {"game_version": "37.0.2"},
        "model_config": asdict(cfg),
        "model_state": old_model.state_dict(),
        "card_ids": old_ids,
    }, src)
    result = transfer_weights.transfer_checkpoint_weights(src, dst)
    if new_minion_f == 35:
        assert set(result["skipped_tensors"]) == {"board_proj.weight", "opp_minion_proj.weight"}
        assert not set(result["skipped_tensors"]) & set(result["remapped_tensors"])
        return

    assert result["skipped_tensors"] == []
    assert set(result["remapped_tensors"]) == {key for key, *_ in PROJECTIONS}
    assert result["alignment_mode"] == "card_id"
    assert result["aligned_cards"] == 99
    new_model, payload = checkpoint.load_checkpoint(dst)
    new_model.eval()
    assert payload["contract"]["source_hash"] == source_hash
    assert payload["card_ids"] == new_ids

    old_features = torch.rand(2, old_layout.obs_floats)
    old_cards = torch.randint(1, 100, (2, old_layout.obs_cards))
    old_obs = old_layout.parse(old_features, old_cards)
    feature_insertions = {
        "board_f": 20, "hand_f": 29, "shop_f": 29, "choice_f": 29, "opp_board_f": 20,
    }
    new_features = torch.cat([
        (_insert_zero_column(values, feature_insertions[key]) if key in feature_insertions else values)
        .flatten(start_dim=1)
        for key, values in old_obs.items() if key.endswith("_f")
    ], dim=1)
    new_cards = torch.argsort(torch.tensor(new_to_old))[old_cards]
    action_mask = torch.ones(2, old_layout.n_actions, dtype=torch.bool)
    with torch.inference_mode():
        old_logits, old_value, _ = old_model(old_features, old_cards, action_mask)
        new_logits, new_value, _ = new_model(new_features, new_cards, action_mask)
    assert torch.allclose(old_logits, new_logits, atol=1e-6)
    assert torch.allclose(old_value, new_value, atol=1e-6)
