"""Entity Transformer with Pointer Action Head, Value Head, and 8-way Placement Head for TavernGym.

Architecture highlights:
- Dynamically parses TavernGym observations via ObsLayout into 1 Global + 56 Entity Tokens:
  Board(7) + Hand(10) + Shop(8) + Choice(16) + Opponents(7) + OwnedTrinkets(8) = 56 entities.
- Shared CardEncoder fuses learnable card-ID embedding + normalized card_static (67 dims)
  + frozen rule-text embedding for strong cross-card and cross-patch generalization.
- Pre-LN Transformer blocks with RMSNorm, SwiGLU FFN, and PyTorch SDPA (FlashAttention-ready).
- PointerActionHead maps all 245 discrete actions directly to their corresponding entity tokens
  and applies exact legality masking (-1e9).
- Default standard_18m config (d=384, 8 layers, 8 heads, d_ff=1280) is ~18M parameters,
  fitting comfortably in ~3.5GB BF16 VRAM on RTX 4060 and ~7GB on Colab L4.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.config import ModelConfig
from training.data.obs_parser import ObsLayout

MASK_NEG_INF = -1e9


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq, dim)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class CardEncoder(nn.Module):
    """Fuses learnable card ID embedding + static numeric table + frozen rule-text embedding."""

    def __init__(
        self,
        card_static: torch.Tensor,
        card_text_emb: torch.Tensor | None,
        cfg: ModelConfig,
    ):
        super().__init__()
        n_cards, static_dim = card_static.shape
        self.n_cards = n_cards
        self.register_buffer("card_static", card_static.float(), persistent=True)
        self.id_emb = nn.Embedding(n_cards, cfg.card_id_dim, padding_idx=0)
        self.id_proj = nn.Linear(cfg.card_id_dim, cfg.d_model, bias=False)
        self.static_proj = nn.Linear(static_dim, cfg.d_model, bias=False)

        self.use_text = cfg.use_text_emb and card_text_emb is not None
        if self.use_text and card_text_emb is not None:
            self.register_buffer("card_text", card_text_emb.float(), persistent=True)
            self.text_proj = nn.Linear(card_text_emb.shape[1], cfg.d_model, bias=False)
        else:
            self.register_buffer("card_text", torch.zeros(1, 1), persistent=False)
            self.text_proj = None

        self.norm = RMSNorm(cfg.d_model)

    def forward(self, card_ids: torch.Tensor) -> torch.Tensor:
        ids = card_ids.long().clamp(0, self.n_cards - 1)
        out = self.id_proj(self.id_emb(ids)) + self.static_proj(self.card_static[ids])
        if self.use_text and self.text_proj is not None:
            out = out + self.text_proj(self.card_text[ids])
        # Keep empty slot (id == 0) zeroed cleanly
        present = (ids != 0).unsqueeze(-1).to(out.dtype)
        return self.norm(out) * present


class EntityTransformer(nn.Module):
    """Full TavernAgent-style Entity Transformer with Pointer Action, Value, and Placement Heads."""

    def __init__(
        self,
        cfg: ModelConfig,
        layout: ObsLayout,
        card_static: torch.Tensor,
        card_text_emb: torch.Tensor | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.layout = layout
        d = cfg.d_model

        self.card_enc = CardEncoder(card_static, card_text_emb, cfg)

        # Zone-specific projections into shared d_model
        self.global_proj = nn.Sequential(nn.Linear(layout.global_scalar_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.global_card_pos = nn.Parameter(torch.randn(1, layout.global_card_count, d) * 0.02)

        self.board_proj = nn.Linear(layout.minion_f, d)
        self.hand_proj = nn.Linear(layout.item_f, d)
        self.shop_proj = nn.Linear(layout.item_f, d)
        self.choice_proj = nn.Linear(layout.item_f, d)
        self.opp_proj = nn.Linear(layout.opp_f, d)
        self.opp_minion_proj = nn.Linear(layout.minion_f, d)
        self.opp_board_attn_q = nn.Linear(d, 1)

        # Zone type embeddings (0:global, 1:board, 2:hand, 3:shop, 4:choice, 5:opp, 6:trinket)
        self.zone_emb = nn.Embedding(7, d)
        self.board_pos = nn.Parameter(torch.randn(1, layout.n_board, d) * 0.02)
        self.hand_pos = nn.Parameter(torch.randn(1, layout.n_hand, d) * 0.02)
        self.shop_pos = nn.Parameter(torch.randn(1, layout.n_shop, d) * 0.02)
        self.choice_pos = nn.Parameter(torch.randn(1, layout.n_choice, d) * 0.02)
        self.opp_pos = nn.Parameter(torch.randn(1, layout.n_opp, d) * 0.02)
        self.opp_board_pos = (
            nn.Parameter(torch.zeros(1, 1, layout.n_board, d))
            if cfg.opponent_slot_encoding else None
        )
        self.trinket_pos = nn.Parameter(torch.randn(1, layout.n_trinkets, d) * 0.02)

        # Transformer trunk
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(d)

        # ---- Pointer Action Head (all 245 discrete actions)
        # Global actions: 0..8 (EndTurn, Refresh, Freeze, Upgrade, HeroPower(0..1), DarkGift, Cancel)
        self.global_act_head = nn.Linear(d, layout.a_buy)

        # Single-entity pointer heads conditioned on global context
        self.buy_head = nn.Linear(2 * d, 1)
        self.sell_head = nn.Linear(2 * d, 1)
        self.activate_head = nn.Linear(2 * d, 1)
        self.choose_head = nn.Linear(2 * d, 1)

        # Bilinear pointer heads for pairwise actions: Play(10x8), Magnetize(10x7), Move(7x7)
        ptr_d = max(64, d // 2)
        self.ptr_scale = 1.0 / math.sqrt(ptr_d)
        self.play_slot_emb = nn.Parameter(torch.randn(1, layout.n_pos, d) * 0.02)
        self.play_slot_ctx = nn.Linear(2 * d, d)
        self.play_q = nn.Linear(d, ptr_d, bias=False)
        self.play_k = nn.Linear(d, ptr_d, bias=False)

        self.mag_q = nn.Linear(d, ptr_d, bias=False)
        self.mag_k = nn.Linear(d, ptr_d, bias=False)

        self.move_q = nn.Linear(d, ptr_d, bias=False)
        self.move_k = nn.Linear(d, ptr_d, bias=False)

        # ---- Value & Placement heads
        self.value_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.placement_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 8))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
        # Small output head init for stable initial PPO entropy
        nn.init.orthogonal_(self.global_act_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.orthogonal_(self.placement_head[-1].weight, gain=0.1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _build_tokens(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Build [B, 57, d_model] entity tokens and [B, 57] bool key-presence mask."""
        bsz = obs["global_f"].shape[0]
        device = obs["global_f"].device

        # 0. Global token (1): fuses global scalars + global cards (hero, powers, deity, quests, secrets)
        g_cards = self.card_enc(obs["global_c"]) + self.global_card_pos
        g_card_mask = (obs["global_c"] != 0).unsqueeze(-1).to(g_cards.dtype)
        g_card_sum = (g_cards * g_card_mask).sum(dim=1) / g_card_mask.sum(dim=1).clamp(min=1.0)
        tok_global = (self.global_proj(obs["global_f"]) + g_card_sum).unsqueeze(1) + self.zone_emb.weight[0]
        mask_global = torch.ones((bsz, 1), dtype=torch.bool, device=device)

        # 1. Board tokens (7)
        tok_board = (
            self.board_proj(obs["board_f"])
            + self.card_enc(obs["board_c"])
            + self.board_pos
            + self.zone_emb.weight[1]
        )
        mask_board = obs["board_f"][:, :, 0] > 0.5

        # 2. Hand tokens (10)
        tok_hand = (
            self.hand_proj(obs["hand_f"])
            + self.card_enc(obs["hand_c"])
            + self.hand_pos
            + self.zone_emb.weight[2]
        )
        mask_hand = obs["hand_f"][:, :, 0] > 0.5

        # 3. Shop tokens (8)
        tok_shop = (
            self.shop_proj(obs["shop_f"])
            + self.card_enc(obs["shop_c"])
            + self.shop_pos
            + self.zone_emb.weight[3]
        )
        mask_shop = obs["shop_f"][:, :, 0] > 0.5

        # 4. Pending Choice tokens (16)
        tok_choice = (
            self.choice_proj(obs["choice_f"])
            + self.card_enc(obs["choice_c"])
            + self.choice_pos
            + self.zone_emb.weight[4]
        )
        mask_choice = (obs["choice_f"][:, :, 0] > 0.5) | (obs["choice_c"] != 0)

        # 5. Opponent tokens (7): public opp_f + opp_hero + attention-pooled last-seen board(7)
        opp_minions = self.opp_minion_proj(obs["opp_board_f"]) + self.card_enc(obs["opp_board_c"])
        if self.opp_board_pos is not None:
            opp_minions = opp_minions + self.opp_board_pos
        opp_m_mask = obs["opp_board_f"][:, :, :, 0] > 0.5  # [B, 7, 7]
        attn_logits = self.opp_board_attn_q(opp_minions).squeeze(-1)  # [B, 7, 7]
        attn_logits = attn_logits.masked_fill(~opp_m_mask, -1e4)
        attn_w = torch.softmax(attn_logits, dim=-1) * opp_m_mask.to(opp_minions.dtype)
        opp_board_vec = (opp_minions * attn_w.unsqueeze(-1)).sum(dim=2)  # [B, 7, d]
        tok_opp = (
            self.opp_proj(obs["opp_f"])
            + self.card_enc(obs["opp_hero_c"])
            + opp_board_vec
            + self.opp_pos
            + self.zone_emb.weight[5]
        )
        mask_opp = obs["opp_f"][:, :, 0] > 0.5

        # 6. Owned Trinket tokens (8)
        tok_trinket = self.card_enc(obs["trinket_c"]) + self.trinket_pos + self.zone_emb.weight[6]
        mask_trinket = obs["trinket_c"] != 0

        tokens = torch.cat(
            [tok_global, tok_board, tok_hand, tok_shop, tok_choice, tok_opp, tok_trinket], dim=1
        )
        present = torch.cat(
            [mask_global, mask_board, mask_hand, mask_shop, mask_choice, mask_opp, mask_trinket], dim=1
        )
        return tokens, present

    def forward(
        self,
        features: torch.Tensor,
        cards: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (masked_logits [B, 245], value [B], placement_logits [B, 8])."""
        obs = self.layout.parse(features, cards)
        tokens, present = self._build_tokens(obs)

        # Build SDPA additive attention mask: [B, 1, 1, S] so padded empty slots are ignored as keys
        # Global token (index 0) is always present so softmax never sees all -inf.
        attn_mask = present[:, None, None, :]  # bool mask: True = attend
        x = tokens
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        x = self.final_norm(x)

        L = self.layout
        i = 0
        h_global = x[:, i]
        i += 1
        h_board = x[:, i : i + L.n_board]
        i += L.n_board
        h_hand = x[:, i : i + L.n_hand]
        i += L.n_hand
        h_shop = x[:, i : i + L.n_shop]
        i += L.n_shop
        h_choice = x[:, i : i + L.n_choice]
        i += L.n_choice

        # ---- Assemble 245 action logits in exact actions.rs order
        # 0..8: Global
        logits_global = self.global_act_head(h_global)

        # Helper for entity-conditioned-on-global heads
        def single_ptr(head: nn.Linear, h_zone: torch.Tensor) -> torch.Tensor:
            g_exp = h_global.unsqueeze(1).expand(-1, h_zone.shape[1], -1)
            return head(torch.cat([h_zone, g_exp], dim=-1)).squeeze(-1)

        logits_buy = single_ptr(self.buy_head, h_shop)  # 8..16
        logits_sell = single_ptr(self.sell_head, h_board)  # 16..23
        logits_act = single_ptr(self.activate_head, h_board)  # 23..30
        logits_choose = single_ptr(self.choose_head, h_choice)  # 30..46

        # 46..126: Play(hand 0..10, pos 0..8) — position slot fuses left/right neighbor board tokens
        bsz, _, d = h_board.shape
        zero_pad = torch.zeros((bsz, 1, d), device=h_board.device, dtype=h_board.dtype)
        left_ctx = torch.cat([zero_pad, h_board], dim=1)  # [B, 8, d]
        right_ctx = torch.cat([h_board, zero_pad], dim=1)  # [B, 8, d]
        h_pos = self.play_slot_ctx(torch.cat([left_ctx, right_ctx], dim=-1)) + self.play_slot_emb
        logits_play = (
            torch.einsum("bhd,bpd->bhp", self.play_q(h_hand), self.play_k(h_pos)) * self.ptr_scale
        ).reshape(bsz, L.n_hand * L.n_pos)

        # 126..196: Magnetize(hand 0..10, board 0..7)
        logits_mag = (
            torch.einsum("bhd,bmd->bhm", self.mag_q(h_hand), self.mag_k(h_board)) * self.ptr_scale
        ).reshape(bsz, L.n_hand * L.n_board)

        # 196..245: Move(from 0..7, to 0..7)
        logits_move = (
            torch.einsum("bsd,btd->bst", self.move_q(h_board), self.move_k(h_board)) * self.ptr_scale
        ).reshape(bsz, L.n_board * L.n_board)

        logits = torch.cat(
            [
                logits_global,
                logits_buy,
                logits_sell,
                logits_act,
                logits_choose,
                logits_play,
                logits_mag,
                logits_move,
            ],
            dim=-1,
        )

        # Exact legal-action masking in FP32 for numerical safety
        logits_fp32 = logits.float()
        mask_bool = action_mask.bool()
        # Guard against rare all-False edge cases (e.g. non-ready padded slots)
        any_legal = mask_bool.any(dim=-1, keepdim=True)
        safe_mask = mask_bool | (~any_legal)
        masked_logits = logits_fp32.masked_fill(~safe_mask, MASK_NEG_INF)

        value = self.value_head(h_global).squeeze(-1).float()
        placement_logits = self.placement_head(h_global).float()
        return masked_logits, value, placement_logits

    @torch.no_grad()
    def act(
        self,
        features: torch.Tensor,
        cards: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, place_logits = self.forward(features, cards, action_mask)
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, place_logits

    def evaluate_actions(
        self,
        features: torch.Tensor,
        cards: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, place_logits = self.forward(features, cards, action_mask)
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value, place_logits, logits

    def export_onnx(self, out_path: str | Path, opset: int = 17) -> Path:
        """Export model to ONNX for zero-VRAM CPU inference during live Hearthstone coaching."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        dummy_f = torch.zeros((1, self.layout.obs_floats), dtype=torch.float32, device=device)
        dummy_c = torch.zeros((1, self.layout.obs_cards), dtype=torch.int32, device=device)
        dummy_m = torch.ones((1, self.layout.n_actions), dtype=torch.bool, device=device)
        torch.onnx.export(
            self,
            (dummy_f, dummy_c, dummy_m),
            str(out),
            input_names=["features", "cards", "action_mask"],
            output_names=["action_logits", "value", "placement_logits"],
            dynamic_axes={
                "features": {0: "batch"},
                "cards": {0: "batch"},
                "action_mask": {0: "batch"},
                "action_logits": {0: "batch"},
                "value": {0: "batch"},
                "placement_logits": {0: "batch"},
            },
            opset_version=opset,
            dynamo=False,
        )
        if was_training:
            self.train()
        # Write Gate G2 sidecar contract metadata for ONNXRuntime verification
        import json as _json
        import taverngym as _tg

        info = _tg.build_info()
        meta = {
            "contract": {
                "source_hash": info["source_hash"],
                "game_version": _tg.game_version(),
                "server_rules_version": _tg.server_rules_version(),
                "n_actions": _tg.N_ACTIONS,
                "obs_floats": _tg.OBS_FLOATS,
                "obs_cards": _tg.OBS_CARDS,
                "n_cards": _tg.N_CARDS,
            },
            "params": self.count_parameters(),
            "opset": opset,
        }
        out.with_suffix(out.suffix + ".meta.json").write_text(
            _json.dumps(meta, indent=2), encoding="utf-8"
        )
        return out
