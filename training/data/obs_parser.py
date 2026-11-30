"""Dynamic observation parser aligned with crates/taverngym/src/obs.rs via taverngym.layout()."""

from __future__ import annotations

from dataclasses import dataclass

import torch

import taverngym


@dataclass(frozen=True)
class ObsLayout:
    minion_f: int
    item_f: int
    global_f: int
    n_quests: int
    quest_f: int
    n_secrets: int
    opp_f: int
    n_opp: int
    pending_kinds: int
    n_shop: int
    n_board: int
    n_hand: int
    n_choice: int
    n_pos: int
    n_powers: int
    n_trinkets: int
    n_actions: int
    obs_floats: int
    obs_cards: int
    # Action offsets
    a_end: int
    a_refresh: int
    a_freeze: int
    a_upgrade: int
    a_hero_power: int
    a_dark_gift: int
    a_cancel: int
    a_buy: int
    a_sell: int
    a_activate: int
    a_choose: int
    a_play: int
    a_magnetize: int
    a_move: int

    @classmethod
    def from_engine(cls) -> "ObsLayout":
        m = dict(taverngym.layout())
        layout = cls(
            minion_f=m["MINION_F"],
            item_f=m["ITEM_F"],
            global_f=m["GLOBAL_F"],
            n_quests=m["N_QUESTS"],
            quest_f=m["QUEST_F"],
            n_secrets=m["N_SECRETS"],
            opp_f=m["OPP_F"],
            n_opp=m["N_OPP"],
            pending_kinds=m["PENDING_KINDS"],
            n_shop=m["N_SHOP"],
            n_board=m["N_BOARD"],
            n_hand=m["N_HAND"],
            n_choice=m["N_CHOICE"],
            n_pos=m["N_POS"],
            n_powers=m["N_POWERS"],
            n_trinkets=8,
            n_actions=m["N_ACTIONS"],
            obs_floats=m["OBS_FLOATS"],
            obs_cards=m["OBS_CARDS"],
            a_end=m["A_END"],
            a_refresh=m["A_REFRESH"],
            a_freeze=m["A_FREEZE"],
            a_upgrade=m["A_UPGRADE"],
            a_hero_power=m["A_HERO_POWER"],
            a_dark_gift=m["A_DARK_GIFT"],
            a_cancel=m["A_CANCEL"],
            a_buy=m["A_BUY"],
            a_sell=m["A_SELL"],
            a_activate=m["A_ACTIVATE"],
            a_choose=m["A_CHOOSE"],
            a_play=m["A_PLAY"],
            a_magnetize=m["A_MAGNETIZE"],
            a_move=m["A_MOVE"],
        )
        # Strict contract verification against Rust constants
        expected_f = (
            layout.global_f
            + layout.n_quests * layout.quest_f
            + layout.pending_kinds
            + layout.n_board * layout.minion_f
            + layout.n_hand * layout.item_f
            + layout.n_shop * layout.item_f
            + layout.n_choice * layout.item_f
            + layout.n_opp * layout.opp_f
            + layout.n_opp * layout.n_board * layout.minion_f
        )
        expected_c = (
            1  # hero
            + layout.n_powers
            + 2  # deity + pending_source
            + 3 * layout.n_quests
            + layout.n_secrets
            + layout.n_board
            + layout.n_hand
            + layout.n_shop
            + layout.n_choice
            + layout.n_trinkets
            + layout.n_opp
            + layout.n_opp * layout.n_board
        )
        if expected_f != layout.obs_floats or expected_c != layout.obs_cards:
            raise RuntimeError(
                f"Observation layout mismatch: expected ({expected_f}, {expected_c}), "
                f"engine reports ({layout.obs_floats}, {layout.obs_cards})"
            )
        return layout

    @property
    def global_scalar_dim(self) -> int:
        return self.global_f + self.n_quests * self.quest_f + self.pending_kinds

    @property
    def global_card_count(self) -> int:
        return 1 + self.n_powers + 2 + 3 * self.n_quests + self.n_secrets

    def parse(self, features: torch.Tensor, cards: torch.Tensor) -> dict[str, torch.Tensor]:
        """Slice [B, OBS_FLOATS] and [B, OBS_CARDS] into structured entity tensors."""
        bsz = features.shape[0]
        fi = 0

        def take_f(n: int) -> torch.Tensor:
            nonlocal fi
            out = features[:, fi : fi + n]
            fi += n
            return out

        ci = 0

        def take_c(n: int) -> torch.Tensor:
            nonlocal ci
            out = cards[:, ci : ci + n]
            ci += n
            return out

        global_f = take_f(self.global_scalar_dim)
        board_f = take_f(self.n_board * self.minion_f).reshape(bsz, self.n_board, self.minion_f)
        hand_f = take_f(self.n_hand * self.item_f).reshape(bsz, self.n_hand, self.item_f)
        shop_f = take_f(self.n_shop * self.item_f).reshape(bsz, self.n_shop, self.item_f)
        choice_f = take_f(self.n_choice * self.item_f).reshape(bsz, self.n_choice, self.item_f)
        opp_f = take_f(self.n_opp * self.opp_f).reshape(bsz, self.n_opp, self.opp_f)
        opp_board_f = take_f(self.n_opp * self.n_board * self.minion_f).reshape(
            bsz, self.n_opp, self.n_board, self.minion_f
        )

        global_c = take_c(self.global_card_count)
        board_c = take_c(self.n_board)
        hand_c = take_c(self.n_hand)
        shop_c = take_c(self.n_shop)
        choice_c = take_c(self.n_choice)
        trinket_c = take_c(self.n_trinkets)
        opp_hero_c = take_c(self.n_opp)
        opp_board_c = take_c(self.n_opp * self.n_board).reshape(bsz, self.n_opp, self.n_board)

        assert fi == self.obs_floats, f"Consumed {fi} floats != {self.obs_floats}"
        assert ci == self.obs_cards, f"Consumed {ci} cards != {self.obs_cards}"

        return {
            "global_f": global_f,
            "global_c": global_c,
            "board_f": board_f,
            "board_c": board_c,
            "hand_f": hand_f,
            "hand_c": hand_c,
            "shop_f": shop_f,
            "shop_c": shop_c,
            "choice_f": choice_f,
            "choice_c": choice_c,
            "trinket_c": trinket_c,
            "opp_f": opp_f,
            "opp_hero_c": opp_hero_c,
            "opp_board_f": opp_board_f,
            "opp_board_c": opp_board_c,
        }
