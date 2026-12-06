"""Simulated opponents with distinct economy curves for local training ablations."""

from __future__ import annotations

from collections import Counter
import json

import numpy as np

from training.data.obs_parser import ObsLayout


# The same profiles are independent of the learner; their turn curves are
# explicit assumptions until measured human statistics are available.
_TIERS = {
    "tempo": {2: 3, 3: 6, 4: 8, 5: 10, 6: 13},
    "economy": {2: 2, 3: 5, 4: 7, 5: 9, 6: 11},
    "scaling": {2: 2, 3: 4, 4: 6, 5: 8, 6: 10},
}


def pressure_action(game, seat: int, mask: np.ndarray, layout: ObsLayout, profile: str) -> int:
    view = json.loads(game.view(seat))
    me = view["me"]
    if view["phase"] != "recruit" or me.get("pending"):
        return int(game.bot_action(seat))

    board = me.get("board") or []
    hand = me.get("hand") or []
    shop = me.get("shop") or []
    races = Counter(
        race for item in board for race in item.get("races", [])
        if race not in ("ALL", "NONE")
    )

    def strength(item: dict) -> float:
        keywords = set(item.get("keywords") or [])
        synergy = max((races[race] for race in item.get("races", [])), default=0)
        return (
            0.65 * item.get("atk", 0) + 0.55 * item.get("hp", 0)
            + 1.25 * item.get("tier", 0) + 1.2 * synergy
            + 3.0 * len(keywords & {"DIVINE_SHIELD", "VENOMOUS", "REBORN", "RESILIENT"})
        )

    plays = np.flatnonzero(mask[layout.a_play:layout.a_move]) + layout.a_play
    if plays.size:
        # Existing native policy can decide targets and positions when it also
        # chooses to deploy. Otherwise spend the hand before refreshing.
        native = int(game.bot_action(seat))
        if layout.a_play <= native < layout.a_move:
            return native
        return int(plays[0])

    tier = int(me["tier"])
    turn = int(view["turn"])
    health = int(me["health"]) + int(me.get("armor", 0))
    if mask[layout.a_upgrade] and tier < 6 and turn >= _TIERS[profile][tier + 1]:
        if health > (14 if profile == "tempo" else 8) or tier <= 2:
            return layout.a_upgrade

    available = [
        (layout.a_buy + i, item) for i, item in enumerate(shop[:layout.n_shop])
        if mask[layout.a_buy + i] and item.get("type") == "minion"
    ]
    if available:
        best, incoming = max(available, key=lambda entry: strength(entry[1]))
        if len(board) < layout.n_board:
            return best
        sellable = [
            (layout.a_sell + i, item) for i, item in enumerate(board)
            if mask[layout.a_sell + i]
        ]
        if sellable and len(hand) < layout.n_hand:
            sell, weakest = min(sellable, key=lambda entry: strength(entry[1]))
            if strength(incoming) >= strength(weakest) + (2.0 if profile == "tempo" else 4.0):
                return sell

    native = int(game.bot_action(seat))
    if native == layout.a_upgrade and mask[layout.a_end]:
        return layout.a_end
    return native if mask[native] else int(np.flatnonzero(mask)[0])
