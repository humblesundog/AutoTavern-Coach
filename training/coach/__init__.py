"""Hybrid Battlegrounds Coach Advisor: exact TavernGym combat/positioning solver + hot-swappable RL policy."""

from .advisor import CoachAdvisor, snapshot_to_game

__all__ = ["CoachAdvisor", "snapshot_to_game"]
