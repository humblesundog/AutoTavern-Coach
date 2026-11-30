# Task T02: Extended Power.log Battlegrounds Tags

## Goal
Enhance `training/data/powerlog_parser.py` to also capture:
1. Magnetic attachments (`ATTACHED` entity links) and temporary combat enchantments vs permanent stats.
2. Hero Power usage counters (`EXHAUSTED`, `BACON_HERO_POWER_ACTIVATED`).
3. Lobby minion types (`BACON_AVAILABLE_RACES`) when present in `GameEntity` tags.
4. Add fixture lines to `training/data/sample_power.log` and unit tests verifying backward compatibility.

## Constraints
- Read-only log parsing only. Follow `AGENTS.md`.
