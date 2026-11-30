# Task T03: Frontend Compact Overlay & Replay Diff Polish

## Goal
In `frontend/src/`:
1. Enhance the Compact Overlay Mode (`?overlay=1` or toggle button) so it renders a narrow 340px translucent HUD strip suitable for a second monitor or Tauri window, showing only combat odds, lethal warning, best positioning order, and Top-3 actions.
2. In the Replay Timeline, add a turn-over-turn stat delta badge (`+atk/+hp`) comparing consecutive turns.

## Constraints
- Follow `docs/api_contract.md` and verify with `cd frontend && npm run build`.
