# AutoTavern Backend REST & WebSocket API Contract

Base URL (local): `http://localhost:8765`

## Status & Card Metadata
- `GET /api/status` → Engine version, `source_hash` (Gate G2), CUDA availability, `card_cache_ready`, active advisor mode (`engine_lookahead` | `rl_hybrid`), watcher status, training status.
- `GET /api/art/{kind}/{card_id}` → Proxies & caches HearthstoneJSON imagery (`kind` ∈ `art`, `tile`, `render_zh`). Returns `404` gracefully when unavailable.
- `GET /api/catalog/search?q=&kind=minion&limit=25` → Searches `TavernGym` card catalog (EN + ZH).

## Power.log Live & Replay Pipeline
- `POST /api/log/watch/start` `{ log_path, patch_version?, mmr_estimate?, from_beginning? }`
- `POST /api/log/watch/stop`
- `POST /api/log/import-sample` → Imports built-in `training/data/sample_power.log`
- `POST /api/log/upload` (`multipart/form-data`: `file`, query `patch_version`, `mmr_estimate`)
- `GET /api/log/matches?patch_version=&limit=50`
- `GET /api/log/matches/{match_id}/turns`
- `POST /api/log/analyze-snapshot` → Reconstructs `TavernGym` state from a `TurnSnapshot` and returns `{ game_view, advice, positioning }`.
  Real log snapshots may include `pending_choice`, `options_id`, `client_options`, `hero_powers` and `lobby_races`. A `null` client-options set means the request is incomplete or consumed. Action recommendations use the current logged request and match entity IDs.
  The Vanessa hero power entry can include `discover_tier` (1–6) from the current Power.log tag.
  A Timewarp replay snapshot may provide `recruit_gold` when the normal shop balance is observed independently of `chronum`. An explicit zero `chronum` represents a depleted Timewarp budget.
  When no observed opponent board can be reconstructed, `combat_odds` and `positioning` are `null`. Estimates based on a logged board include `opponent_observed_turn`.
- `GET /api/data/opponent-library?patch_version=` → Per-patch, per-turn opponent board stats
- `POST /api/data/opponent-library/export?patch_version=&min_mmr=0`
  Library rows use `turn` for the actual `observed_turn`, include `snapshot_turn`, `player_id`, and `observation_source`, and identify `mmr_bucket` as a local player estimate or unknown through `mmr_source`. The stats endpoint reports the excluded legacy row count as `legacy_opponent_boards_excluded`.

## Sandbox & TavernBench Quiz
- `POST /api/sandbox/new` `{ seed?, state_json? }` → `{ session_id, view, advice }`
- `POST /api/sandbox/{sid}/step` `{ action }` → `{ session_id, is_over, view, advice }`
- `POST /api/sandbox/{sid}/optimize-position?sims=256` → `{ improved, current_odds, best_odds, delta_win, best_order, evaluated, elapsed_ms }`
- `POST /api/sandbox/{sid}/debug` `{ cmd: { ... } }`
- `GET /api/quiz/tasks?category=&limit=24`

## Training Workbench & Model Hot-Swap
- `GET /api/train/presets` → All presets (`smoke`, `rtx4060_18m`, `colab_l4_18m`, `cloud_a100_18m`)
- `POST /api/train/prepare-cards?force=true`
- `POST /api/train/start` `{ preset, iterations, run_name?, resume? }`
- `POST /api/train/stop`
- `GET /api/train/status`
- `GET /api/train/checkpoints` → Lists `.pt` and `.onnx` models under `runs/` with `{ path, rel_path, format, size_mb, mtime }`
- `POST /api/coach/load-model` `{ checkpoint_path }` → Supports `.pt` (PyTorch) and `.onnx` (zero-VRAM CPU ONNX Runtime, Gate G2 verified)
- `POST /api/coach/unload-model`
- `POST /api/train/export-onnx` `{ checkpoint_path }`
- `POST /api/train/eval-bench` `{ checkpoint_path?, max_tasks?, combat_sims? }` → Runs `TavernBench` scoring across combat/positioning/selection/strategy and returns per-category accuracy & median latency (ms)

## WebSocket Stream
- `WS /ws/live` → Server pushes JSON events:
  - `{"type": "live_snapshot", "data": TurnSnapshot}`
  - `{"type": "train_metric", "data": MetricRecord}`
  - `{"type": "train_done", "data": Summary}`
  - `{"type": "train_error", "data": {"error": "..."}}`
