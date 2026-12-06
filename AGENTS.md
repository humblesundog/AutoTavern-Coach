# AGENTS.md — Antigravity × OpenAI Codex Collaboration Contract

This repository extends `MCG-NJU/AutoTavern` (`TavernGym` + `TavernBench`) into an end-to-end
**Hearthstone Battlegrounds Self-Training & Coaching Workbench**.

## 1. Golden Rules (Must Follow for All Agents)
1. **Do NOT modify `crates/taverngym/` game rules** unless explicitly working on a patch-update task.
   Keep `crates/` clean so `git fetch upstream` merges official Battlegrounds patch updates cleanly.
2. **Gate G2 Contract Enforcement**: Never hard-code observation offsets or action indices.
   Always derive them dynamically via `taverngym.layout()` and `training/data/obs_parser.py`.
   Every checkpoint must record `taverngym.build_info()["source_hash"]`.
3. **Compliance Boundary**: Live coaching uses **read-only local `Power.log`** only.
   Never add DLL injection, memory writing, or automated mouse/keyboard input to Hearthstone.
4. **Gate G1 Verification**: Before committing any branch, run the required test/build command:
   - Python / RL / Backend changes: `python3 -X utf8 -m pytest tests/test_training_pipeline.py`
   - Frontend UI changes: `cd frontend && npm run build`

## 2. Module Ownership (Conflict-Free Parallelism)
- These are default reviewers and areas of responsibility. Either agent can take over a work item using the current repository handoff.
- **Core RL & Backend (`Antigravity` primary)**:
  - `training/config.py`, `training/data/`, `training/models/`, `training/rl/`, `training/coach/`, `backend/`
- **Frontend UI, Eval, Colab & Extended Tests (`OpenAI Codex` primary)**:
  - `frontend/`, `training/eval/`, `colab/`, `tests/test_eval.py`, `docs/tasks/`
- Shared interface contract is frozen in `docs/api_contract.md`. If an endpoint changes, update `docs/api_contract.md` in the same PR.

## Shared Training Handoff

Start 37.2 work from [the T04 handoff](docs/tasks/T04_handoff.md). Check the current Git changes and work item status before editing shared files. Record runnable commands, tested revisions, seed schedules, checkpoint digests, artifact locations, and the next work item in the handoff. Use repository-relative paths or a named artifact location so another agent can pick up the work from a separate checkout. Respect the user's paused status for training and long evaluations.

## 3. Model & Hardware Presets
- Primary training architecture: **18M Entity Transformer** (`d_model=384, n_layers=8, n_heads=8, d_ff=1280`).
- Cloud training target: **Google AI Pro Colab L4** (`preset="colab_l4_18m"`, 24GB VRAM, 12 CPU cores, 52GB RAM).
- Local target: **RTX 4060 (8GB VRAM) + 8-core CPU / 16GB RAM** (`preset="rtx4060_18m"` with grad accumulation, ONNX CPU inference during live play).
- CI / quick verification: `preset="smoke"` (~0.3M params, runs in seconds on CPU).

## 4. Branch & PR Workflow
- Never push directly to `main`. Create feature branches `feat/<task-id>-<slug>` or `fix/<slug>`.
- Keep commits atomic and scoped to one task file in `docs/tasks/`.
