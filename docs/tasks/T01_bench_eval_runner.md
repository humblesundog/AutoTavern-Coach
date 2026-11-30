# Task T01: TavernBench RL Checkpoint Scoring

## Goal
Extend `training/eval/bench_eval.py` with a function `evaluate_checkpoint_on_bench(ckpt_path, bench_dir, max_tasks=64)` that:
1. Loads saved simulator states from `tavernbench/data/eval/states.jsonl.gz`.
2. Runs `CoachAdvisor(ckpt_path)` on combat/positioning/play tasks.
3. Computes per-category accuracy and median latency (ms), returning a JSON summary compatible with the Training Workbench UI.
4. Add unit tests in `tests/test_training_pipeline.py` using a temporary smoke checkpoint.

## Constraints
- Follow `AGENTS.md`. Do not modify `crates/`.
