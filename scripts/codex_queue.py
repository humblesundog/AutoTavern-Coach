#!/usr/bin/env python3
"""Rate-limit-aware task queue runner for OpenAI Codex CLI (`codex exec`).

Designed for compliant, unattended overnight/multi-window collaboration:
- Executes tasks from `docs/tasks/queue.json` using the official non-interactive `codex exec` CLI.
- Detects official rate-limit / quota-exceeded messages, parses reset timestamps or cooldown durations,
  and sleeps respectfully until the quota window lifts — NEVER bypassing auth, CAPTCHAs, or limits.
- Isolates each task on its own git branch, runs `verify_cmd` (Gate G1) before committing, and persists
  queue state atomically so restarts resume seamlessly.

Usage:
    python scripts/codex_queue.py status
    python scripts/codex_queue.py run --queue docs/tasks/queue.json
    python scripts/codex_queue.py run --cmd-template "codex exec --full-auto -" --push
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE = REPO_ROOT / "docs" / "tasks" / "queue.json"
LOG_DIR = REPO_ROOT / "logs" / "codex_queue"

RATE_LIMIT_PATTERNS = [
    re.compile(r"rate[\s_-]*limit", re.I),
    re.compile(r"usage[\s_-]*limit", re.I),
    re.compile(r"quota\s+exceeded", re.I),
    re.compile(r"too\s+many\s+requests", re.I),
    re.compile(r"\b429\b"),
    re.compile(r"try\s+again\s+in", re.I),
    re.compile(r"limit\s+will\s+reset", re.I),
]

DURATION_RE = re.compile(
    r"(?:try\s+again\s+in|wait|reset(?:s)?\s+in)\s*"
    r"(?:(?P<h>\d+)\s*(?:h|hr|hrs|hour|hours))?\s*"
    r"(?:(?P<m>\d+)\s*(?:m|min|mins|minute|minutes))?\s*"
    r"(?:(?P<s>\d+)\s*(?:s|sec|secs|second|seconds))?",
    re.I,
)
CLOCK_RE = re.compile(r"reset(?:s)?\s+(?:at|around)\s+(?P<hh>\d{1,2}):(?P<mm>\d{2})", re.I)


def detect_rate_limit(output: str) -> tuple[bool, int | None]:
    """Return (is_rate_limited, suggested_sleep_seconds_or_None)."""
    if not any(p.search(output) for p in RATE_LIMIT_PATTERNS):
        return False, None

    dm = DURATION_RE.search(output)
    if dm and any(dm.group(k) for k in ("h", "m", "s")):
        secs = int(dm.group("h") or 0) * 3600 + int(dm.group("m") or 0) * 60 + int(dm.group("s") or 0)
        if secs > 0:
            return True, secs + 60  # +60s safety buffer

    cm = CLOCK_RE.search(output)
    if cm:
        now = dt.datetime.now()
        target = now.replace(hour=int(cm.group("hh")) % 24, minute=int(cm.group("mm")) % 60, second=0, microsecond=0)
        if target <= now:
            target += dt.timedelta(days=1)
        return True, int((target - now).total_seconds()) + 60

    return True, None


def load_queue(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_queue(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_shell(cmd: str | list[str], cwd: Path, stdin_text: str | None = None, timeout: int = 1800) -> tuple[int, str]:
    if isinstance(cmd, list) and cmd:
        resolved = shutil.which(cmd[0])
        if resolved:
            cmd = [resolved, *cmd[1:]]
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        input=stdin_text,
        shell=isinstance(cmd, str),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout or ""


def ensure_branch(branch: str, cwd: Path) -> None:
    rc, _ = run_shell(["git", "rev-parse", "--verify", branch], cwd=cwd)
    if rc == 0:
        run_shell(["git", "checkout", branch], cwd=cwd)
    else:
        run_shell(["git", "checkout", "-b", branch], cwd=cwd)


def build_prompt(task: dict[str, Any], repo_root: Path) -> str:
    pfile = repo_root / task["prompt_file"]
    base = pfile.read_text(encoding="utf-8") if pfile.is_file() else task.get("description", "")
    parts = [
        "Follow AGENTS.md and docs/api_contract.md strictly.",
        f"Task ID: {task['id']} — {task['title']}",
        base,
    ]
    if task.get("last_verify_error"):
        parts.append(
            "\nPrevious attempt failed verification with the following output. Fix all issues:\n"
            + task["last_verify_error"][-2500:]
        )
    return "\n\n".join(parts)


def sleep_with_countdown(seconds: int, task_id: str, queue_path: Path, data: dict[str, Any]) -> None:
    wake_ts = time.time() + seconds
    wake_str = dt.datetime.fromtimestamp(wake_ts).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{task_id}] Rate limit active. Cooling down {seconds}s (resume at {wake_str})...", flush=True)
    save_queue(queue_path, data)
    while time.time() < wake_ts:
        remaining = max(0, int(wake_ts - time.time()))
        time.sleep(min(30, remaining))


def process_queue(
    queue_path: Path,
    cmd_template: str,
    use_git: bool = True,
    auto_push: bool = False,
    cooldown_schedule: tuple[int, ...] = (900, 1800, 3600),
    max_cycles: int = 0,
) -> dict[str, Any]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_queue(queue_path)
    cycles = 0

    while True:
        now = time.time()
        candidates = [
            t
            for t in data["tasks"]
            if t["status"] in ("pending", "cooldown") and float(t.get("next_retry_at", 0)) <= now
        ]
        if not candidates:
            waiting = [t for t in data["tasks"] if t["status"] == "cooldown"]
            if not waiting:
                print("All queue tasks resolved.", flush=True)
                break
            next_wake = min(float(t["next_retry_at"]) for t in waiting)
            wait_s = max(1, int(next_wake - time.time()))
            sleep_with_countdown(wait_s, waiting[0]["id"], queue_path, data)
            continue

        task = candidates[0]
        tid = task["id"]
        cycles += 1
        print(f"\n=== Running task {tid}: {task['title']} ===", flush=True)

        if use_git and task.get("branch"):
            ensure_branch(task["branch"], REPO_ROOT)

        task["status"] = "running"
        task["started_at"] = time.time()
        save_queue(queue_path, data)

        prompt_text = build_prompt(task, REPO_ROOT)
        cmd_parts = [
            p[1:-1] if len(p) >= 2 and p[0] == p[-1] == '"' else p
            for p in shlex.split(cmd_template, posix=(os.name != "nt"))
        ]
        rc, output = run_shell(cmd_parts, cwd=REPO_ROOT, stdin_text=prompt_text)

        log_file = LOG_DIR / f"{tid}_{int(time.time())}.log"
        log_file.write_text(output, encoding="utf-8")

        limited, suggested_s = detect_rate_limit(output)
        if rc != 0 and limited:
            rl_hits = int(task.get("rate_limit_hits", 0)) + 1
            task["rate_limit_hits"] = rl_hits
            backoff = suggested_s or cooldown_schedule[min(rl_hits - 1, len(cooldown_schedule) - 1)]
            task["status"] = "cooldown"
            task["next_retry_at"] = time.time() + backoff
            task["last_log"] = str(log_file)
            save_queue(queue_path, data)
            if max_cycles and cycles >= max_cycles:
                break
            sleep_with_countdown(backoff, tid, queue_path, data)
            continue

        # Run Gate G1 verification command
        verify_cmd = task.get("verify_cmd", "")
        verify_rc, verify_out = (0, "no verify_cmd") if not verify_cmd else run_shell(verify_cmd, cwd=REPO_ROOT)

        if rc == 0 and verify_rc == 0:
            task["status"] = "done"
            task["finished_at"] = time.time()
            task["last_verify_error"] = ""
            task["last_log"] = str(log_file)
            if use_git:
                run_shell(["git", "add", "-A"], cwd=REPO_ROOT)
                c_rc, _ = run_shell(["git", "commit", "-m", f"feat({tid}): {task['title']}"], cwd=REPO_ROOT)
                if auto_push and c_rc == 0 and task.get("branch"):
                    run_shell(["git", "push", "-u", "origin", task["branch"]], cwd=REPO_ROOT)
            print(f"[{tid}] PASSED verification and completed.", flush=True)
        else:
            attempts = int(task.get("attempts", 0)) + 1
            task["attempts"] = attempts
            task["last_verify_error"] = (output if rc != 0 else "") + "\n" + verify_out
            task["last_log"] = str(log_file)
            max_attempts = int(task.get("max_attempts", 3))
            if attempts >= max_attempts:
                task["status"] = "failed"
                print(f"[{tid}] FAILED after {attempts} attempts. See {log_file}", flush=True)
            else:
                task["status"] = "pending"
                print(f"[{tid}] Verification failed (attempt {attempts}/{max_attempts}); retrying.", flush=True)

        save_queue(queue_path, data)
        if max_cycles and cycles >= max_cycles:
            break

    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Rate-limit-aware Codex CLI task queue runner")
    sub = ap.add_subparsers(dest="sub", required=True)

    p_stat = sub.add_parser("status", help="Show queue task statuses")
    p_stat.add_argument("--queue", default=str(DEFAULT_QUEUE))

    p_run = sub.add_parser("run", help="Run pending tasks with automatic rate-limit cooldown & resume")
    p_run.add_argument("--queue", default=str(DEFAULT_QUEUE))
    p_run.add_argument(
        "--cmd-template",
        default="codex exec --full-auto -",
        help="Non-interactive CLI command accepting prompt via stdin",
    )
    p_run.add_argument("--no-git", action="store_true", help="Skip automatic branch/commit")
    p_run.add_argument("--push", action="store_true", help="Push verified branch to origin")
    p_run.add_argument("--max-cycles", type=int, default=0, help="Stop after N cycles (0 = run until done)")

    args = ap.parse_args()
    qpath = Path(args.queue)

    if args.sub == "status":
        data = load_queue(qpath)
        for t in data["tasks"]:
            print(f"{t['id']:6s} | {t['status']:10s} | attempts={t.get('attempts', 0)} | {t['title']}")
    elif args.sub == "run":
        process_queue(
            queue_path=qpath,
            cmd_template=args.cmd_template,
            use_git=not args.no_git,
            auto_push=args.push,
            max_cycles=args.max_cycles,
        )


if __name__ == "__main__":
    main()
