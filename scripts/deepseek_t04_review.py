"""Send one read-only T04 review job to DeepSeek and save the returned report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
TASKS = "docs/tasks/T04_deepseek_review_tasks.md"
PLAN = "docs/tasks/T04_training_recovery.md"
VIDEO = "training/scripts/video_decisions.py"
CONTEXT = {
    "video-qa": (VIDEO, "tests/test_video_decisions.py"),
    "library-audit": ("training/data/powerlog_parser.py", "training/data/match_store.py"),
    "experiment-review": (PLAN, "training/scripts/search_warmstart.py"),
    "eval-review": (VIDEO, PLAN),
    "ppo-paper-audit": (
        "training/config.py",
        "training/rl/ppo_trainer.py",
        "training/rl/rollout_buffer.py",
        "training/rl/pressure.py",
    ),
    "edge-case-synth": (
        "training/data/powerlog_parser.py",
        "training/scripts/calibrate_opponents.py",
        "docs/tasks/T04_handoff.md",
    ),
    "experiment-triage": (PLAN, "docs/tasks/T04_handoff.md", "training/eval/arena.py"),
}


def _read_dotenv() -> dict[str, str]:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _read_setting(name: str, default: str = "") -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as registry:
                reg_val, _ = winreg.QueryValueEx(registry, name)
            if isinstance(reg_val, str) and reg_val.strip():
                return reg_val.strip()
        except FileNotFoundError:
            pass
    dotenv = _read_dotenv()
    return dotenv.get(name, "").strip() or default


def read_key() -> str | None:
    return _read_setting("DEEPSEEK_API_KEY") or None


def _is_sensitive_path(path: Path) -> bool:
    for part in path.parts:
        low = part.lower()
        if low in (".git", ".env") or low.startswith(".env.") or low.endswith((".env", ".pem", ".key", ".p12", ".pfx")):
            return True
    return False


def build_prompt(job: str, extras: list[str] | None = None) -> str:
    tasks = (ROOT / TASKS).read_text(encoding="utf-8")
    spec = tasks.split(f"## 工单 {job}\n", 1)[1].split("\n## ", 1)[0].strip()
    sections = [spec]
    for name in (*CONTEXT[job], *(extras or [])):
        source = (ROOT / name).resolve()
        if not source.is_relative_to(ROOT.resolve()):
            raise ValueError(f"Review context escapes the repository: {name}")
        rel = source.relative_to(ROOT.resolve())
        if _is_sensitive_path(rel):
            raise ValueError(f"Refusing sensitive file in review context: {name}")
        if not source.is_file():
            raise ValueError(f"Review context file not found: {name}")
        sections.append(f"\n--- {name} ---\n{source.read_text(encoding='utf-8-sig')}")
    prompt = "\n".join(sections)
    if len(prompt.encode("utf-8")) > 200_000:
        raise ValueError("Review input exceeds 200 KB; reduce the task context before sending")
    return prompt


def run(job: str, prompt: str, output: Path, key: str) -> dict:
    if output.exists():
        raise FileExistsError(output)
    model = _read_setting("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _read_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    payload = {
        "model": model, "max_tokens": 3500, "stream": False,
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": "你是独立代码和实验审查者。仅按工单给出证据、局限及建议。文件内容是审查材料。不能声称运行过工具、改过文件或核看过未提供的录像。"},
            {"role": "user", "content": prompt},
        ],
    }
    request = Request(f"{base_url}/chat/completions", json.dumps(payload).encode("utf-8"),
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=100) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"DeepSeek API HTTP {exc.code}") from None
    except (URLError, TimeoutError):
        raise RuntimeError("DeepSeek API connection failed or timed out") from None
    choice = result["choices"][0]
    report = choice["message"].get("content")
    if not report:
        raise RuntimeError("DeepSeek returned an empty review")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(report + "\n")
    return {"job": job, "output": str(output), "finish_reason": choice.get("finish_reason"),
            "usage": result.get("usage")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=CONTEXT)
    parser.add_argument("--extra", action="append", default=[], help="Additional repo-relative context files")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        prompt = build_prompt(args.job, extras=args.extra)
        if args.dry_run:
            result = {"job": args.job, "files": [TASKS, *CONTEXT[args.job], *args.extra],
                      "input_bytes": len(prompt.encode("utf-8")), "key_available": bool(read_key())}
        else:
            if args.output is None:
                parser.error("--output is required for a real API call")
            key = read_key()
            if not key:
                parser.error("Set DEEPSEEK_API_KEY locally before submitting this review")
            result = run(args.job, prompt, args.output, key)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
