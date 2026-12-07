"""One-click Google AI Pro Colab L4 / A100 launcher with Drive .whl caching & paper-stage support.

Usage inside a Google Colab L4 cell (Paper Stage from iter_00480.pt):
    !python colab/colab_train_l4.py \
        --drive-root /content/drive/MyDrive/AutoTavern \
        --preset colab_l4_paper_stage \
        --run-name s15_37_2_paper_stage_s1041 \
        --init /content/drive/MyDrive/AutoTavern/runs/s15_37_2_18m/checkpoints/iter_00480.pt \
        --kl-anchor /content/drive/MyDrive/AutoTavern/runs/s15_37_2_18m/checkpoints/iter_00480.pt \
        --kl-anchor-steps 30000000 \
        --max-steps 100000000 \
        --iterations 400
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd or REPO_ROOT, check=True)


def _crates_tree_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD:crates"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        if out:
            return out[:12]
    except Exception:
        pass
    return "local"


def ensure_taverngym_wheel(wheel_cache_dir: Path) -> None:
    """Install cached taverngym .whl from Google Drive in ~2s, or build & cache once per crates/ hash."""
    scoped_dir = wheel_cache_dir / f"crates_{_crates_tree_hash()}"
    scoped_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(scoped_dir.glob("taverngym-*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if cached:
        print(f"Found cached wheel on Drive: {cached[0]}", flush=True)
        run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--quiet", str(cached[0])])
        return

    print("No cached wheel for current crates/. Installing Rust toolchain (if needed) and building release wheel once...", flush=True)
    if shutil.which("cargo") is None:
        run(
            [
                "bash",
                "-c",
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.98.1",
            ]
        )
        os.environ["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{os.environ['PATH']}"

    run([sys.executable, "-m", "pip", "install", "--quiet", "maturin>=1.15,<2", "numpy"])
    out_dir = REPO_ROOT / "target" / "wheels"
    out_dir.mkdir(parents=True, exist_ok=True)
    run(["maturin", "build", "--release", "-o", str(out_dir)])
    built = sorted(out_dir.glob("taverngym-*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not built:
        raise RuntimeError("maturin build succeeded but no wheel found in target/wheels")
    dst = scoped_dir / built[0].name
    shutil.copy2(built[0], dst)
    print(f"Cached wheel to Drive: {dst}", flush=True)
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--quiet", str(dst)])


def ensure_runtime_deps() -> None:
    """Ensure ONNX export & CPU inference verification deps are present on Colab."""
    run([sys.executable, "-m", "pip", "install", "--quiet", "onnx>=1.16", "onnxruntime>=1.19"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Google AI Pro Colab L4/A100 AutoTavern 18M trainer")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/AutoTavern")
    ap.add_argument("--preset", default="colab_l4_paper_stage")
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--target-batch-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1041)
    ap.add_argument("--run-name", default="s15_37_2_paper_stage_s1041")
    ap.add_argument("--init", default="", help="Optional weights-only init checkpoint (used only when latest.pt does not exist yet)")
    ap.add_argument("--kl-anchor", default="", help="Optional frozen KL anchor checkpoint for stage-to-stage continual training")
    ap.add_argument("--kl-coef", type=float, default=-1.0)
    ap.add_argument("--kl-anchor-steps", type=int, default=-1)
    ap.add_argument("--opponent-mix", default="", choices=["", "default", "mixed_strong"])
    ap.add_argument("--opponent-calibration", default="")
    ap.add_argument("--seed-pool", action="append", default=[],
                    help="Repeatable external checkpoint path to pin into the PFSP opponent pool")
    ap.add_argument("--bc-warmstart-games", type=int, default=0)
    ap.add_argument("--skip-wheel", action="store_true")
    args = ap.parse_args()

    drive = Path(args.drive_root)
    run_dir = drive / "runs" / args.run_name
    wheel_dir = drive / "wheels"
    card_cache = drive / "data" / "card_features.pt"
    onnx_out = run_dir / "coach_18m.onnx"
    latest_ckpt = run_dir / "checkpoints" / "latest.pt"

    if not args.skip_wheel:
        ensure_taverngym_wheel(wheel_dir)
    ensure_runtime_deps()

    # Reduce CUDA caching allocator fragmentation during long BF16 PPO updates on 24GB L4.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    run(
        [
            sys.executable,
            "-m",
            "training.scripts.prepare_cards",
            "--out",
            str(card_cache),
            "--text-encoder",
            "hash",
            "--text-dim",
            "128",
        ]
    )
    if args.bc_warmstart_games > 0 and not latest_ckpt.is_file() and not args.init:
        run(
            [
                sys.executable,
                "-m",
                "training.scripts.bc_warmstart",
                "--preset",
                args.preset,
                "--out",
                str(latest_ckpt),
                "--card-cache",
                str(card_cache),
                "--games",
                str(args.bc_warmstart_games),
                "--epochs",
                "3",
                "--eval-games",
                "16",
            ]
        )

    train_cmd = [
        sys.executable,
        "-u",
        "-X",
        "utf8",
        "-m",
        "training.scripts.train",
        "--preset",
        args.preset,
        "--device",
        "cuda",
        "--seed",
        str(args.seed),
        "--run-dir",
        str(run_dir),
        "--card-cache",
        str(card_cache),
        "--iterations",
        str(args.iterations),
        "--export-onnx",
        str(onnx_out),
    ]
    if latest_ckpt.is_file():
        print(f"Resuming existing run from {latest_ckpt}", flush=True)
        train_cmd.extend(["--resume", "auto"])
    elif args.init:
        print(f"Starting new stage initialized from {args.init}", flush=True)
        train_cmd.extend(["--init", args.init])
    else:
        train_cmd.extend(["--resume", "auto"])

    if args.max_steps > 0:
        train_cmd.extend(["--max-steps", str(args.max_steps)])
    if args.target_batch_steps > 0:
        train_cmd.extend(["--target-batch-steps", str(args.target_batch_steps)])
    if args.kl_anchor:
        train_cmd.extend(["--kl-anchor", args.kl_anchor])
    if args.kl_coef >= 0:
        train_cmd.extend(["--kl-coef", str(args.kl_coef)])
    if args.kl_anchor_steps >= 0:
        train_cmd.extend(["--kl-anchor-steps", str(args.kl_anchor_steps)])
    if args.opponent_mix:
        train_cmd.extend(["--opponent-mix", args.opponent_mix])
    if args.opponent_calibration and Path(args.opponent_calibration).is_file():
        train_cmd.extend(["--opponent-calibration", args.opponent_calibration])
    for sp in args.seed_pool:
        if not Path(sp).is_file():
            raise FileNotFoundError(f"--seed-pool checkpoint not found: {sp}")
        train_cmd.extend(["--seed-pool", sp])

    run(train_cmd)


if __name__ == "__main__":
    main()
