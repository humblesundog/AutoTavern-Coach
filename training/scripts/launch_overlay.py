"""CLI launcher for the read-only AutoTavern Coach desktop Overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

from training.coach.overlay import CoachOverlayApp, DEFAULT_CALIBRATION_PATH


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch AutoTavern Coach read-only Windows Overlay")
    ap.add_argument("--api", default="http://127.0.0.1:8765", help="Coach FastAPI base URL")
    ap.add_argument("--calibration", default=str(DEFAULT_CALIBRATION_PATH), help="Calibration JSON path")
    ap.add_argument("--demo", action="store_true", help="Show demo recommendation overlay without live log")
    ap.add_argument("--preview-on-desktop", action="store_true", help="Render over primary screen even if Hearthstone is not running")
    args = ap.parse_args()

    app = CoachOverlayApp(
        api_base=args.api,
        calibration_path=Path(args.calibration),
        demo=args.demo,
        preview_on_desktop=args.preview_on_desktop,
    )
    app.run()


if __name__ == "__main__":
    main()
