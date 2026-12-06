r"""Build portable Windows executable dist/AutoTavernCoach/AutoTavernCoach.exe via PyInstaller.

Usage:
    .\.venv\Scripts\python.exe scripts/build_coach_exe.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ICON_ICO = REPO_ROOT / "assets" / "coach.ico"
ICON_PNG = REPO_ROOT / "assets" / "coach.png"
ENTRYPOINT = REPO_ROOT / "desktop" / "coach_app.py"
BUILD_DIR = REPO_ROOT / "build" / "pyinstaller_coach"
DIST_DIR = REPO_ROOT / "dist"

EXCLUDED_MODULES = [
    "torch",
    "torchvision",
    "torchaudio",
    "scipy",
    "matplotlib",
    "pandas",
    "sklearn",
    "transformers",
    "sentence_transformers",
    "pytest",
    "tkinter",
    "uvicorn",
    "fastapi",
    "starlette",
    "httpx",
    "websockets",
    "PIL",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtDesigner",
    "PySide6.QtSql",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtPrintSupport",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTest",
    "PySide6.QtSensors",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
    "PySide6.QtWebSockets",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSerialPort",
    "PySide6.QtSerialBus",
]


def ensure_icons() -> None:
    if not ICON_ICO.is_file() or not ICON_PNG.is_file():
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "generate_icon.py")], check=True)


def build() -> Path:
    ensure_icons()
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR, ignore_errors=True)
    target_dir = DIST_DIR / "AutoTavernCoach"
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)

    sep = ";" if sys.platform == "win32" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "AutoTavernCoach",
        "--icon",
        str(ICON_ICO),
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR),
        "--specpath",
        str(BUILD_DIR),
        "--paths",
        str(REPO_ROOT),
        "--paths",
        str(REPO_ROOT / "python"),
        "--add-data",
        f"{ICON_ICO}{sep}assets",
        "--add-data",
        f"{ICON_PNG}{sep}assets",
        "--collect-binaries",
        "taverngym",
        "--collect-submodules",
        "taverngym",
        "--collect-binaries",
        "onnxruntime",
        "--hidden-import",
        "onnxruntime.capi._pybind_state",
    ]
    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ENTRYPOINT))

    print("Running PyInstaller:", " ".join(cmd[:18]), "...")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    exe_path = target_dir / "AutoTavernCoach.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(f"Expected EXE not found: {exe_path}")

    # Verify embedded icon resource in the built EXE via pefile
    try:
        import pefile

        pe = pefile.PE(str(exe_path))
        has_icon = False
        if hasattr(pe, "DIRECTORY_ENTRY_RESOURCE"):
            for entry in pe.DIRECTORY_ENTRY_RESOURCE.entries:
                # RT_GROUP_ICON = 14, RT_ICON = 3
                if entry.id in (3, 14):
                    has_icon = True
                    break
        pe.close()
        if not has_icon:
            raise RuntimeError("Built EXE is missing embedded Windows icon resources (RT_ICON / RT_GROUP_ICON)")
        print("Verified embedded Windows icon resource in", exe_path)
    except ImportError:
        pass

    total_mb = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Build succeeded: {exe_path} (bundle total: {total_mb:.1f} MB)")
    return exe_path


if __name__ == "__main__":
    build()
