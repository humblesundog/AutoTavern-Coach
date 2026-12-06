"""Background Power.log file watcher for live Hearthstone Battlegrounds coaching."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .match_store import MatchStore
from .powerlog_parser import PowerLogParser


def _winreg_hearthstone_logs() -> list[Path]:
    if sys.platform != "win32":
        return []
    import winreg

    out: list[Path] = []
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for subkey in (
            r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Hearthstone",
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Hearthstone",
        ):
            try:
                with winreg.OpenKey(root, subkey) as k:
                    loc, _ = winreg.QueryValueEx(k, "InstallLocation")
                    if loc:
                        out.append(Path(loc) / "Logs")
            except OSError:
                continue
    return out


def _safe_mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _newest_existing(paths: list[Path]) -> Path | None:
    best_path: Path | None = None
    best_mtime = -1.0
    for cand in paths:
        mt = _safe_mtime(cand)
        if mt is not None and mt >= best_mtime:
            best_mtime = mt
            best_path = cand
    return best_path


def resolve_latest_power_log(target: str | Path | None = None) -> Path | None:
    """Resolve either a direct Power.log file, a Logs root folder, or 'auto' to newest Power.log."""
    if target is None or str(target).strip().lower() in ("", "auto"):
        candidates: list[Path] = []
        for d in detect_default_log_paths():
            p = resolve_latest_power_log(d)
            if p is not None:
                candidates.append(p)
        return _newest_existing(candidates)
    p = Path(target)
    try:
        if p.is_file():
            return p
        if not p.is_dir():
            return None
        direct = p / "Power.log"
        candidates = [direct] if direct.is_file() else []
        for sub in p.glob("Hearthstone_*"):
            pl = sub / "Power.log"
            if pl.is_file():
                candidates.append(pl)
        return _newest_existing(candidates)
    except OSError:
        return None


def detect_default_log_paths() -> list[str]:
    """Return existing Hearthstone Logs directories across Windows (incl. Registry), macOS, and Linux."""
    candidates = [
        *_winreg_hearthstone_logs(),
        Path.home() / "AppData/Local/Blizzard/Hearthstone/Logs",
        Path("C:/Program Files (x86)/Hearthstone/Logs"),
        Path("D:/Hearthstone/Logs"),
        Path("E:/blizzard/Battle.net/Hearthstone/Logs"),
        Path("/Applications/Hearthstone/Logs"),
        Path.home() / "Games/hearthstone/Logs",
    ]
    seen: set[str] = set()
    existing: list[str] = []
    for p in candidates:
        try:
            key = os.path.normcase(str(p.resolve()))
        except OSError:
            key = os.path.normcase(str(p))
        if p.exists() and key not in seen:
            seen.add(key)
            existing.append(str(p))
    return existing


class PowerLogWatcher:
    """Tails a Power.log file (or Logs folder's newest session) in a background thread."""

    def __init__(
        self,
        log_path: str | Path,
        store: MatchStore,
        patch_version: str = "37.2",
        mmr_estimate: int = 0,
        on_snapshot: Callable[[dict], None] | None = None,
        poll_interval: float = 0.5,
    ):
        raw = Path(log_path)
        self.watch_root: Path | None = None
        self._auto_mode = str(log_path).strip().lower() in ("", "auto")
        if self._auto_mode:
            resolved = resolve_latest_power_log("auto")
            dirs = detect_default_log_paths()
            self.watch_root = Path(dirs[0]) if dirs else None
            self.log_path = resolved or (self.watch_root / "Power.log" if self.watch_root else raw)
        elif raw.is_dir():
            self.watch_root = raw
            self.log_path = resolve_latest_power_log(raw) or (raw / "Power.log")
        else:
            self.log_path = raw
            if raw.parent.name.startswith("Hearthstone_"):
                self.watch_root = raw.parent.parent
        self.store = store
        self.patch_version = patch_version
        self.mmr_estimate = mmr_estimate
        self.on_snapshot = on_snapshot
        self.poll_interval = poll_interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._parser = PowerLogParser(patch_version=patch_version, mmr_estimate=mmr_estimate)
        self.latest_snapshot: dict | None = None
        self.lines_read = 0
        self.last_store_error: str | None = None
        self._connected = False

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def connected(self) -> bool:
        return bool(self.running and self._connected and self.log_path.is_file())

    def start(self, from_beginning: bool = True) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, args=(from_beginning,), daemon=True, name="powerlog-watcher"
        )
        self._thread.start()

    def stop(self, join_timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None and join_timeout > 0:
            self._thread.join(timeout=join_timeout)
        self._connected = False

    @staticmethod
    def _file_identity(st: os.stat_result) -> tuple[int, int, int]:
        return (int(st.st_dev), int(st.st_ino), int(getattr(st, "st_ctime_ns", 0)))

    def _reset_parser(self) -> None:
        self._parser = PowerLogParser(patch_version=self.patch_version, mmr_estimate=self.mmr_estimate)

    def _loop(self, from_beginning: bool) -> None:
        offset = 0
        file_id: tuple[int, int, int] | None = None
        try:
            if self.log_path.is_file():
                st0 = self.log_path.stat()
                file_id = self._file_identity(st0)
                if not from_beginning:
                    offset = st0.st_size
                self._connected = True
        except OSError:
            self._connected = False

        tick = 0
        while not self._stop.is_set():
            tick += 1
            if tick % 4 == 0:
                if self._auto_mode and self.watch_root is None:
                    dirs = detect_default_log_paths()
                    if dirs:
                        self.watch_root = Path(dirs[0])
                if self._auto_mode:
                    newest = resolve_latest_power_log("auto")
                elif self.watch_root is not None:
                    newest = resolve_latest_power_log(self.watch_root)
                else:
                    newest = None
                if newest is not None and newest != self.log_path:
                    self.log_path = newest
                    offset = 0
                    file_id = None
                    self._reset_parser()
            try:
                st = self.log_path.stat()
            except OSError:
                self._connected = False
                self._stop.wait(self.poll_interval)
                continue

            cur_id = self._file_identity(st)
            size = st.st_size
            if (file_id is not None and cur_id != file_id) or size < offset:
                # Same-path log rotated/recreated or truncated: reset both offset and parser state
                offset = 0
                file_id = cur_id
                self._reset_parser()
            elif file_id is None:
                file_id = cur_id

            self._connected = True
            if size > offset:
                try:
                    with open(self.log_path, "r", encoding="utf-8", errors="ignore") as f:
                        f.seek(offset)
                        new_lines = f.readlines()
                        offset = f.tell()
                except OSError:
                    self._connected = False
                    self._stop.wait(self.poll_interval)
                    continue

                if new_lines and not self._stop.is_set():
                    self.lines_read += len(new_lines)
                    finished = self._parser.feed_lines(new_lines)
                    for m in finished:
                        try:
                            self.store.ingest_match(m)
                        except Exception as e:
                            # Isolate SQLite persistence errors so live coaching never crashes
                            self.last_store_error = str(e)
                    snap = self._parser.current_snapshot()
                    if snap is not None and not self._stop.is_set():
                        self.latest_snapshot = asdict(snap)
                        if self.on_snapshot:
                            self.on_snapshot(self.latest_snapshot)
            self._stop.wait(self.poll_interval)
