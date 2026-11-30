"""Background Power.log file watcher for live Hearthstone Battlegrounds coaching."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .match_store import MatchStore
from .powerlog_parser import PowerLogParser


def detect_default_log_paths() -> list[str]:
    """Return common Hearthstone Logs directories across Windows, macOS, and Linux/Wine."""
    candidates = [
        Path.home() / "AppData/Local/Blizzard/Hearthstone/Logs",
        Path("C:/Program Files (x86)/Hearthstone/Logs"),
        Path("/Applications/Hearthstone/Logs"),
        Path.home() / "Games/hearthstone/Logs",
    ]
    return [str(p) for p in candidates if p.exists()]


class PowerLogWatcher:
    """Tails a Power.log file in a background thread and notifies callbacks on state updates."""

    def __init__(
        self,
        log_path: str | Path,
        store: MatchStore,
        patch_version: str = "37.0.2",
        mmr_estimate: int = 0,
        on_snapshot: Callable[[dict], None] | None = None,
        poll_interval: float = 0.5,
    ):
        self.log_path = Path(log_path)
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

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, from_beginning: bool = True) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, args=(from_beginning,), daemon=True, name="powerlog-watcher"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self, from_beginning: bool) -> None:
        offset = 0
        if not from_beginning and self.log_path.is_file():
            offset = self.log_path.stat().st_size
        while not self._stop.is_set():
            if self.log_path.is_file():
                size = self.log_path.stat().st_size
                if size < offset:
                    offset = 0  # Log file rotated/recreated
                if size > offset:
                    with open(self.log_path, "r", encoding="utf-8", errors="ignore") as f:
                        f.seek(offset)
                        new_lines = f.readlines()
                        offset = f.tell()
                    if new_lines:
                        self.lines_read += len(new_lines)
                        finished = self._parser.feed_lines(new_lines)
                        for m in finished:
                            self.store.ingest_match(m)
                        snap = self._parser.current_snapshot()
                        if snap is not None:
                            self.latest_snapshot = asdict(snap)
                            if self.on_snapshot:
                                self.on_snapshot(self.latest_snapshot)
            time.sleep(self.poll_interval)
