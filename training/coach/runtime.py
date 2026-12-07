"""Lightweight, torch-free live coaching runtime for AutoTavern Coach Desktop & Backend.

Handles:
1. Portable directory resolution (source tree or PyInstaller frozen bundle).
2. Automatic CPU ONNX model loading (coach_18m.onnx -> checkpoints/best.onnx) with Gate G2 checks.
3. Automatic read-only Hearthstone Power.log detection and streaming analysis.
4. Guaranteed 100% official Blizzard Chinese naming (name_zh) with zero raw CardID leaks.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import taverngym
from training.coach.advisor import (
    CoachAdvisor,
    analyze_snapshot_state,
    current_engine_contract,
    phase_name_zh,
)
from training.data.log_watcher import PowerLogWatcher, detect_default_log_paths, resolve_latest_power_log
from training.data.match_store import MatchStore


DEFAULT_ONNX_REL_PATHS = (
    Path("runs") / "s15_37_2_18m" / "coach_18m.onnx",
    Path("runs") / "s15_37_2_18m" / "checkpoints" / "best.onnx",
)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resolve_search_roots(anchor: Path | None = None) -> list[Path]:
    """Return ordered directories to search for sibling/parent runs/ and data/ folders."""
    roots: list[Path] = []
    if anchor is not None:
        base = Path(anchor).resolve()
    elif is_frozen():
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parents[2]

    for candidate in (base, *base.parents[:3]):
        if candidate not in roots:
            roots.append(candidate)
    return roots


def resolve_asset_path(filename: str) -> Path:
    """Locate bundled asset (e.g. coach.ico / coach.png) in PyInstaller _MEIPASS or source tree."""
    meipass = getattr(sys, "_MEIPASS", None)
    candidates: list[Path] = []
    if meipass:
        candidates.append(Path(meipass) / "assets" / filename)
    for root in resolve_search_roots():
        candidates.append(root / "assets" / filename)
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0] if candidates else Path("assets") / filename


def _is_dir_writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".write_probe_{os.getpid()}_{time.monotonic_ns()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _user_fallback_data_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "AutoTavernCoach" / "data"
    return Path.home() / ".autotavern_coach" / "data"


def resolve_data_dir(anchor: Path | None = None) -> Path:
    """Locate a writable data/ directory (sibling -> parent -> %LOCALAPPDATA% -> tempdir)."""
    roots = resolve_search_roots(anchor)
    # 1. Existing writable data/ directory in sibling or parent roots
    for root in roots:
        d = root / "data"
        if d.is_dir() and _is_dir_writable(d):
            return d
    # 2. Creatable data/ directory beside EXE/anchor
    primary = roots[0] / "data"
    if _is_dir_writable(primary):
        return primary
    # 3. User-writable AppData fallback (e.g., when installed in read-only Program Files)
    user_dir = _user_fallback_data_dir()
    if _is_dir_writable(user_dir):
        return user_dir
    # 4. Last-resort temporary directory (never crash if OS temp is also read-only)
    try:
        tmp_dir = Path(tempfile.gettempdir()) / "AutoTavernCoach" / "data"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir
    except OSError:
        return user_dir


def resolve_runs_dirs(anchor: Path | None = None) -> list[Path]:
    out: list[Path] = []
    for root in resolve_search_roots(anchor):
        r = root / "runs"
        if r.is_dir() and r not in out:
            out.append(r)
    return out


def discover_onnx_models(anchor: Path | None = None) -> list[Path]:
    """Return prioritized ONNX model paths (preferred defaults first, then newest discovered)."""
    roots = resolve_search_roots(anchor)
    ordered: list[Path] = []
    seen: set[Path] = set()

    for rel in DEFAULT_ONNX_REL_PATHS:
        for root in roots:
            cand = (root / rel).resolve()
            if cand.is_file() and cand not in seen:
                seen.add(cand)
                ordered.append(cand)

    extras: list[Path] = []
    for rdir in resolve_runs_dirs(anchor):
        for p in rdir.rglob("*.onnx"):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                extras.append(rp)
    extras.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    ordered.extend(extras)
    return ordered


def enrich_minion_list(advisor: CoachAdvisor, items: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out = []
    for item in items or []:
        cid = item.get("card_id", "")
        c = dict(item)
        c["name_zh"] = advisor.card_name_zh(
            cid,
            c.get("name_zh") or c.get("name"),
            default_label="未知随从",
        )
        out.append(c)
    return out


def enrich_snapshot(advisor: CoachAdvisor, snap: dict[str, Any]) -> dict[str, Any]:
    """Ensure every hero, hero power, board/hand/shop/opponent card and phase has clean Chinese labels."""
    s = dict(snap)
    s["phase_zh"] = phase_name_zh(s.get("phase"))
    if s.get("hero_card_id") or s.get("hero_name_zh"):
        s["hero_name_zh"] = advisor.card_name_zh(
            s.get("hero_card_id"),
            s.get("hero_name_zh"),
            default_label="未知英雄",
        )
    if s.get("hero_power_card_id") or s.get("hero_power_name_zh"):
        s["hero_power_name_zh"] = advisor.card_name_zh(
            s.get("hero_power_card_id"),
            s.get("hero_power_name_zh"),
            default_label="英雄技能",
        )
    s["board"] = enrich_minion_list(advisor, s.get("board"))
    s["hand"] = enrich_minion_list(advisor, s.get("hand"))
    s["shop"] = enrich_minion_list(advisor, s.get("shop"))
    opps = []
    for o in s.get("opponents") or []:
        od = dict(o)
        if od.get("hero_card_id") or od.get("hero_name_zh"):
            od["hero_name_zh"] = advisor.card_name_zh(
                od.get("hero_card_id"),
                od.get("hero_name_zh"),
                default_label="未知英雄",
            )
        od["board"] = enrich_minion_list(advisor, od.get("board"))
        opps.append(od)
    s["opponents"] = opps
    return s


def snapshot_signature(s: dict[str, Any]) -> tuple[Any, ...]:
    keys = (
        "turn", "phase", "gold", "tier", "health", "armor", "chronum", "lobby_races",
        "upgrade_price", "refresh_price",
        "hero_card_id", "hero_power_used", "hero_power_exhausted", "hero_powers",
        "in_timewarp", "bacon_in_timewarp", "pending_choice", "pending_options",
        "options_id", "client_options", "board", "shop", "hand", "opponents", "next_opponent_id",
    )
    return (json.dumps([s.get(key) for key in keys], sort_keys=True, ensure_ascii=False),)


class LatestJobWorker:
    """Run at most one background job at a time; newer submissions supersede waiting work."""

    def __init__(self, thread_name: str = "coach-worker") -> None:
        self._thread_name = thread_name
        self._lock = threading.Lock()
        self._pending = None
        self._active = False

    def submit(self, calculate: Callable[[], Any], publish: Callable[[Any], None] | None = None) -> None:
        with self._lock:
            self._pending = (calculate, publish)
            if self._active:
                return
            self._active = True
        threading.Thread(target=self._run, name=self._thread_name, daemon=True).start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._pending is None:
                    self._active = False
                    return
                calculate, publish = self._pending
                self._pending = None
            try:
                result = calculate()
                if publish is not None and result is not None:
                    publish(result)
            except Exception:
                continue


LatestPositioningWorker = LatestJobWorker


class CoachRuntime:
    """Self-contained live coaching engine for native Windows desktop app (read-only Power.log)."""

    def __init__(
        self,
        anchor: Path | None = None,
        auto_load_model: bool = True,
        auto_watch: bool = True,
        from_beginning: bool = False,
    ) -> None:
        self.anchor = anchor
        self.storage_warning: str | None = None
        try:
            self.data_dir = resolve_data_dir(anchor)
        except Exception as e:
            self.data_dir = _user_fallback_data_dir()
            self.storage_warning = f"本地数据目录不可写，已降级为内存存储：{e}"
        self.calibration_path = self.data_dir / "overlay_calibration.json"
        try:
            self.store = MatchStore(self.data_dir / "autotavern.db")
        except Exception as e:
            self.store = MatchStore(":memory:")
            self.storage_warning = f"本地数据目录不可写，已降级为内存存储：{e}"
        self.advisor = CoachAdvisor(device="cpu")
        self.watcher: PowerLogWatcher | None = None

        self._lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._analysis_worker = LatestJobWorker("coach-analysis")
        self._search_worker = LatestJobWorker("coach-search")
        self._positioning = LatestJobWorker("coach-positioning")
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []
        self._latest_live: dict[str, Any] | None = None
        self._watch_gen: int = 0
        self._snapshot_seq: int = 0
        self._latest_seq: int = 0
        self._last_sig: tuple[Any, ...] | None = None
        self._last_ts: float = 0.0
        self._last_error: str | None = None
        self._cached_log_dirs: list[str] = []
        self._cached_log_dirs_ts: float = 0.0

        if auto_load_model:
            self.auto_load_default_model()
        if auto_watch:
            self.start_watching(log_path="auto", from_beginning=from_beginning)

    def subscribe(self, fn: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if fn not in self._subscribers:
                self._subscribers.append(fn)

    def unsubscribe(self, fn: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if fn in self._subscribers:
                self._subscribers.remove(fn)

    def _emit_update(self) -> None:
        state = self.get_state()
        with self._lock:
            subs = list(self._subscribers)
        for fn in subs:
            try:
                fn(state)
            except Exception:
                pass

    def auto_load_default_model(self) -> dict[str, Any] | None:
        """Load coach_18m.onnx if present, else checkpoints/best.onnx, else newest valid ONNX."""
        for cand in discover_onnx_models(self.anchor):
            try:
                meta = self.load_model(cand, strict_contract=True)
                return meta
            except Exception as e:
                self._last_error = str(e)
                continue
        return None

    def load_model(self, model_path: str | Path, strict_contract: bool = True) -> dict[str, Any]:
        with self._infer_lock:
            meta = self.advisor.load_model(model_path, strict_contract=strict_contract)
            self._last_error = None
        self.reanalyze_latest()
        self._emit_update()
        return meta

    def list_available_models(self) -> list[Path]:
        return discover_onnx_models(self.anchor)

    def _analyze_enriched(self, enriched: dict[str, Any]) -> dict[str, Any]:
        return analyze_snapshot_state(
            self.advisor, enriched, combat_sims=256, pos_sims=192, search_budget_ms=450
        )

    def _is_stale(self, gen: int, seq: int) -> bool:
        with self._lock:
            return gen != self._watch_gen or seq != self._snapshot_seq

    def reanalyze_latest(self) -> None:
        """Re-run inference on the latest live snapshot after a hot model swap."""
        with self._lock:
            current = self._latest_live
            gen = self._watch_gen
            self._snapshot_seq += 1
            seq = self._snapshot_seq
        if not current or not current.get("snapshot"):
            return
        snap = current["snapshot"]
        with self._infer_lock:
            try:
                analysis = self._analyze_enriched(snap)
                with self._lock:
                    if gen == self._watch_gen and seq == self._snapshot_seq and self._latest_live is not None:
                        self._latest_live = {"snapshot": snap, "analysis": analysis, "updated_at": time.time()}
                        self._latest_seq = seq
            except Exception:
                pass

    def _on_snapshot(self, raw_snap: dict[str, Any], gen: int) -> None:
        """Non-blocking watcher callback: enqueue latest snapshot off the Power.log tail thread."""
        with self._lock:
            if gen != self._watch_gen:
                return
            self._snapshot_seq += 1
            seq = self._snapshot_seq
        self._analysis_worker.submit(lambda: self._process_snapshot(raw_snap, gen, seq))

    def _process_snapshot(self, raw_snap: dict[str, Any], gen: int, seq: int) -> None:
        if self._is_stale(gen, seq):
            return
        enriched = enrich_snapshot(self.advisor, raw_snap)
        sig = snapshot_signature(enriched)
        now = time.monotonic()
        pos_jobs: list[Callable[[], dict]] = []
        search_jobs: list[Callable[[], dict]] = []
        with self._infer_lock:
            with self._lock:
                if gen != self._watch_gen or seq != self._snapshot_seq:
                    return
                if sig == self._last_sig and (now - self._last_ts) < 0.7:
                    return
            try:
                analysis = analyze_snapshot_state(
                    self.advisor,
                    enriched,
                    positioning_sink=pos_jobs.append,
                    search_budget_ms=450,
                    search_sink=search_jobs.append,
                    search_cancel_check=lambda: self._is_stale(gen, seq),
                )
                payload = {"snapshot": enriched, "analysis": analysis, "updated_at": time.time()}
                with self._lock:
                    if gen != self._watch_gen or seq != self._snapshot_seq:
                        return
                    self._latest_live = payload
                    self._latest_seq = seq
                    self._last_sig = sig
                    self._last_ts = now
            except Exception:
                return
        self._emit_update()

        if search_jobs:
            run_search = search_jobs[0]

            def calc_search() -> dict | None:
                if self._is_stale(gen, seq):
                    return None
                with self._infer_lock:
                    if self._is_stale(gen, seq):
                        return None
                    result = run_search()
                return None if self._is_stale(gen, seq) else result

            def publish_search(advice: dict) -> None:
                with self._lock:
                    if gen != self._watch_gen or seq != self._snapshot_seq or self._latest_seq != seq:
                        return
                    if self._latest_live is None:
                        return
                    cur = self._latest_live
                    self._latest_live = {**cur, "analysis": {**cur["analysis"], "advice": advice}, "updated_at": time.time()}
                self._emit_update()

            self._search_worker.submit(calc_search, publish_search)

        if pos_jobs:
            def publish_pos(positioning: dict) -> None:
                with self._lock:
                    if gen != self._watch_gen or seq != self._snapshot_seq or self._latest_seq != seq:
                        return
                    if self._latest_live is None:
                        return
                    cur = self._latest_live
                    self._latest_live = {**cur, "analysis": {**cur["analysis"], "positioning": positioning}}
                self._emit_update()

            self._positioning.submit(pos_jobs[0], publish_pos)

    def start_watching(self, log_path: str = "auto", from_beginning: bool = False) -> dict[str, Any]:
        with self._lifecycle_lock:
            with self._lock:
                old = self.watcher
                self.watcher = None
                self._watch_gen += 1
                self._snapshot_seq += 1
                gen = self._watch_gen
                self._latest_seq = 0
                self._last_sig = None
                self._last_ts = 0.0
            if old and old.running:
                old.stop(join_timeout=0.15)

            new_watcher = PowerLogWatcher(
                log_path=log_path or "auto",
                store=self.store,
                patch_version=taverngym.game_version(),
                on_snapshot=lambda snap, g=gen: self._on_snapshot(snap, g),
            )
            new_watcher.start(from_beginning=from_beginning)
            with self._lock:
                self.watcher = new_watcher
            resolved = str(new_watcher.log_path) if new_watcher.log_path.is_file() else None
        self._emit_update()
        return {"started": True, "log_path": resolved}

    def stop_watching(self) -> None:
        with self._lifecycle_lock:
            with self._lock:
                old = self.watcher
                self.watcher = None
                self._watch_gen += 1
                self._snapshot_seq += 1
                self._latest_live = None
                self._latest_seq = 0
                self._last_sig = None
                self._last_ts = 0.0
            # Signal stop without blocking UI up to 2s on an already-invalidated in-flight inference
            if old and old.running:
                old.stop(join_timeout=0.15)
        self._emit_update()

    def _get_default_log_dirs_cached(self, ttl_sec: float = 15.0) -> list[str]:
        now = time.monotonic()
        if not self._cached_log_dirs or (now - self._cached_log_dirs_ts) >= ttl_sec:
            self._cached_log_dirs = detect_default_log_paths()
            self._cached_log_dirs_ts = now
        return list(self._cached_log_dirs)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            w = self.watcher
            running = bool(w and w.running)
            connected = bool(w and w.connected)
            log_file = str(w.log_path) if (w and w.log_path and w.log_path.is_file()) else None
            live = self._latest_live
            last_err = self._last_error
            storage_warn = self.storage_warning or (w.last_store_error if w else None)
        return {
            "engine": current_engine_contract(),
            "watcher_running": running,
            "watcher_path": log_file,
            "log_connected": connected,
            "default_log_dirs": self._get_default_log_dirs_cached(),
            "advisor_mode": "rl_hybrid" if self.advisor.has_model else "engine_lookahead",
            "advisor_model": dict(self.advisor.checkpoint_meta) if self.advisor.checkpoint_meta else None,
            "live": live,
            "last_error": last_err,
            "storage_warning": storage_warn,
        }

    def shutdown(self) -> None:
        self.stop_watching()
