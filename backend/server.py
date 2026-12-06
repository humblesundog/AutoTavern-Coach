"""FastAPI + WebSocket backend for AutoTavern Coach & Training Workbench.

Run:
    uvicorn backend.server:app --host 0.0.0.0 --port 8765 --reload
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import taverngym
from backend.art_cache import ArtCache
from training.coach.advisor import CoachAdvisor, analyze_snapshot_state, snapshot_to_game
from training.coach.runtime import LatestPositioningWorker, enrich_minion_list, enrich_snapshot, snapshot_signature
from training.config import PRESETS, get_preset
from training.data.card_features import prepare_card_table
from training.data.log_watcher import PowerLogWatcher, detect_default_log_paths, resolve_latest_power_log
from training.data.match_store import MatchStore
from training.data.powerlog_parser import PowerLogParser, parse_power_log_file
from training.eval.bench_eval import evaluate_checkpoint_on_bench, load_bench_game, load_tavernbench_tasks
from training.models.checkpoint import current_engine_contract, load_checkpoint
from training.rl.ppo_trainer import PPOTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"
SAMPLE_LOG = REPO_ROOT / "training" / "data" / "sample_power.log"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

app = FastAPI(title="AutoTavern Coach & Training Workbench", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = MatchStore(DATA_DIR / "autotavern.db")
art_cache = ArtCache(DATA_DIR / "art_cache")
advisor = CoachAdvisor(device="cpu")

# In-memory sandbox game sessions & background jobs
sandbox_sessions: dict[str, taverngym.Game] = {}
watcher: PowerLogWatcher | None = None
ws_clients: set[WebSocket] = set()
main_loop: asyncio.AbstractEventLoop | None = None
latest_live_payload: dict[str, Any] | None = None
_live_infer_lock = threading.Lock()
_live_positioning = LatestPositioningWorker()
_last_live_sig: tuple[Any, ...] | None = None
_last_live_ts: float = 0.0

DEFAULT_ONNX_CANDIDATES = (
    REPO_ROOT / "runs" / "s15_37_2_18m" / "coach_18m.onnx",
    REPO_ROOT / "runs" / "s15_37_2_18m" / "checkpoints" / "best.onnx",
)

train_state: dict[str, Any] = {
    "running": False,
    "preset": None,
    "run_dir": None,
    "started_at": None,
    "last_error": None,
    "metrics": [],
    "summary": None,
}
active_trainer: PPOTrainer | None = None


def _auto_load_default_model() -> None:
    if advisor.has_model:
        return
    for cand in DEFAULT_ONNX_CANDIDATES:
        if cand.is_file():
            try:
                advisor.load_model(cand, strict_contract=True)
                return
            except Exception:
                continue


def _enrich_minion_list(items: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return enrich_minion_list(advisor, items)


def _enrich_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    return enrich_snapshot(advisor, snap)


def _auto_start_default_watcher() -> None:
    global watcher
    if watcher and watcher.running:
        return
    try:
        start_log_watcher(WatcherStartReq(log_path="auto", from_beginning=False))
    except Exception:
        pass


@app.on_event("startup")
async def _on_startup() -> None:
    global main_loop
    main_loop = asyncio.get_running_loop()
    _auto_load_default_model()
    _auto_start_default_watcher()
    # Pre-seed sample match on first run so the UI immediately has real data to inspect
    if not store.list_matches(limit=1) and SAMPLE_LOG.is_file():
        for m in parse_power_log_file(SAMPLE_LOG, patch_version=taverngym.game_version(), mmr_estimate=8500):
            store.ingest_match(m)


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    if watcher and watcher.running:
        watcher.stop()


def _broadcast_ws(event_type: str, payload: dict[str, Any]) -> None:
    if main_loop is None or not ws_clients:
        return
    msg = json.dumps({"type": event_type, "data": payload}, ensure_ascii=False)

    async def _send_all() -> None:
        dead = []
        for ws in list(ws_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            ws_clients.discard(ws)

    asyncio.run_coroutine_threadsafe(_send_all(), main_loop)


# ---------------------------------------------------------------------------
# Status, Engine Contract & Card Art Proxy
# ---------------------------------------------------------------------------


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    import torch

    card_cache = DATA_DIR / "card_features.pt"
    cache_valid = False
    if card_cache.is_file():
        try:
            p = torch.load(card_cache, map_location="cpu", weights_only=True)
            cache_valid = p.get("source_hash") == current_engine_contract()["source_hash"]
        except Exception:
            cache_valid = False

    return {
        "engine": current_engine_contract(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "card_cache_ready": cache_valid,
        "advisor_mode": "rl_hybrid" if advisor.has_model else "engine_lookahead",
        "advisor_model": advisor.checkpoint_meta or None,
        "watcher_running": watcher.running if watcher else False,
        "watcher_path": str(watcher.log_path) if (watcher and watcher.log_path.is_file()) else None,
        "default_log_dirs": detect_default_log_paths(),
        "training_running": train_state["running"],
    }


@app.get("/api/art/{kind}/{card_id}")
def get_card_art(kind: str, card_id: str) -> Response:
    res = art_cache.get_image(kind, card_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Art unavailable")
    content, mime = res
    return Response(content=content, media_type=mime, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/catalog/names")
def get_catalog_names() -> dict[str, dict[str, Any]]:
    return {
        cid: {
            "name_zh": c.get("name_zh") or c.get("name") or cid,
            "name": c.get("name") or cid,
            "tier": c.get("tier", 0),
            "kind": c.get("kind", ""),
        }
        for cid, c in advisor.catalog.items()
    }


@app.get("/api/catalog/search")
def search_catalog(q: str = "", kind: str = "minion", limit: int = 25) -> list[dict]:
    q_low = q.strip().lower()
    out = []
    for c in advisor.catalog.values():
        if kind and c.get("kind") != kind:
            continue
        if kind == "minion" and (not c.get("in_pool") or not c.get("implemented")):
            continue
        if q_low:
            hay = f"{c.get('id', '')} {c.get('name', '')} {c.get('name_zh', '')}".lower()
            if q_low not in hay:
                continue
        out.append(
            {
                "id": c["id"],
                "name": c["name"],
                "name_zh": c.get("name_zh", c["name"]),
                "tier": c.get("tier", 1),
                "atk": c.get("atk", 0),
                "hp": c.get("hp", 0),
                "races": c.get("races", []),
                "text_zh": c.get("text_zh", c.get("text", "")),
            }
        )
        if len(out) >= limit:
            break
    out.sort(key=lambda x: (x["tier"], x["name_zh"]))
    return out


# ---------------------------------------------------------------------------
# Power.log Live Watcher, Upload & Opponent Library
# ---------------------------------------------------------------------------


class WatcherStartReq(BaseModel):
    log_path: str
    patch_version: str = ""
    mmr_estimate: int = 0
    from_beginning: bool = True


def _analyze_enriched_snapshot(enriched: dict[str, Any]) -> dict[str, Any]:
    return analyze_snapshot_state(advisor, enriched, combat_sims=256, pos_sims=192)


def _snap_signature(s: dict[str, Any]) -> tuple[Any, ...]:
    return snapshot_signature(s)

@app.post("/api/log/watch/start")
def start_log_watcher(req: WatcherStartReq) -> dict[str, Any]:
    global watcher, latest_live_payload, _last_live_sig, _last_live_ts
    # Validate requested path BEFORE stopping any active watcher
    raw_target = req.log_path.strip() or "auto"
    resolved = resolve_latest_power_log(raw_target)
    if raw_target.lower() != "auto":
        raw_p = Path(raw_target)
        if resolved is None or not resolved.is_file():
            raise HTTPException(status_code=400, detail=f"Log file not found: {req.log_path}")
        if not raw_p.is_dir() and resolved.suffix.lower() != ".log":
            raise HTTPException(status_code=400, detail=f"Invalid log path (must be a .log file or Logs directory): {req.log_path}")
    patch = req.patch_version or taverngym.game_version()

    if watcher and watcher.running:
        watcher.stop()
    latest_live_payload = None
    _last_live_sig = None
    _last_live_ts = 0.0

    def _on_snap(snap: dict) -> None:
        global latest_live_payload, _last_live_sig, _last_live_ts
        enriched = _enrich_snapshot(snap)
        sig = _snap_signature(enriched)
        now = time.monotonic()
        with _live_infer_lock:
            if sig == _last_live_sig:
                return
            latest_live_payload = None
            _broadcast_ws("live_snapshot", enriched)
            try:
                jobs = []
                analysis = analyze_snapshot_state(advisor, enriched, positioning_sink=jobs.append)
                payload = {"snapshot": enriched, "analysis": analysis, "updated_at": time.time()}
                latest_live_payload = payload
                _last_live_sig = sig
                _last_live_ts = now
                _broadcast_ws("live_advice", payload)
            except Exception:
                return
        if jobs:
            def publish(positioning: dict) -> None:
                global latest_live_payload
                with _live_infer_lock:
                    if latest_live_payload is not payload:
                        return
                    latest_live_payload = {**payload, "analysis": {**analysis, "positioning": positioning}}
                    _broadcast_ws("live_advice", latest_live_payload)

            _live_positioning.submit(jobs[0], publish)

    watcher = PowerLogWatcher(
        log_path=raw_target,
        store=store,
        patch_version=patch,
        mmr_estimate=req.mmr_estimate,
        on_snapshot=_on_snap,
    )
    watcher.start(from_beginning=req.from_beginning)
    return {"started": True, "log_path": str(watcher.log_path), "patch_version": patch}


@app.post("/api/log/watch/stop")
def stop_log_watcher() -> dict[str, Any]:
    if watcher and watcher.running:
        watcher.stop()
    return {"stopped": True}


@app.get("/api/live/latest")
def get_live_latest() -> dict[str, Any]:
    return {
        "watcher_running": watcher.running if watcher else False,
        "watcher_path": str(watcher.log_path) if (watcher and watcher.log_path.is_file()) else None,
        "live": latest_live_payload,
    }


@app.post("/api/log/import-sample")
def import_sample_log() -> dict[str, Any]:
    if not SAMPLE_LOG.is_file():
        raise HTTPException(status_code=404, detail="sample_power.log missing")
    matches = parse_power_log_file(SAMPLE_LOG, patch_version=taverngym.game_version(), mmr_estimate=9000)
    results = [store.ingest_match(m) for m in matches]
    return {"imported": len(results), "matches": results}


@app.post("/api/log/upload")
async def upload_power_log(
    file: UploadFile = File(...),
    patch_version: str = "",
    mmr_estimate: int = 0,
) -> dict[str, Any]:
    raw = (await file.read()).decode("utf-8", errors="ignore")
    parser = PowerLogParser(
        patch_version=patch_version or taverngym.game_version(),
        mmr_estimate=mmr_estimate,
    )
    parser.feed_lines(raw.splitlines())
    matches = parser.finalize()
    results = [store.ingest_match(m) for m in matches]
    return {"filename": file.filename, "imported": len(results), "matches": results}


@app.get("/api/log/matches")
def list_matches(patch_version: str | None = None, limit: int = 50) -> list[dict]:
    rows = store.list_matches(patch_version=patch_version, limit=limit)
    out = []
    for r in rows:
        item = dict(r)
        if item.get("local_hero"):
            item["local_hero_zh"] = advisor.card_name_zh(item["local_hero"], default_label="未知英雄")
        out.append(item)
    return out


@app.get("/api/log/matches/{match_id}/turns")
def get_match_turns(match_id: str) -> list[dict]:
    turns = store.get_match_turns(match_id)
    if not turns:
        raise HTTPException(status_code=404, detail="Match not found")
    return [_enrich_snapshot(t) for t in turns]


@app.post("/api/log/analyze-snapshot")
def analyze_log_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    enriched = _enrich_snapshot(snapshot)
    return _analyze_enriched_snapshot(enriched)


@app.get("/api/data/opponent-library")
def opponent_library_stats(patch_version: str | None = None) -> dict[str, Any]:
    return store.opponent_library_stats(patch_version=patch_version)


@app.post("/api/data/opponent-library/export")
def export_opponent_library(patch_version: str | None = None, min_mmr: int = 0) -> dict[str, Any]:
    tag = (patch_version or "all").replace("/", "_")
    out = DATA_DIR / f"opponent_library_{tag}.jsonl"
    return store.export_opponent_library(out, patch_version=patch_version, min_mmr=min_mmr)


# ---------------------------------------------------------------------------
# Interactive Sandbox & TavernBench Quiz
# ---------------------------------------------------------------------------


class SandboxNewReq(BaseModel):
    seed: int = 42
    state_json: str | None = None


class SandboxStepReq(BaseModel):
    action: int


class SandboxDebugReq(BaseModel):
    cmd: dict[str, Any]


class SandboxAutoplayReq(BaseModel):
    mode: Literal["turn", "match"] = "turn"
    max_steps: int = 80


def _advance_sandbox_bots(g: taverngym.Game) -> None:
    for _ in range(500):
        if g.is_over() or g.needs_action(0):
            break
        progressed = False
        for p in range(1, g.num_players):
            if g.needs_action(p):
                g.step(p, g.bot_action(p))
                progressed = True
        if not progressed:
            break


def _pick_sandbox_action(g: taverngym.Game) -> int:
    import numpy as np

    mask = np.frombuffer(g.legal_mask(0), dtype=np.uint8).astype(bool)
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        return 0
    if advisor.has_model:
        f_b, c_b = g.observe(0)
        f_np = np.frombuffer(f_b, dtype="<f4").copy()
        c_np = np.frombuffer(c_b, dtype="<i4").copy()
        logits_np, _, _ = advisor.infer(f_np, c_np, mask)
        return int(legal[int(np.argmax(logits_np[legal]))])
    return int(g.bot_action(0))


@app.post("/api/sandbox/{sid}/autoplay")
def sandbox_autoplay(sid: str, req: SandboxAutoplayReq) -> dict[str, Any]:
    g = sandbox_sessions.get(sid)
    if g is None:
        raise HTTPException(status_code=404, detail="Sandbox session not found")
    start_turn = g.turn
    limit = max(1, min(400, req.max_steps))
    trace: list[dict[str, Any]] = []

    for _ in range(limit):
        if g.is_over():
            break
        if req.mode == "turn" and g.turn != start_turn:
            break
        if not g.needs_action(0):
            _advance_sandbox_bots(g)
            if g.is_over() or (req.mode == "turn" and g.turn != start_turn):
                break
        if not g.needs_action(0):
            break
        view_before = json.loads(g.view(0))
        act = _pick_sandbox_action(g)
        label_zh, _ = advisor._describe_action(act, view_before)
        g.step(0, act)
        trace.append({"turn": int(g.turn), "action": act, "label_zh": label_zh})
        _advance_sandbox_bots(g)

    return {
        "session_id": sid,
        "is_over": g.is_over(),
        "placements": list(g.placements()) if g.is_over() else None,
        "steps_taken": trace,
        "view": json.loads(g.view(0)),
        "advice": advisor.recommend(g, seat=0, top_k=5, combat_sims=256) if not g.is_over() else None,
    }


@app.post("/api/sandbox/new")
def sandbox_new(req: SandboxNewReq) -> dict[str, Any]:
    sid = uuid.uuid4().hex[:10]
    if req.state_json:
        g = load_bench_game(req.state_json)
    else:
        g = taverngym.Game(req.seed)
        # Advance through hero select automatically if requested so user lands in Recruit phase
        for _ in range(200):
            v = json.loads(g.view(0))
            if g.turn >= 1 and v["phase"] == "recruit" and g.needs_action(0):
                break
            for p in range(g.num_players):
                if g.needs_action(p):
                    g.step(p, g.bot_action(p))
    sandbox_sessions[sid] = g
    return {
        "session_id": sid,
        "view": json.loads(g.view(0)),
        "advice": advisor.recommend(g, seat=0, top_k=5, combat_sims=256),
    }


@app.post("/api/sandbox/{sid}/step")
def sandbox_step(sid: str, req: SandboxStepReq) -> dict[str, Any]:
    g = sandbox_sessions.get(sid)
    if g is None:
        raise HTTPException(status_code=404, detail="Sandbox session not found")
    try:
        g.step(0, req.action)
        # Let scripted bots advance other seats until seat 0 needs action again or game ends
        for _ in range(500):
            if g.is_over() or g.needs_action(0):
                break
            progressed = False
            for p in range(1, g.num_players):
                if g.needs_action(p):
                    g.step(p, g.bot_action(p))
                    progressed = True
            if not progressed:
                break
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "session_id": sid,
        "is_over": g.is_over(),
        "view": json.loads(g.view(0)),
        "advice": advisor.recommend(g, seat=0, top_k=5, combat_sims=256) if not g.is_over() else None,
    }


@app.post("/api/sandbox/{sid}/optimize-position")
def sandbox_optimize_position(sid: str, sims: int = 256) -> dict[str, Any]:
    g = sandbox_sessions.get(sid)
    if g is None:
        raise HTTPException(status_code=404, detail="Sandbox session not found")
    return advisor.optimize_positioning(g, seat=0, sims_per_eval=sims)


@app.post("/api/sandbox/{sid}/debug")
def sandbox_debug(sid: str, req: SandboxDebugReq) -> dict[str, Any]:
    g = sandbox_sessions.get(sid)
    if g is None:
        raise HTTPException(status_code=404, detail="Sandbox session not found")
    try:
        res = json.loads(g.debug(json.dumps(req.cmd)))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "debug_result": res,
        "view": json.loads(g.view(0)),
        "advice": advisor.recommend(g, seat=0, top_k=5, combat_sims=192),
    }


@app.get("/api/quiz/tasks")
def get_quiz_tasks(category: str | None = None, limit: int = 24) -> list[dict]:
    return load_tavernbench_tasks(category=category, with_state_only=True, limit=limit)


# ---------------------------------------------------------------------------
# Training Workbench (Presets, Card Cache, Smoke/RL Control, Checkpoints & ONNX)
# ---------------------------------------------------------------------------


@app.get("/api/train/presets")
def get_train_presets() -> dict[str, Any]:
    return {k: v.to_dict() for k, v in PRESETS.items()}


@app.post("/api/train/prepare-cards")
def api_prepare_cards(force: bool = True) -> dict[str, Any]:
    payload = prepare_card_table(cache_path=DATA_DIR / "card_features.pt", force=force)
    return {
        "game_version": payload["game_version"],
        "source_hash": payload["source_hash"],
        "n_cards": payload["n_cards"],
        "static_shape": list(payload["static"].shape),
        "text_shape": list(payload["text_emb"].shape),
        "text_encoder": payload["text_encoder"],
    }


class TrainStartReq(BaseModel):
    preset: str = "smoke"
    iterations: int = 3
    run_name: str = ""
    resume: bool = True


@app.post("/api/train/start")
def start_training(req: TrainStartReq) -> dict[str, Any]:
    global active_trainer
    if train_state["running"]:
        raise HTTPException(status_code=409, detail="Training job already running")

    cfg = get_preset(req.preset)  # type: ignore[arg-type]
    if req.iterations > 0:
        cfg.ppo.total_iterations = req.iterations
    run_name = req.run_name or f"{req.preset}_{int(time.time())}"
    cfg.ppo.run_dir = str(RUNS_DIR / run_name)

    train_state.update(
        {
            "running": True,
            "preset": req.preset,
            "run_dir": cfg.ppo.run_dir,
            "started_at": time.time(),
            "last_error": None,
            "metrics": [],
            "summary": None,
        }
    )

    def _worker() -> None:
        global active_trainer
        try:
            trainer = PPOTrainer(
                cfg,
                card_cache_path=DATA_DIR / "card_features.pt",
                on_metric=lambda rec: (
                    train_state["metrics"].append(rec),
                    _broadcast_ws("train_metric", rec),
                ),
            )
            active_trainer = trainer
            summary = trainer.train(resume="auto" if req.resume else None)
            train_state["summary"] = summary
            _broadcast_ws("train_done", summary)
        except Exception as e:
            train_state["last_error"] = str(e)
            _broadcast_ws("train_error", {"error": str(e)})
        finally:
            train_state["running"] = False
            active_trainer = None

    threading.Thread(target=_worker, daemon=True, name="autotavern-trainer").start()
    return {"started": True, "preset": req.preset, "run_dir": cfg.ppo.run_dir}


@app.post("/api/train/stop")
def stop_training() -> dict[str, Any]:
    if active_trainer is not None:
        active_trainer.request_stop()
    return {"stop_requested": True}


@app.get("/api/train/status")
def get_training_status() -> dict[str, Any]:
    return train_state


@app.get("/api/train/checkpoints")
def list_checkpoints() -> list[dict[str, Any]]:
    out = []
    if RUNS_DIR.is_dir():
        candidates = list(RUNS_DIR.rglob("*.pt")) + list(RUNS_DIR.rglob("*.onnx"))
        for ckpt in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
            out.append(
                {
                    "path": str(ckpt),
                    "rel_path": str(ckpt.relative_to(REPO_ROOT)),
                    "format": ckpt.suffix.lstrip(".").lower(),
                    "size_mb": round(ckpt.stat().st_size / (1024 * 1024), 2),
                    "mtime": ckpt.stat().st_mtime,
                }
            )
    return out[:40]


class LoadModelReq(BaseModel):
    checkpoint_path: str


class EvalBenchReq(BaseModel):
    checkpoint_path: str | None = None
    max_tasks: int = 32
    combat_sims: int = 64


@app.post("/api/coach/load-model")
def api_load_coach_model(req: LoadModelReq) -> dict[str, Any]:
    try:
        with _live_infer_lock:
            meta = advisor.load_model(req.checkpoint_path)
        return {"loaded": True, "meta": meta}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/coach/unload-model")
def api_unload_coach_model() -> dict[str, Any]:
    with _live_infer_lock:
        advisor.unload_model()
    return {"loaded": False}


@app.post("/api/train/export-onnx")
def api_export_onnx(req: LoadModelReq) -> dict[str, Any]:
    try:
        model, payload = load_checkpoint(req.checkpoint_path, device="cpu", strict_contract=True)
        out = Path(req.checkpoint_path).with_suffix(".onnx")
        model.export_onnx(out)
        meta_p = out.with_suffix(out.suffix + ".meta.json")
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            meta["iteration"] = int(payload.get("iteration", 0))
            meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"exported": True, "onnx_path": str(out), "size_mb": round(out.stat().st_size / (1024 * 1024), 2)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/train/eval-bench")
def api_eval_bench(req: EvalBenchReq) -> dict[str, Any]:
    try:
        return evaluate_checkpoint_on_bench(
            ckpt_path=req.checkpoint_path,
            max_tasks=max(4, min(128, req.max_tasks)),
            combat_sims=max(16, min(512, req.combat_sims)),
            device="cpu",
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------------
# WebSocket & Frontend Static SPA
# ---------------------------------------------------------------------------


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        if watcher and watcher.latest_snapshot:
            await websocket.send_text(
                json.dumps({"type": "live_snapshot", "data": _enrich_snapshot(watcher.latest_snapshot)}, ensure_ascii=False)
            )
        if latest_live_payload is not None:
            await websocket.send_text(json.dumps({"type": "live_advice", "data": latest_live_payload}, ensure_ascii=False))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        ws_clients.discard(websocket)


if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path.startswith("ws/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST / full_path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-store"})
