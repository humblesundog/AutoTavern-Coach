"""Automated tests for AutoTavern Coach native desktop shell, runtime, and Chinese naming."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.server import app
from training.coach.advisor import (
    CoachAdvisor,
    _remap_recommendation_slots,
    analyze_snapshot_state,
    is_raw_card_id,
    is_valid_zh_name,
    phase_name_zh,
    snapshot_to_game_with_slot_map,
)
from training.coach.overlay import WindowRect, compute_target_boxes, load_calibration, sample_demo_payload
from training.coach.runtime import CoachRuntime, discover_onnx_models, enrich_snapshot, resolve_asset_path
from training.data.log_watcher import PowerLogWatcher, resolve_latest_power_log
from training.data.match_store import MatchStore

_RAW_ID_RE = re.compile(r"\b(?:BG\d+[A-Z]?|TB_Bacon\w*|BGS)_[A-Za-z0-9_]+\b")


def test_chinese_card_name_never_leaks_raw_ids_or_english_unlocalized():
    adv = CoachAdvisor(device="cpu")
    assert adv.card_name_zh("BG_CFM_315") == "雄斑虎"
    assert not is_raw_card_id(adv.card_name_zh("BG_CFM_315"))

    # Embedded raw IDs inside mixed Chinese strings must be detected & rejected
    assert is_raw_card_id("不存在 BG99_888")
    assert not is_valid_zh_name("不存在 BG99_888")
    assert not is_valid_zh_name("Darkgaze Mass Blood Gem")
    assert not is_valid_zh_name("[DNT] Placeholder")
    assert adv.card_name_zh("BG99_888", fallback="不存在 BG99_888") == "未知卡牌"

    # Every catalog entry resolved through card_name_zh must return a clean Chinese label
    for cid in adv.catalog:
        zh = adv.card_name_zh(cid)
        assert is_valid_zh_name(zh), f"Non-Chinese or raw ID returned for {cid}: {zh}"

    # Unknown future-patch CardIDs must fall back to clean Chinese labels, never raw IDs
    for unknown_id in ("BG99_999", "BG40_123_G", "TB_BaconShop_HERO_999", "BG40_HERO_100_SKIN_A", "BG40_HP_001"):
        zh = adv.card_name_zh(unknown_id)
        assert is_valid_zh_name(zh), f"Invalid fallback for {unknown_id}: {zh}"

    assert phase_name_zh("recruit") == "招募阶段"
    assert phase_name_zh("combat") == "战斗阶段"

    # Demo payload must use official Blizzard Chinese names
    demo = sample_demo_payload()
    demo_text = json.dumps(demo, ensure_ascii=False)
    assert "布莱恩·铜须" in demo_text
    assert "爆裂飓风" in demo_text
    assert "狂战斧" not in demo_text

    raw_snap = {
        "turn": 5,
        "phase": "recruit",
        "gold": 7,
        "tier": 3,
        "health": 32,
        "armor": 4,
        "hero_card_id": "BG99_HERO_888",
        "hero_power_card_id": "BG99_HP_888",
        "board": [{"entity_id": 1, "card_id": "BG_CFM_315", "atk": 2, "hp": 2}],
        "shop": [{"entity_id": 2, "card_id": "BG99_555", "atk": 4, "hp": 4}],
        "hand": [],
        "opponents": [{"player_id": 2, "hero_card_id": "BG99_HERO_777", "board": [{"card_id": "BG99_444", "atk": 3, "hp": 3}]}],
    }
    enriched = enrich_snapshot(adv, raw_snap)
    assert enriched["phase_zh"] == "招募阶段"
    assert enriched["board"][0]["name_zh"] == "雄斑虎"
    for field in (
        enriched["hero_name_zh"],
        enriched["hero_power_name_zh"],
        enriched["shop"][0]["name_zh"],
        enriched["opponents"][0]["hero_name_zh"],
        enriched["opponents"][0]["board"][0]["name_zh"],
    ):
        assert is_valid_zh_name(field), f"Invalid enriched field: {field}"


def test_combat_and_timewarp_suppress_recruit_actions_and_remap_unknown_slots():
    adv = CoachAdvisor(device="cpu")
    combat_snap = {
        "turn": 6,
        "phase": "combat",
        "gold": 0,
        "tier": 4,
        "health": 25,
        "armor": 0,
        "board": [{"entity_id": 1, "card_id": "BG_CFM_315", "atk": 4, "hp": 4}],
        "shop": [],
        "hand": [],
        "opponents": [],
    }
    res = analyze_snapshot_state(adv, combat_snap, combat_sims=64, pos_sims=32)
    assert res["advice"]["recommendations"] == []
    assert res["advice"]["phase_suppressed"] is True
    assert res["advice"]["combat_odds"] is not None
    assert res["positioning"] is None

    # Timewarp / pending choice suppresses unreliable slot overlay AND changes dedup signature
    from training.coach.runtime import snapshot_signature

    base_sig = snapshot_signature(dict(combat_snap, phase="recruit", in_timewarp=False))
    tw_snap = dict(combat_snap, phase="recruit", in_timewarp=True)
    assert snapshot_signature(tw_snap) != base_sig
    tw_res = analyze_snapshot_state(adv, tw_snap, combat_sims=64, pos_sims=32)
    assert tw_res["advice"]["recommendations"] == []
    assert tw_res["advice"]["phase_suppressed"] is True

    # Unknown card at shop slot 0 must NOT shift slot 1's buy target left to slot 0
    mixed_snap = {
        "turn": 3,
        "phase": "recruit",
        "gold": 5,
        "tier": 2,
        "health": 30,
        "armor": 0,
        "board": [],
        "hand": [],
        "shop": [
            {"entity_id": 10, "card_id": "BG99_UNKNOWN_NEW_CARD", "atk": 3, "hp": 3},
            {"entity_id": 11, "card_id": "BG_CFM_315", "atk": 1, "hp": 1},
        ],
        "opponents": [],
    }
    _, slot_map = snapshot_to_game_with_slot_map(mixed_snap)
    assert slot_map["shop"] == [1]
    assert slot_map["shop_total"] == 2
    remapped = _remap_recommendation_slots(
        [{"label_zh": "购买酒馆 [1] 雄斑虎", "target": {"kind": "buy", "slot": 0, "total": 1, "name_zh": "雄斑虎"}}],
        slot_map,
    )
    assert remapped[0]["target"]["slot"] == 1
    assert remapped[0]["target"]["total"] == 2
    assert "[2]" in remapped[0]["label_zh"]


def test_strict_onnx_contract_rejects_mismatched_tensor_shapes_atomically(tmp_path: Path):
    old_onnx = Path("runs/base_18m_37_0_2/coach_18m.onnx")
    cur_meta = Path("runs/s15_37_2_18m/checkpoints/best.onnx.meta.json")
    cur_onnx = Path("runs/s15_37_2_18m/checkpoints/best.onnx")
    if not (old_onnx.is_file() and cur_meta.is_file() and cur_onnx.is_file()):
        pytest.skip("Model artifacts unavailable")

    adv = CoachAdvisor(device="cpu")
    adv.load_model(cur_onnx, strict_contract=True)
    prev_session = adv.onnx_session
    assert prev_session is not None

    # Spoof current sidecar next to an older-patch ONNX with incompatible input dim (3227 vs 3317)
    spoof_onnx = tmp_path / "spoof.onnx"
    shutil.copy2(old_onnx, spoof_onnx)
    shutil.copy2(cur_meta, tmp_path / "spoof.onnx.meta.json")

    with pytest.raises(RuntimeError, match="ONNX tensor contract violation"):
        adv.load_model(spoof_onnx, strict_contract=True)
    # Previous valid session must remain intact on failed load
    assert adv.onnx_session is prev_session


def test_pause_watching_is_nonblocking_and_clears_stale_live_state(tmp_path: Path):
    rt = CoachRuntime(anchor=tmp_path, auto_load_model=False, auto_watch=False)
    try:
        log_file = tmp_path / "Power.log"
        log_file.write_text("", encoding="utf-8")
        rt.start_watching(log_path=str(log_file), from_beginning=False)
        gen_before = rt._watch_gen

        # Seed a live payload and verify stop_watching returns promptly without deadlock & clears live
        with rt._lock:
            rt._latest_live = {"snapshot": {"turn": 3}, "analysis": {}}
        t0 = time.perf_counter()
        rt.stop_watching()
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.6, f"stop_watching blocked for {elapsed:.2f}s"
        assert rt.get_state()["live"] is None

        # A stale callback from the old generation must be ignored
        rt._on_snapshot({"turn": 4, "phase": "recruit", "board": [], "shop": [], "hand": []}, gen_before)
        assert rt.get_state()["live"] is None
    finally:
        rt.shutdown()


def test_watcher_rotation_and_store_error_isolation(tmp_path: Path):
    class FailingStore(MatchStore):
        def ingest_match(self, match):  # type: ignore[override]
            raise RuntimeError("simulated sqlite disk error")

    log_file = tmp_path / "Power.log"
    log_file.write_text("", encoding="utf-8")
    store = FailingStore(":memory:")
    watcher = PowerLogWatcher(log_path=log_file, store=store, poll_interval=0.05)
    watcher.start(from_beginning=True)
    try:
        assert resolve_latest_power_log(tmp_path) == log_file
        # Truncate / recreate log in place; watcher should survive and keep running
        log_file.write_text("D 00:00:01.000 GameState.DebugPrintPower() - CREATE_GAME\n", encoding="utf-8")
        time.sleep(0.15)
        log_file.write_text("D 00:00:02.000 GameState.DebugPrintPower() - CREATE_GAME\n", encoding="utf-8")
        time.sleep(0.15)
        assert watcher.running
    finally:
        watcher.stop()


def test_in_memory_match_store_works():
    ms = MatchStore(":memory:")
    assert ms.list_matches() == []


def test_runtime_auto_loads_onnx_model_and_assets():
    models = discover_onnx_models()
    assert len(models) >= 1, "Expected at least one trained ONNX model in runs/"
    assert resolve_asset_path("coach.ico").is_file()
    assert resolve_asset_path("coach.png").is_file()

    rt = CoachRuntime(auto_load_model=True, auto_watch=False)
    try:
        st = rt.get_state()
        assert st["advisor_mode"] == "rl_hybrid"
        assert st["advisor_model"]["backend"] == "onnx_cpu"
        assert Path(st["advisor_model"]["path"]).is_file()
    finally:
        rt.shutdown()


def test_overlay_target_boxes_and_mixed_dpi_mapping():
    cal = load_calibration(Path("nonexistent_cal_for_test.json"))
    win = WindowRect(left=0, top=0, width=2560, height=1440)
    b1, b2, badge = compute_target_boxes(
        win,
        cal,
        {"kind": "play", "hand_idx": 0, "hand_total": 3, "board_pos": 2, "board_total": 4, "name_zh": "雄斑虎"},
    )
    assert b1 is not None and b2 is not None
    assert badge == "打出 雄斑虎"
    assert not _RAW_ID_RE.search(badge)

    # Mixed DPI dual-monitor: primary 100% (0..1920), secondary 150% starting at x=1920
    from desktop.qt_overlay import MonitorGeometry, map_physical_rect_to_logical

    monitors = [
        MonitorGeometry(phys_left=0, phys_top=0, phys_right=1920, phys_bottom=1080, log_left=0, log_top=0, dpr=1.0),
        MonitorGeometry(phys_left=1920, phys_top=0, phys_right=4800, phys_bottom=1620, log_left=1920, log_top=0, dpr=1.5),
    ]
    sec_win = WindowRect(left=2700, top=150, width=1920, height=1080)
    logical, dpr = map_physical_rect_to_logical(sec_win, monitors)
    assert dpr == 1.5
    assert logical.x() == 2440
    assert logical.y() == 100
    assert logical.width() == 1280
    assert logical.height() == 720


def test_backend_watcher_rejects_non_log_files_without_stopping_active_watcher(tmp_path: Path):
    valid_log = tmp_path / "Power.log"
    valid_log.write_text("", encoding="utf-8")
    not_a_log = tmp_path / "secret.ini"
    not_a_log.write_text("key=value", encoding="utf-8")
    with TestClient(app) as client:
        ok = client.post("/api/log/watch/start", json={"log_path": str(valid_log)})
        assert ok.status_code == 200
        resp = client.post("/api/log/watch/start", json={"log_path": str(not_a_log)})
        assert resp.status_code == 400
        # Active watcher must still be running after rejected request
        latest = client.get("/api/live/latest").json()
        assert latest["watcher_running"] is True
        assert latest["watcher_path"] == str(valid_log)


def test_pyside6_main_window_and_overlay_controls():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from desktop.coach_app import CoachMainWindow, _short_log_label, load_app_icon

    app_qt = QApplication.instance() or QApplication([])
    icon = load_app_icon()
    assert not icon.isNull()
    assert _short_log_label(r"E:\Hearthstone\Logs\Hearthstone_2026_12_03_21_44_05\Power.log") == "Power.log (12-03 21:44)"

    rt = CoachRuntime(auto_load_model=True, auto_watch=False)
    win = CoachMainWindow(runtime=rt, app_icon=icon, demo=True)
    try:
        assert "监听" in win.btn_watch.text()
        assert "F8" in win.btn_overlay.text()
        assert "F9" in win.btn_calibrate.text()
        assert "模型" in win.btn_model.text()

        win.overlay.set_overlay_enabled(False)
        assert "开启屏幕标注" in win.btn_overlay.text()
        win.overlay.set_overlay_enabled(True)
        assert "隐藏屏幕标注" in win.btn_overlay.text()

        assert not _RAW_ID_RE.search(win.lbl_hero_turn.text())
        assert not _RAW_ID_RE.search(win.lbl_pos_order.text())
        assert "布莱恩·铜须" in win.lbl_pos_order.text()
    finally:
        win.overlay.close()
        win._poll_timer.stop()
        win.tray.hide()
        win.close()
        rt.shutdown()


def test_runtime_snapshot_decouples_search_merges_positioning_and_drops_stale(tmp_path: Path, monkeypatch):
    import threading
    from training.coach import runtime as runtime_mod

    rt = CoachRuntime(anchor=tmp_path, auto_load_model=False, auto_watch=False)
    try:
        gen = rt._watch_gen
        search_started = threading.Event()
        release_search = threading.Event()
        pos_done = threading.Event()
        updates: list[dict] = []
        rt.subscribe(lambda st: updates.append(st))

        def fake_analyze(advisor, snapshot, positioning_sink=None, search_budget_ms=0, search_sink=None, search_cancel_check=None):
            turn = snapshot["turn"]
            base_advice = {
                "mode": "rl_hybrid",
                "recommendations": [{"action": 1, "label_zh": f"纯策略T{turn}", "prob": 0.55}],
                "search_used": False,
            }
            if search_sink is not None:
                def run_search():
                    search_started.set()
                    release_search.wait(timeout=2.0)
                    if search_cancel_check and search_cancel_check():
                        return base_advice
                    return {
                        "mode": "rl_hybrid",
                        "recommendations": [{"action": 2, "label_zh": f"搜索重排T{turn}", "prob": 0.45}],
                        "search_used": True,
                    }
                search_sink(run_search)
            if positioning_sink is not None:
                def run_pos():
                    pos_done.set()
                    return {"improved": True, "best_order": [{"name_zh": f"站位T{turn}"}], "delta_win": 0.05}
                positioning_sink(run_pos)
            return {"game_view": {}, "advice": base_advice, "positioning": None}

        monkeypatch.setattr(runtime_mod, "analyze_snapshot_state", fake_analyze)

        # 1. _on_snapshot must return immediately without blocking on search
        t0 = time.perf_counter()
        rt._on_snapshot({"turn": 5, "phase": "recruit", "board": [], "shop": [], "hand": []}, gen)
        assert (time.perf_counter() - t0) < 0.05

        assert search_started.wait(timeout=2.0)
        assert pos_done.wait(timeout=2.0)
        # Fast pure-policy advice is already live while search is still running
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            live = rt.get_state()["live"]
            if live and live["analysis"].get("positioning") is not None:
                break
            time.sleep(0.01)
        live_mid = rt.get_state()["live"]
        assert live_mid["analysis"]["advice"]["recommendations"][0]["label_zh"] == "纯策略T5"
        assert live_mid["analysis"]["positioning"]["best_order"][0]["name_zh"] == "站位T5"

        # 2. When search completes for the same seq, it updates advice WITHOUT clobbering positioning
        release_search.set()
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            live = rt.get_state()["live"]
            if live and live["analysis"]["advice"].get("search_used") is True:
                break
            time.sleep(0.01)
        live_after = rt.get_state()["live"]
        assert live_after["analysis"]["advice"]["recommendations"][0]["label_zh"] == "搜索重排T5"
        assert live_after["analysis"]["positioning"]["best_order"][0]["name_zh"] == "站位T5"

        # 3. Stale search from turn 6 must be cancelled/discarded when turn 7 arrives
        search_started.clear()
        release_search.clear()
        rt._on_snapshot({"turn": 6, "phase": "recruit", "board": [], "shop": [], "hand": []}, gen)
        assert search_started.wait(timeout=2.0)
        rt._on_snapshot({"turn": 7, "phase": "recruit", "board": [], "shop": [], "hand": []}, gen)
        release_search.set()
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            live = rt.get_state()["live"]
            if live and live["snapshot"]["turn"] == 7 and live["analysis"]["advice"].get("search_used") is True:
                break
            time.sleep(0.01)
        live_final = rt.get_state()["live"]
        assert live_final["snapshot"]["turn"] == 7
        assert live_final["analysis"]["advice"]["recommendations"][0]["label_zh"] == "搜索重排T7"
    finally:
        rt.shutdown()


def test_search_rerank_respects_timewarp_margin_and_cancel_check():
    from training.coach.advisor import CoachAdvisor

    adv = CoachAdvisor(device="cpu")
    adv.model = object()  # satisfies has_model without loading weights
    confident_tw = {
        "recommendations": [
            {"action": 30, "prob": 0.788},
            {"action": 31, "prob": 0.212},
        ]
    }
    assert adv._should_search_rerank(confident_tw, choice_kind="timewarp") is False
    assert adv._should_search_rerank(confident_tw, choice_kind=None) is False
    assert adv._should_search_rerank(confident_tw, choice_kind="hero_select") is True

    close_tw = {
        "recommendations": [
            {"action": 30, "prob": 0.55},
            {"action": 31, "prob": 0.45},
        ]
    }
    assert adv._should_search_rerank(close_tw, choice_kind="timewarp") is True
    # Cancelled search returns original rec untouched
    out = adv.search_rerank(None, close_tw, choice_kind="timewarp", time_budget_ms=450, cancel_check=lambda: True)  # type: ignore[arg-type]
    assert out is close_tw

