"""AutoTavern Coach — Native Windows Desktop Application (PySide6).

Zero-config read-only Hearthstone Battlegrounds live coach:
- Automatically loads best CPU ONNX model (coach_18m.onnx -> checkpoints/best.onnx).
- Automatically starts read-only Power.log listener (no path configuration required).
- Provides 4 minimalist core controls: Listen, Screen Overlay (F8), Calibrate (F9), Switch Model.
- 100% official Blizzard Chinese card names (name_zh), never exposes BGxx/TB_ internal IDs.
- Never automates mouse/keyboard input or injects into Hearthstone.
"""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from desktop.qt_overlay import QtCoachOverlay
from training.coach.advisor import phase_name_zh
from training.coach.overlay import sample_demo_payload
from training.coach.runtime import CoachRuntime, resolve_asset_path, resolve_runs_dirs

APP_USER_MODEL_ID = "AutoTavern.Coach.Desktop.1"


def _set_windows_app_id() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass


_SESSION_DIR_RE = re.compile(r"^Hearthstone_\d{4}_(\d{2})_(\d{2})_(\d{2})_(\d{2})_\d{2}$")


def _short_log_label(path_str: str | None) -> str:
    if not path_str:
        return "等待炉石启动"
    p = Path(path_str)
    if p.parent:
        m = _SESSION_DIR_RE.match(p.parent.name)
        if m:
            return f"{p.name} ({m.group(1)}-{m.group(2)} {m.group(3)}:{m.group(4)})"
        if p.parent.name.startswith("Hearthstone_"):
            return f"{p.name} ({p.parent.name[-8:]})"
    return p.name


class CombatOddsBar(QWidget):
    """Smooth three-segment Win / Tie / Loss visual bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._win = 0.0
        self._tie = 0.0
        self._loss = 0.0
        self.setFixedHeight(10)

    def set_odds(self, win: float, tie: float, loss: float) -> None:
        self._win = max(0.0, float(win))
        self._tie = max(0.0, float(tie))
        self._loss = max(0.0, float(loss))
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1E293B"))
        painter.drawRoundedRect(QRectF(0, 0, w, h), h * 0.5, h * 0.5)

        total = self._win + self._tie + self._loss
        if total <= 1e-6:
            painter.end()
            return

        x = 0.0
        for val, color in (
            (self._win, "#22C55E"),
            (self._tie, "#64748B"),
            (self._loss, "#EF4444"),
        ):
            seg_w = w * (val / total)
            if seg_w > 0.5:
                painter.setBrush(QColor(color))
                painter.drawRoundedRect(QRectF(x, 0, seg_w, h), 3.0, 3.0)
                x += seg_w
        painter.end()


class RecommendationItem(QFrame):
    """Single recommendation row with rank badge, Chinese label, and probability pill."""

    def __init__(self, rank: int, label_zh: str, score_text: str, prob: float | None, is_top: bool) -> None:
        super().__init__()
        self.setObjectName("recTop" if is_top else "recRow")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 9 if is_top else 7, 12, 9 if is_top else 7)
        layout.setSpacing(10)

        badge = QLabel(f"#{rank}")
        badge.setFixedWidth(28)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setObjectName("rankTop" if is_top else "rankNormal")
        layout.addWidget(badge)

        txt = QLabel(label_zh)
        txt.setObjectName("recLabelTop" if is_top else "recLabel")
        txt.setWordWrap(False)
        txt.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout.addWidget(txt)

        if score_text:
            sc = QLabel(score_text)
            sc.setObjectName("recScoreTop" if is_top else "recScore")
            sc.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(sc)


class CoachMainWindow(QMainWindow):
    """Minimalist native Windows control deck for AutoTavern Coach."""

    runtimeStateChanged = Signal(dict)
    modelLoadFinished = Signal()

    def __init__(self, runtime: CoachRuntime, app_icon: QIcon, demo: bool = False, loading_model: bool = False) -> None:
        super().__init__()
        self.runtime = runtime
        self.app_icon = app_icon
        self.demo = demo
        self._loading_model = loading_model
        self._quitting = False
        self._tray_notified = False
        self._state: dict[str, Any] = runtime.get_state()

        self.setWindowTitle("AutoTavern Coach")
        self.setWindowIcon(app_icon)
        self.resize(520, 680)
        self.setMinimumSize(460, 560)

        self.overlay = QtCoachOverlay(
            calibration_path=runtime.calibration_path,
            preview_on_desktop=demo,
        )
        self.overlay.visibilityChanged.connect(self._on_overlay_visibility_changed)
        self.overlay.calibrationChanged.connect(self._on_overlay_calibration_changed)

        self._build_ui()
        self._apply_styles()
        self._setup_tray()

        self.runtimeStateChanged.connect(self._apply_state)
        self.modelLoadFinished.connect(self._on_model_load_finished)
        self.runtime.subscribe(self._on_runtime_update_threadsafe)

        # Periodic light status refresh (picks up newly created Power.log even before first turn)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1200)
        self._poll_timer.timeout.connect(self._refresh_from_runtime)
        self._poll_timer.start()

        self._refresh_from_runtime()

    def _on_runtime_update_threadsafe(self, state: dict[str, Any]) -> None:
        self.runtimeStateChanged.emit(state)

    def _on_model_load_finished(self) -> None:
        self._loading_model = False
        self._refresh_from_runtime()

    def _refresh_from_runtime(self) -> None:
        state = self.runtime.get_state()
        if self.demo and not state.get("live"):
            demo_data = sample_demo_payload()
            snap = dict(demo_data["live"]["snapshot"])
            snap["hero_name_zh"] = "舞者达瑞尔"
            snap["phase_zh"] = "招募阶段"
            state["live"] = {
                "snapshot": snap,
                "analysis": demo_data["live"]["analysis"],
            }
        self._apply_state(state)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 14)
        root.setSpacing(12)

        # 1. Header + Status Pills
        header_card = QFrame()
        header_card.setObjectName("card")
        hl = QVBoxLayout(header_card)
        hl.setContentsMargins(14, 12, 14, 12)
        hl.setSpacing(10)

        title_row = QHBoxLayout()
        title_row.setSpacing(10)

        icon_lbl = QLabel()
        pix = self.app_icon.pixmap(34, 34)
        if not pix.isNull():
            icon_lbl.setPixmap(pix)
        icon_lbl.setFixedSize(36, 36)
        title_row.addWidget(icon_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        t_lbl = QLabel("AutoTavern Coach")
        t_lbl.setObjectName("appTitle")
        sub_lbl = QLabel("炉石酒馆战棋实时助手 · 只读日志穿透标注")
        sub_lbl.setObjectName("appSubtitle")
        title_col.addWidget(t_lbl)
        title_col.addWidget(sub_lbl)
        title_row.addLayout(title_col, 1)

        ver = self._state.get("engine", {}).get("server_rules_version", "37.2")
        ver_pill = QLabel(f"v{ver}")
        ver_pill.setObjectName("verPill")
        ver_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_row.addWidget(ver_pill)
        hl.addLayout(title_row)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)
        self.lbl_watch_status = QLabel("● 正在检测日志...")
        self.lbl_watch_status.setObjectName("statusPill")
        self.lbl_model_status = QLabel("模型：加载中...")
        self.lbl_model_status.setObjectName("modelPill")
        pills_row.addWidget(self.lbl_watch_status, 1)
        pills_row.addWidget(self.lbl_model_status, 1)
        hl.addLayout(pills_row)

        root.addWidget(header_card)

        # 2. Core 4 Tactile Buttons (2x2 Grid)
        btn_grid = QGridLayout()
        btn_grid.setSpacing(10)

        self.btn_watch = QPushButton("暂停监听")
        self.btn_watch.setObjectName("btnPrimary")
        self.btn_watch.setMinimumHeight(42)
        self.btn_watch.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_watch.clicked.connect(self._toggle_watch)

        self.btn_overlay = QPushButton("隐藏屏幕标注 (F8)")
        self.btn_overlay.setObjectName("btnPrimary")
        self.btn_overlay.setMinimumHeight(42)
        self.btn_overlay.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_overlay.clicked.connect(self._toggle_overlay)

        self.btn_calibrate = QPushButton("校准标注框 (F9)")
        self.btn_calibrate.setObjectName("btnSecondary")
        self.btn_calibrate.setMinimumHeight(42)
        self.btn_calibrate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_calibrate.clicked.connect(self._toggle_calibration)

        self.btn_model = QPushButton("切换模型")
        self.btn_model.setObjectName("btnSecondary")
        self.btn_model.setMinimumHeight(42)
        self.btn_model.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_model.clicked.connect(self._choose_model)

        btn_grid.addWidget(self.btn_watch, 0, 0)
        btn_grid.addWidget(self.btn_overlay, 0, 1)
        btn_grid.addWidget(self.btn_calibrate, 1, 0)
        btn_grid.addWidget(self.btn_model, 1, 1)
        root.addLayout(btn_grid)

        # 3. Live Situation Card
        self.situation_card = QFrame()
        self.situation_card.setObjectName("card")
        sl = QVBoxLayout(self.situation_card)
        sl.setContentsMargins(14, 12, 14, 12)
        sl.setSpacing(10)

        sit_hdr = QHBoxLayout()
        self.lbl_hero_turn = QLabel("等待对局开始")
        self.lbl_hero_turn.setObjectName("sectionTitle")
        self.lbl_placement = QLabel("")
        self.lbl_placement.setObjectName("placementPill")
        self.lbl_placement.setVisible(False)
        sit_hdr.addWidget(self.lbl_hero_turn, 1)
        sit_hdr.addWidget(self.lbl_placement)
        sl.addLayout(sit_hdr)

        stats_grid = QGridLayout()
        stats_grid.setSpacing(8)
        self.val_tier = self._make_stat_tile(stats_grid, 0, 0, "酒馆等级")
        self.val_gold = self._make_stat_tile(stats_grid, 0, 1, "当前金币")
        self.val_hp = self._make_stat_tile(stats_grid, 0, 2, "生命 / 护甲")
        self.val_top4 = self._make_stat_tile(stats_grid, 0, 3, "前四概率")
        sl.addLayout(stats_grid)

        odds_row = QHBoxLayout()
        self.lbl_odds_title = QLabel("下轮模拟胜率")
        self.lbl_odds_title.setObjectName("mutedLabel")
        self.lbl_odds_nums = QLabel("等待战斗信息")
        self.lbl_odds_nums.setObjectName("oddsText")
        odds_row.addWidget(self.lbl_odds_title)
        odds_row.addStretch(1)
        odds_row.addWidget(self.lbl_odds_nums)
        sl.addLayout(odds_row)

        self.odds_bar = CombatOddsBar()
        sl.addWidget(self.odds_bar)

        root.addWidget(self.situation_card)

        # 4. Top Recommendations & Positioning Card
        rec_card = QFrame()
        rec_card.setObjectName("card")
        rl = QVBoxLayout(rec_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(8)

        rec_hdr = QHBoxLayout()
        rt = QLabel("下一步推荐操作")
        rt.setObjectName("sectionTitle")
        self.lbl_rec_hint = QLabel("按置信度排序")
        self.lbl_rec_hint.setObjectName("mutedLabel")
        rec_hdr.addWidget(rt)
        rec_hdr.addStretch(1)
        rec_hdr.addWidget(self.lbl_rec_hint)
        rl.addLayout(rec_hdr)

        self.rec_container = QVBoxLayout()
        self.rec_container.setSpacing(6)
        rl.addLayout(self.rec_container)

        self.pos_frame = QFrame()
        self.pos_frame.setObjectName("posCard")
        pl = QVBoxLayout(self.pos_frame)
        pl.setContentsMargins(10, 8, 10, 8)
        pl.setSpacing(2)
        self.lbl_pos_title = QLabel("站位优化建议")
        self.lbl_pos_title.setObjectName("posTitle")
        self.lbl_pos_order = QLabel("")
        self.lbl_pos_order.setObjectName("posOrder")
        self.lbl_pos_order.setWordWrap(True)
        pl.addWidget(self.lbl_pos_title)
        pl.addWidget(self.lbl_pos_order)
        self.pos_frame.setVisible(False)
        rl.addWidget(self.pos_frame)

        rl.addStretch(1)
        root.addWidget(rec_card, 1)

        # Footer hint
        self.lbl_footer = QLabel("仅读取本地 Power.log，不注入、不控制鼠键 · 关闭窗口可最小化至托盘")
        self.lbl_footer.setObjectName("footerLabel")
        self.lbl_footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.lbl_footer)

    def _make_stat_tile(self, grid: QGridLayout, r: int, c: int, caption: str) -> QLabel:
        tile = QFrame()
        tile.setObjectName("statTile")
        tl = QVBoxLayout(tile)
        tl.setContentsMargins(8, 7, 8, 7)
        tl.setSpacing(2)
        cap = QLabel(caption)
        cap.setObjectName("statCaption")
        cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        val = QLabel("—")
        val.setObjectName("statValue")
        val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tl.addWidget(cap)
        tl.addWidget(val)
        grid.addWidget(tile, r, c)
        return val

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #0B1120;
            }
            QWidget {
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                color: #E2E8F0;
            }
            QFrame#card {
                background-color: #131C2E;
                border: 1px solid #23314D;
                border-radius: 12px;
            }
            QLabel#appTitle {
                font-size: 16px;
                font-weight: 700;
                color: #F8FAFC;
            }
            QLabel#appSubtitle {
                font-size: 11px;
                color: #94A3B8;
            }
            QLabel#verPill {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 3px 9px;
                font-size: 11px;
                font-weight: 600;
                color: #FBBF24;
            }
            QLabel#statusPill, QLabel#modelPill {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 8px;
                padding: 6px 10px;
                font-size: 11px;
                color: #CBD5E1;
            }
            QPushButton#btnPrimary {
                background-color: #14532D;
                border: 1px solid #22C55E;
                border-radius: 10px;
                font-size: 13px;
                font-weight: 700;
                color: #ECFDF5;
                padding: 6px 12px;
            }
            QPushButton#btnPrimary:hover {
                background-color: #166534;
            }
            QPushButton#btnSecondary {
                background-color: #1B2740;
                border: 1px solid #334155;
                border-radius: 10px;
                font-size: 13px;
                font-weight: 600;
                color: #E2E8F0;
                padding: 6px 12px;
            }
            QPushButton#btnSecondary:hover {
                background-color: #243454;
                border-color: #475569;
            }
            QPushButton#btnActiveWarn {
                background-color: #78350F;
                border: 1px solid #F59E0B;
                border-radius: 10px;
                font-size: 13px;
                font-weight: 700;
                color: #FEF3C7;
                padding: 6px 12px;
            }
            QLabel#sectionTitle {
                font-size: 14px;
                font-weight: 700;
                color: #F8FAFC;
            }
            QLabel#placementPill {
                background-color: #172554;
                border: 1px solid #38BDF8;
                border-radius: 8px;
                padding: 2px 9px;
                font-size: 11px;
                font-weight: 700;
                color: #7DD3FC;
            }
            QFrame#statTile {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 8px;
            }
            QLabel#statCaption {
                font-size: 10px;
                color: #64748B;
            }
            QLabel#statValue {
                font-size: 14px;
                font-weight: 700;
                color: #F8FAFC;
            }
            QLabel#mutedLabel {
                font-size: 11px;
                color: #64748B;
            }
            QLabel#oddsText {
                font-size: 12px;
                font-weight: 600;
                color: #CBD5E1;
            }
            QFrame#recTop {
                background-color: rgba(20, 83, 45, 110);
                border: 1px solid #22C55E;
                border-radius: 9px;
            }
            QFrame#recRow {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 8px;
            }
            QLabel#rankTop {
                background-color: #22C55E;
                color: #052E16;
                border-radius: 6px;
                font-size: 11px;
                font-weight: 800;
                padding: 2px 4px;
            }
            QLabel#rankNormal {
                background-color: #1E293B;
                color: #94A3B8;
                border-radius: 6px;
                font-size: 11px;
                font-weight: 700;
                padding: 2px 4px;
            }
            QLabel#recLabelTop {
                font-size: 13px;
                font-weight: 700;
                color: #ECFDF5;
            }
            QLabel#recLabel {
                font-size: 12px;
                color: #CBD5E1;
            }
            QLabel#recScoreTop {
                font-size: 13px;
                font-weight: 700;
                color: #4ADE80;
            }
            QLabel#recScore {
                font-size: 12px;
                font-weight: 600;
                color: #94A3B8;
            }
            QFrame#posCard {
                background-color: rgba(120, 53, 15, 75);
                border: 1px solid #D97706;
                border-radius: 9px;
            }
            QLabel#posTitle {
                font-size: 11px;
                font-weight: 700;
                color: #FBBF24;
            }
            QLabel#posOrder {
                font-size: 12px;
                font-weight: 600;
                color: #FEF3C7;
            }
            QLabel#emptyHint {
                font-size: 12px;
                color: #94A3B8;
                padding: 16px 8px;
            }
            QLabel#footerLabel {
                font-size: 10px;
                color: #64748B;
            }
            """
        )

    # ------------------------------------------------------------------
    # System Tray
    # ------------------------------------------------------------------

    def _setup_tray(self) -> None:
        self.tray = QSystemTrayIcon(self.app_icon, self)
        self.tray.setToolTip("AutoTavern Coach · 炉石酒馆战棋实时助手")
        menu = QMenu()
        act_show = QAction("显示主窗口", self)
        act_show.triggered.connect(self._restore_from_tray)
        act_overlay = QAction("开启 / 隐藏屏幕标注 (F8)", self)
        act_overlay.triggered.connect(self._toggle_overlay)
        act_watch = QAction("启动 / 暂停监听", self)
        act_watch.triggered.connect(self._toggle_watch)
        act_quit = QAction("退出 AutoTavern Coach", self)
        act_quit.triggered.connect(self._quit_app)

        menu.addAction(act_show)
        menu.addAction(act_overlay)
        menu.addAction(act_watch)
        menu.addSeparator()
        menu.addAction(act_quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self._restore_from_tray()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _quit_app(self) -> None:
        self._quitting = True
        self._poll_timer.stop()
        self.runtime.unsubscribe(self._on_runtime_update_threadsafe)
        self.overlay.close()
        self.runtime.shutdown()
        self.tray.hide()
        QApplication.quit()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._quitting or not QSystemTrayIcon.isSystemTrayAvailable():
            self._poll_timer.stop()
            self.runtime.unsubscribe(self._on_runtime_update_threadsafe)
            self.overlay.close()
            self.runtime.shutdown()
            event.accept()
            if not self._quitting:
                QApplication.quit()
            return
        event.ignore()
        self.hide()
        if not self._tray_notified:
            self._tray_notified = True
            self.tray.showMessage(
                "AutoTavern Coach",
                "已最小化到系统托盘，屏幕标注与日志监听继续运行。右键托盘图标可退出。",
                self.app_icon,
                2500,
            )

    # ------------------------------------------------------------------
    # Button Actions & Sync
    # ------------------------------------------------------------------

    def _toggle_watch(self) -> None:
        if self._state.get("watcher_running"):
            self.runtime.stop_watching()
        else:
            self.runtime.start_watching(log_path="auto", from_beginning=False)
        self._refresh_from_runtime()

    def _toggle_overlay(self) -> None:
        self.overlay.set_overlay_enabled(not self.overlay.overlay_enabled)

    def _toggle_calibration(self) -> None:
        self.overlay.set_calibration_mode(not self.overlay.calibration_mode)

    def _on_overlay_visibility_changed(self, enabled: bool) -> None:
        self.btn_overlay.setText("隐藏屏幕标注 (F8)" if enabled else "开启屏幕标注 (F8)")
        self.btn_overlay.setObjectName("btnPrimary" if enabled else "btnSecondary")
        self._repolish(self.btn_overlay)

    def _on_overlay_calibration_changed(self, active: bool) -> None:
        self.btn_calibrate.setText("保存校准并退出 (F9)" if active else "校准标注框 (F9)")
        self.btn_calibrate.setObjectName("btnActiveWarn" if active else "btnSecondary")
        self._repolish(self.btn_calibrate)

    def _choose_model(self) -> None:
        runs_dirs = resolve_runs_dirs()
        start_dir = str(runs_dirs[0]) if runs_dirs else str(Path.cwd())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 ONNX 推理模型",
            start_dir,
            "ONNX 模型 (*.onnx)",
        )
        if not file_path:
            return
        if Path(file_path).suffix.lower() != ".onnx":
            QMessageBox.warning(self, "不支持的模型格式", "独立桌面版仅支持 CPU ONNX 模型（.onnx）。")
            return
        try:
            meta = self.runtime.load_model(file_path, strict_contract=True)
            self._refresh_from_runtime()
            QMessageBox.information(
                self,
                "模型切换成功",
                f"已加载 ONNX 模型：{meta.get('name', Path(file_path).name)}\n"
                f"迭代轮次：{meta.get('iteration', 0)} · 推理后端：CPU ONNX",
            )
        except Exception as e:
            QMessageBox.warning(self, "模型加载失败", f"无法加载所选模型：\n{e}")

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    # ------------------------------------------------------------------
    # State Rendering
    # ------------------------------------------------------------------

    def _apply_state(self, state: dict[str, Any]) -> None:
        self._state = state
        self.overlay.set_payload(state)

        running = bool(state.get("watcher_running"))
        connected = bool(state.get("log_connected"))
        watch_path = state.get("watcher_path")

        if running and connected:
            self.lbl_watch_status.setText(f"● 监听中 · {_short_log_label(watch_path)}")
            self.lbl_watch_status.setStyleSheet("color: #4ADE80; background-color: #0F172A; border: 1px solid #14532D; border-radius: 8px; padding: 6px 10px; font-size: 11px;")
            self.lbl_watch_status.setToolTip(str(watch_path))
        elif running:
            self.lbl_watch_status.setText("● 监听中 · 等待炉石启动")
            self.lbl_watch_status.setStyleSheet("color: #FBBF24; background-color: #0F172A; border: 1px solid #78350F; border-radius: 8px; padding: 6px 10px; font-size: 11px;")
            dirs = state.get("default_log_dirs") or []
            self.lbl_watch_status.setToolTip("\n".join(dirs) if dirs else "自动探测炉石日志目录中")
        else:
            self.lbl_watch_status.setText("● 已暂停监听")
            self.lbl_watch_status.setStyleSheet("color: #94A3B8; background-color: #0F172A; border: 1px solid #1E293B; border-radius: 8px; padding: 6px 10px; font-size: 11px;")
            self.lbl_watch_status.setToolTip("点击「启动监听」自动连接 Power.log")

        self.btn_watch.setText("暂停监听" if running else "启动监听")
        self.btn_watch.setObjectName("btnPrimary" if running else "btnSecondary")
        self._repolish(self.btn_watch)

        model = state.get("advisor_model")
        if isinstance(model, dict) and model.get("path"):
            self._loading_model = False
            mname = model.get("name") or Path(model["path"]).name
            it = model.get("iteration", 0)
            self.lbl_model_status.setText(f"模型：ONNX · {mname}")
            self.lbl_model_status.setStyleSheet("color: #7DD3FC; background-color: #0F172A; border: 1px solid #1E3A5F; border-radius: 8px; padding: 6px 10px; font-size: 11px;")
            self.lbl_model_status.setToolTip(f"{model['path']}\n迭代：{it} · 引擎：CPU ONNX")
        elif self._loading_model:
            self.lbl_model_status.setText("模型：正在加载 ONNX...")
            self.lbl_model_status.setStyleSheet("color: #93C5FD; background-color: #0F172A; border: 1px solid #1E3A5F; border-radius: 8px; padding: 6px 10px; font-size: 11px;")
            self.lbl_model_status.setToolTip("正在后台加载默认 ONNX 模型...")
        else:
            self.lbl_model_status.setText("模型：内置引擎模拟")
            self.lbl_model_status.setStyleSheet("color: #FBBF24; background-color: #0F172A; border: 1px solid #78350F; border-radius: 8px; padding: 6px 10px; font-size: 11px;")
            self.lbl_model_status.setToolTip("未找到匹配契约的 ONNX 模型，可点击「切换模型」手动选择")

        storage_warn = state.get("storage_warning")
        if storage_warn:
            self.lbl_footer.setText("当前数据目录只读，历史记录以内存模式运行 · 关闭窗口可最小化至托盘")
            self.lbl_footer.setToolTip(str(storage_warn))
        else:
            self.lbl_footer.setText("仅读取本地 Power.log，不注入、不控制鼠键 · 关闭窗口可最小化至托盘")
            self.lbl_footer.setToolTip("")

        live = state.get("live")
        self._render_live_brief(live, state)

    def _clear_recs(self) -> None:
        while self.rec_container.count():
            item = self.rec_container.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _render_live_brief(self, live: dict[str, Any] | None, state: dict[str, Any]) -> None:
        self._clear_recs()
        if not live:
            self.lbl_hero_turn.setText("等待《炉石传说》酒馆战棋对局")
            self.lbl_placement.setVisible(False)
            self.val_tier.setText("—")
            self.val_gold.setText("—")
            self.val_hp.setText("—")
            self.val_top4.setText("—")
            self.lbl_odds_nums.setText("进入对局后自动模拟")
            self.odds_bar.set_odds(0.0, 0.0, 0.0)
            self.pos_frame.setVisible(False)

            dirs = state.get("default_log_dirs") or []
            detected_hint = f"已自动探测日志目录：\n{dirs[0]}" if dirs else "尚未检测到炉石日志目录，启动炉石后会自动连接。"
            empty = QLabel(
                f"直接打开《炉石传说》进入酒馆战棋即可自动开始分析（若对局已在进行中，将于下一局开局起自动同步）。\n\n{detected_hint}"
            )
            empty.setObjectName("emptyHint")
            empty.setWordWrap(True)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.rec_container.addWidget(empty)
            return

        snap = live.get("snapshot") or {}
        analysis = live.get("analysis") or {}
        advice = analysis.get("advice") or {}
        recs = advice.get("recommendations") or []
        pos = analysis.get("positioning") or {}
        odds = advice.get("combat_odds") or {}

        hero = snap.get("hero_name_zh") or "酒馆战棋"
        turn = snap.get("turn", "-")
        phase_zh = snap.get("phase_zh") or phase_name_zh(snap.get("phase"))
        self.lbl_hero_turn.setText(f"{hero}  ·  第 {turn} 回合 ({phase_zh})")

        exp_pl = advice.get("expected_placement")
        if exp_pl is not None:
            self.lbl_placement.setText(f"预计第 {exp_pl:.2f} 名")
            self.lbl_placement.setVisible(True)
        else:
            self.lbl_placement.setVisible(False)

        self.val_tier.setText(f"{snap.get('tier', '-')} 本")
        self.val_gold.setText(f"{snap.get('gold', '-')}")
        armor = int(snap.get("armor", 0) or 0)
        hp = snap.get("health", "-")
        self.val_hp.setText(f"{hp}+{armor}" if armor > 0 else f"{hp}")
        top4 = advice.get("top4_prob")
        self.val_top4.setText(f"{top4*100:.0f}%" if top4 is not None else "—")

        observed_turn = odds.get("opponent_observed_turn")
        self.lbl_odds_title.setText(
            f"对手第 {observed_turn} 回合阵容推演" if observed_turn is not None else "下轮模拟胜率"
        )
        if odds:
            w = float(odds.get("win", 0.0))
            t = float(odds.get("tie", 0.0))
            l = float(odds.get("loss", 0.0))
            self.lbl_odds_nums.setText(f"胜 {w*100:.1f}%   平 {t*100:.1f}%   负 {l*100:.1f}%")
            self.odds_bar.set_odds(w, t, l)
        else:
            self.lbl_odds_nums.setText("暂无战斗数据")
            self.odds_bar.set_odds(0.0, 0.0, 0.0)

        if not recs:
            msg = advice.get("suppressed_reason_zh") or "当前阶段暂无可推荐操作"
            notice = QLabel(str(msg))
            notice.setObjectName("emptyHint")
            notice.setWordWrap(True)
            notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.rec_container.addWidget(notice)
        else:
            for idx, r in enumerate(recs[:5], start=1):
                prob = r.get("prob")
                if prob is not None:
                    score_txt = f"{prob*100:.1f}%"
                elif r.get("delta_win") is not None:
                    dw = float(r["delta_win"]) * 100.0
                    score_txt = f"{dw:+.1f}% 胜率"
                else:
                    score_txt = ""
                row = RecommendationItem(
                    rank=idx,
                    label_zh=str(r.get("label_zh") or "推荐操作"),
                    score_text=score_txt,
                    prob=prob,
                    is_top=(idx == 1),
                )
                self.rec_container.addWidget(row)

        if pos.get("improved") and pos.get("best_order"):
            delta = float(pos.get("delta_win", 0.0)) * 100.0
            names = "  →  ".join(str(m.get("name_zh") or "随从") for m in pos["best_order"])
            observed = pos.get("opponent_observed_turn")
            context = f"对手第 {observed} 回合阵容的站位推演" if observed is not None else "站位推演"
            damage_before = (pos.get("current_odds") or {}).get("avg_dmg_taken", 0.0)
            damage_after = (pos.get("best_odds") or {}).get("avg_dmg_taken", 0.0)
            reduction = damage_before - damage_after
            outcome = f"平均承伤减少 {reduction:.2f}" if abs(delta) < 0.05 and reduction > 0.005 else f"模拟胜率 {delta:+.1f} 个百分点"
            self.lbl_pos_title.setText(f"{context} · {outcome}")
            self.lbl_pos_order.setText(names)
            self.pos_frame.setVisible(True)
        else:
            self.pos_frame.setVisible(False)


def load_app_icon() -> QIcon:
    ico_path = resolve_asset_path("coach.ico")
    png_path = resolve_asset_path("coach.png")
    icon = QIcon()
    if ico_path.is_file():
        icon = QIcon(str(ico_path))
    if icon.isNull() and png_path.is_file():
        icon = QIcon(QPixmap(str(png_path)))
    return icon


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AutoTavern Coach Windows Desktop Application")
    parser.add_argument("--demo", action="store_true", help="Preview sample Battlegrounds recommendation state")
    args, qt_args = parser.parse_known_args(argv)

    _set_windows_app_id()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("AutoTavern Coach")
    app.setOrganizationName("AutoTavern")
    app.setQuitOnLastWindowClosed(False)

    icon = load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    try:
        runtime = CoachRuntime(auto_load_model=False, auto_watch=True, from_beginning=False)
    except Exception as e:
        QMessageBox.critical(None, "AutoTavern Coach 启动失败", f"初始化运行环境失败：\n{e}")
        return 1
    win = CoachMainWindow(runtime=runtime, app_icon=icon, demo=args.demo, loading_model=True)
    win.show()

    def _bg_load_model() -> None:
        try:
            runtime.auto_load_default_model()
        finally:
            win.modelLoadFinished.emit()

    threading.Thread(target=_bg_load_model, daemon=True, name="onnx-autoload").start()

    try:
        return app.exec()
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
