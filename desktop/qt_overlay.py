"""PySide6 click-through transparent screen overlay for AutoTavern Coach.

Read-only HUD & highlight arrows rendered over the Hearthstone client window using
Qt translucent painting + Win32 WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST.
Never injects into Hearthstone or sends any mouse/keyboard input.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QWidget

from training.coach.advisor import phase_name_zh
from training.coach.overlay import (
    BUTTON_LABELS_ZH,
    GWL_EXSTYLE,
    ROW_LABELS_ZH,
    VK_F8,
    VK_F9,
    WS_EX_LAYERED,
    WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST,
    WS_EX_TRANSPARENT,
    WindowRect,
    _playfield_rect,
    compute_button_box,
    compute_target_boxes,
    find_hearthstone_window,
    load_calibration,
    save_calibration,
)


def _apply_win32_overlay_style(hwnd: int, click_through: bool) -> None:
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        base = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        if click_through:
            new_style = style | base | WS_EX_TRANSPARENT
        else:
            new_style = (style | base) & ~WS_EX_TRANSPARENT
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
    except Exception:
        pass


@dataclass(frozen=True)
class MonitorGeometry:
    """Pairs Win32 physical monitor bounds with Qt logical origin and DPR."""

    phys_left: int
    phys_top: int
    phys_right: int
    phys_bottom: int
    log_left: int
    log_top: int
    dpr: float


def _win32_physical_monitor_rects() -> dict[str, tuple[int, int, int, int]]:
    """Return {device_name: (left, top, right, bottom)} in physical pixels on Windows."""
    if sys.platform != "win32":
        return {}
    result: dict[str, tuple[int, int, int, int]] = {}
    try:
        user32 = ctypes.windll.user32

        class MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32),
            ]

        MONITORENUMPROC = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )

        def _cb(hmon, _hdc, _lprc, _lparam):
            info = MONITORINFOEXW()
            info.cbSize = ctypes.sizeof(MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
                r = info.rcMonitor
                result[str(info.szDevice)] = (int(r.left), int(r.top), int(r.right), int(r.bottom))
            return True

        user32.EnumDisplayMonitors(0, 0, MONITORENUMPROC(_cb), 0)
    except Exception:
        pass
    return result


def map_physical_rect_to_logical(
    win: WindowRect,
    monitors: list[MonitorGeometry],
) -> tuple[QRect, float]:
    """Map a physical screen rect to Qt logical geometry accurately under mixed-DPI multi-monitor setups."""
    if not monitors:
        return QRect(win.left, win.top, max(1, win.width), max(1, win.height)), 1.0

    cx = win.left + win.width * 0.5
    cy = win.top + win.height * 0.5
    chosen: MonitorGeometry | None = None
    for m in monitors:
        if m.phys_left <= cx < m.phys_right and m.phys_top <= cy < m.phys_bottom:
            chosen = m
            break
    if chosen is None:
        # Fallback to monitor whose physical center is closest to window center
        chosen = min(
            monitors,
            key=lambda m: abs(cx - (m.phys_left + m.phys_right) * 0.5)
            + abs(cy - (m.phys_top + m.phys_bottom) * 0.5),
        )

    dpr = max(0.5, float(chosen.dpr or 1.0))
    lx = int(round(chosen.log_left + (win.left - chosen.phys_left) / dpr))
    ly = int(round(chosen.log_top + (win.top - chosen.phys_top) / dpr))
    lw = max(1, int(round(win.width / dpr)))
    lh = max(1, int(round(win.height / dpr)))
    return QRect(lx, ly, lw, lh), dpr


def _collect_qt_monitors() -> list[MonitorGeometry]:
    app = QApplication.instance()
    if app is None:
        return []
    win32_rects = _win32_physical_monitor_rects()
    monitors: list[MonitorGeometry] = []
    for scr in app.screens():
        dpr = max(0.5, float(scr.devicePixelRatio() or 1.0))
        g = scr.geometry()
        phys = win32_rects.get(scr.name())
        if phys is not None:
            pl, pt, pr, pb = phys
        else:
            # Qt screen logical origin already matches physical origin on Windows virtual desktop
            pl = int(g.left())
            pt = int(g.top())
            pr = pl + int(round(g.width() * dpr))
            pb = pt + int(round(g.height() * dpr))
        monitors.append(
            MonitorGeometry(
                phys_left=pl,
                phys_top=pt,
                phys_right=pr,
                phys_bottom=pb,
                log_left=int(g.left()),
                log_top=int(g.top()),
                dpr=dpr,
            )
        )
    return monitors


def _physical_to_logical_rect(win: WindowRect) -> tuple[QRect, float]:
    """Convert Win32 physical screen pixels to Qt logical geometry using per-monitor origin & DPR."""
    return map_physical_rect_to_logical(win, _collect_qt_monitors())


class QtCoachOverlay(QWidget):
    """Anti-aliased, click-through transparent overlay synced with CoachMainWindow."""

    visibilityChanged = Signal(bool)
    calibrationChanged = Signal(bool)

    def __init__(
        self,
        calibration_path: Path,
        preview_on_desktop: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.calibration_path = calibration_path
        self.calibration = load_calibration(calibration_path)
        self.preview_on_desktop = preview_on_desktop

        self._overlay_enabled = True
        self._calibration_mode = False
        self._payload: dict[str, Any] | None = None
        self._current_win: WindowRect | None = None
        self._current_dpr: float = 1.0
        self._drag_kind: str | None = None
        self._f8_prev = False
        self._f9_prev = False
        if sys.platform == "win32":
            try:
                user32 = ctypes.windll.user32
                self._f8_prev = bool(user32.GetAsyncKeyState(VK_F8) & 0x8000)
                self._f9_prev = bool(user32.GetAsyncKeyState(VK_F9) & 0x8000)
            except Exception:
                pass

        self.setWindowTitle("AutoTavern Coach 屏幕标注")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._configure_window_flags(click_through=True)

        self._hotkey_timer = QTimer(self)
        self._hotkey_timer.setInterval(80)
        self._hotkey_timer.timeout.connect(self._poll_hotkeys)
        self._hotkey_timer.start()

        self._sync_timer = QTimer(self)
        self._sync_timer.setInterval(200)
        self._sync_timer.timeout.connect(self._sync_window)
        self._sync_timer.start()

    def _configure_window_flags(self, click_through: bool) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if click_through:
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, click_through)
        if self.winId():
            _apply_win32_overlay_style(int(self.winId()), click_through)

    @property
    def overlay_enabled(self) -> bool:
        return self._overlay_enabled

    @property
    def calibration_mode(self) -> bool:
        return self._calibration_mode

    def set_payload(self, state: dict[str, Any] | None) -> None:
        self._payload = state
        if self.isVisible():
            self.update()

    def set_overlay_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._overlay_enabled == enabled:
            return
        self._overlay_enabled = enabled
        if not enabled and self._calibration_mode:
            self.set_calibration_mode(False)
        self.visibilityChanged.emit(self._overlay_enabled)
        self._sync_window()

    def set_calibration_mode(self, active: bool) -> None:
        active = bool(active)
        if self._calibration_mode == active:
            return
        self._calibration_mode = active
        if active and not self._overlay_enabled:
            self._overlay_enabled = True
            self.visibilityChanged.emit(True)
        if not active:
            self._drag_kind = None
            save_calibration(self.calibration, self.calibration_path)
        was_visible = self.isVisible()
        self._configure_window_flags(click_through=not active)
        if was_visible or active:
            self._sync_window()
            if self.isVisible():
                _apply_win32_overlay_style(int(self.winId()), click_through=not active)
                self.update()
        self.calibrationChanged.emit(self._calibration_mode)

    def _poll_hotkeys(self) -> None:
        if sys.platform != "win32":
            return
        try:
            user32 = ctypes.windll.user32
            s8 = user32.GetAsyncKeyState(VK_F8)
            s9 = user32.GetAsyncKeyState(VK_F9)
            f8 = bool(s8 & 0x8000)
            f9 = bool(s9 & 0x8000)
            if (f8 and not self._f8_prev) or (not f8 and (s8 & 0x0001)):
                self.set_overlay_enabled(not self._overlay_enabled)
            if (f9 and not self._f9_prev) or (not f9 and (s9 & 0x0001)):
                self.set_calibration_mode(not self._calibration_mode)
            self._f8_prev = f8
            self._f9_prev = f9
        except Exception:
            pass

    def _target_window(self) -> WindowRect | None:
        win = find_hearthstone_window()
        if win is not None:
            return win
        if self.preview_on_desktop or self._calibration_mode:
            app = QApplication.instance()
            scr = app.primaryScreen() if app else None
            if scr is not None:
                dpr = float(scr.devicePixelRatio() or 1.0)
                g = scr.geometry()
                return WindowRect(
                    left=int(round(g.left() * dpr)),
                    top=int(round(g.top() * dpr)),
                    width=int(round(g.width() * dpr)),
                    height=int(round(g.height() * dpr)),
                    is_foreground=True,
                )
        return None

    def _sync_window(self) -> None:
        win = self._target_window()
        should_hide = (
            win is None
            or not self._overlay_enabled
            or (not win.is_foreground and not self.preview_on_desktop and not self._calibration_mode)
        )
        if should_hide:
            if self.isVisible():
                self.hide()
            return

        self._current_win = win
        logical_rect, dpr = _physical_to_logical_rect(win)
        self._current_dpr = dpr
        if self.geometry() != logical_rect:
            self.setGeometry(logical_rect)
        if not self.isVisible():
            self.show()
            _apply_win32_overlay_style(int(self.winId()), click_through=not self._calibration_mode)
        self.update()

    # ------------------------------------------------------------------
    # Calibration Drag Handlers (only active when F9 calibration is ON)
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if not self._calibration_mode or self._current_win is None:
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        win = self._current_win
        dpr = self._current_dpr
        fx, fy, pw, ph = _playfield_rect(win)
        px = win.left + event.position().x() * dpr
        py = win.top + event.position().y() * dpr
        nx = (px - fx) / max(1.0, pw)
        ny = (py - fy) / max(1.0, ph)

        best_kind, best_dist = None, 0.09
        for k, xy in self.calibration["buttons"].items():
            d = abs(nx - xy[0]) + abs(ny - xy[1])
            if d < best_dist:
                best_dist = d
                best_kind = f"btn:{k}"
        if 0.20 <= nx <= 0.80:
            for row_key in ("shop_y", "board_y", "hand_y"):
                d = abs(ny - self.calibration[row_key])
                if d < best_dist:
                    best_dist = d
                    best_kind = f"row:{row_key}"
        self._drag_kind = best_kind

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if not self._calibration_mode or not self._drag_kind or self._current_win is None:
            return
        win = self._current_win
        dpr = self._current_dpr
        fx, fy, pw, ph = _playfield_rect(win)
        px = win.left + event.position().x() * dpr
        py = win.top + event.position().y() * dpr
        nx = max(0.02, min(0.98, (px - fx) / max(1.0, pw)))
        ny = max(0.02, min(0.98, (py - fy) / max(1.0, ph)))
        if self._drag_kind.startswith("btn:"):
            k = self._drag_kind[4:]
            self.calibration["buttons"][k] = [round(nx, 4), round(ny, 4)]
        elif self._drag_kind.startswith("row:"):
            k = self._drag_kind[4:]
            self.calibration[k] = round(ny, 4)
        self.update()

    def mouseReleaseEvent(self, _event) -> None:  # type: ignore[override]
        self._drag_kind = None

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _to_logical_rectf(self, box: tuple[int, int, int, int]) -> QRectF:
        dpr = max(0.5, self._current_dpr)
        x0, y0, x1, y1 = box
        return QRectF(x0 / dpr, y0 / dpr, max(4.0, (x1 - x0) / dpr), max(4.0, (y1 - y0) / dpr))

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        win = self._current_win
        if win is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if self._calibration_mode:
            self._paint_calibration_guides(painter, win)

        self._paint_hud_card(painter)
        self._paint_primary_target(painter, win)
        painter.end()

    def _paint_calibration_guides(self, painter: QPainter, win: WindowRect) -> None:
        dpr = max(0.5, self._current_dpr)
        painter.fillRect(self.rect(), QColor(10, 15, 28, 72))

        # Top-center banner
        banner_w, banner_h = 520, 38
        bx = (self.width() - banner_w) * 0.5
        banner_rect = QRectF(bx, 18, banner_w, banner_h)
        painter.setBrush(QColor(15, 23, 42, 235))
        painter.setPen(QPen(QColor("#F59E0B"), 1.6))
        painter.drawRoundedRect(banner_rect, 10, 10)
        painter.setPen(QColor("#FDE68A"))
        painter.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold))
        painter.drawText(
            banner_rect,
            Qt.AlignmentFlag.AlignCenter,
            "校准模式：拖动按钮与卡牌行对齐炉石画面，按 F9 保存退出",
        )

        # Row guide strips
        fx, fy, pw, ph = _playfield_rect(win)
        for row_key, rlabel in ROW_LABELS_ZH.items():
            ry = (fy + ph * self.calibration[row_key] - win.top) / dpr
            rx0 = (fx + pw * 0.24 - win.left) / dpr
            rx1 = (fx + pw * 0.76 - win.left) / dpr
            strip = QRectF(rx0, ry - 14, rx1 - rx0, 28)
            painter.setBrush(QColor(15, 23, 42, 215))
            painter.setPen(QPen(QColor("#38BDF8"), 1.5))
            painter.drawRoundedRect(strip, 8, 8)
            painter.setPen(QColor("#7DD3FC"))
            painter.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
            painter.drawText(strip, Qt.AlignmentFlag.AlignCenter, rlabel)

        # Button drag handles
        for k, xy in self.calibration["buttons"].items():
            b = compute_button_box(win, xy)
            lb = (b[0] - win.left, b[1] - win.top, b[2] - win.left, b[3] - win.top)
            r = self._to_logical_rectf(lb)
            painter.setBrush(QColor(30, 41, 59, 230))
            painter.setPen(QPen(QColor("#F59E0B"), 2.0))
            painter.drawRoundedRect(r, 8, 8)
            painter.setPen(QColor("#FEF3C7"))
            painter.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, f"拖 · {BUTTON_LABELS_ZH.get(k, '按钮')}")

    def _paint_hud_card(self, painter: QPainter) -> None:
        live = (self._payload or {}).get("live")
        snap = (live or {}).get("snapshot") or {}
        analysis = (live or {}).get("analysis") or {}
        advice = analysis.get("advice") or {}
        recs = advice.get("recommendations") or []
        pos = analysis.get("positioning") or {}
        odds = advice.get("combat_odds") or {}

        hud_w = 348
        x0 = max(14, self.width() - hud_w - 18)
        y0 = 18
        rec_rows = max(1, min(3, len(recs)))
        has_pos = bool(pos.get("improved") and pos.get("best_order"))
        hud_h = 114 + rec_rows * 26 + (28 if has_pos else 0) + (22 if odds else 0)

        card_rect = QRectF(x0, y0, hud_w, hud_h)
        painter.setBrush(QColor(13, 20, 35, 224))
        painter.setPen(QPen(QColor(71, 85, 105, 200), 1.4))
        painter.drawRoundedRect(card_rect, 12, 12)

        # Subtle gold top accent line
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#F59E0B"))
        painter.drawRoundedRect(QRectF(x0 + 14, y0, 72, 3), 1.5, 1.5)

        # Header
        painter.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold))
        painter.setPen(QColor("#F8FAFC"))
        if live:
            phase_txt = snap.get("phase_zh") or phase_name_zh(snap.get("phase"))
            hero_txt = snap.get("hero_name_zh") or ""
            hdr = f"AutoTavern 教练 · 第{snap.get('turn', '-')}回合 · {phase_txt}"
            if hero_txt:
                hdr = f"{hero_txt} · 第{snap.get('turn', '-')}回合 · {phase_txt}"
        else:
            hdr = "AutoTavern 教练 · 等待炉石对局..."
        painter.drawText(QRectF(x0 + 14, y0 + 10, hud_w - 28, 22), Qt.AlignmentFlag.AlignVCenter, hdr)

        # Sub stats line
        painter.setFont(QFont("Microsoft YaHei UI", 9))
        painter.setPen(QColor("#94A3B8"))
        if live:
            sub = f"金币 {snap.get('gold', '-')}  ·  {snap.get('tier', '-')}本  ·  生命 {snap.get('health', '-')}+{snap.get('armor', 0)}"
            if advice.get("expected_placement") is not None:
                sub += f"  |  预计 #{advice['expected_placement']} (前四 {advice['top4_prob']*100:.0f}%)"
        else:
            model = (self._payload or {}).get("advisor_model")
            mname = model.get("name") if isinstance(model, dict) else "引擎模拟"
            sub = f"只读监听中 · 模型: {mname}"
        painter.drawText(QRectF(x0 + 14, y0 + 34, hud_w - 28, 20), Qt.AlignmentFlag.AlignVCenter, sub)

        cursor_y = y0 + 60
        if odds:
            win_p = float(odds.get("win", 0.0))
            tie_p = float(odds.get("tie", 0.0))
            loss_p = float(odds.get("loss", 0.0))
            odds_txt = f"下轮模拟：胜 {win_p*100:.1f}%  ·  平 {tie_p*100:.1f}%  ·  负 {loss_p*100:.1f}%"
            painter.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#34D399"))
            painter.drawText(QRectF(x0 + 14, cursor_y, hud_w - 28, 18), Qt.AlignmentFlag.AlignVCenter, odds_txt)
            cursor_y += 22

        # Recommendations
        if recs:
            for idx, r in enumerate(recs[:3]):
                prob = r.get("prob")
                score_txt = f"{prob*100:.1f}%" if prob is not None else ""
                row_rect = QRectF(x0 + 10, cursor_y, hud_w - 20, 23)
                if idx == 0:
                    painter.setBrush(QColor(16, 185, 129, 42))
                    painter.setPen(QPen(QColor(52, 211, 153, 150), 1.0))
                    painter.drawRoundedRect(row_rect, 6, 6)
                painter.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold if idx == 0 else QFont.Weight.Normal))
                painter.setPen(QColor("#4ADE80") if idx == 0 else QColor("#E2E8F0"))
                label = f"#{idx + 1}  {r.get('label_zh', '')}"
                painter.drawText(
                    QRectF(x0 + 16, cursor_y, hud_w - 78, 23),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    label,
                )
                if score_txt:
                    painter.setPen(QColor("#A7F3D0") if idx == 0 else QColor("#94A3B8"))
                    painter.drawText(
                        QRectF(x0 + hud_w - 66, cursor_y, 50, 23),
                        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                        score_txt,
                    )
                cursor_y += 26
        else:
            painter.setFont(QFont("Microsoft YaHei UI", 9))
            painter.setPen(QColor("#94A3B8"))
            empty_msg = advice.get("suppressed_reason_zh") or "进入酒馆战棋招募阶段后自动显示操作建议"
            painter.drawText(
                QRectF(x0 + 14, cursor_y, hud_w - 28, 22),
                Qt.AlignmentFlag.AlignVCenter,
                empty_msg,
            )
            cursor_y += 26

        if has_pos:
            order_names = " → ".join(m.get("name_zh", "") for m in pos["best_order"][:5])
            painter.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#FBBF24"))
            painter.drawText(
                QRectF(x0 + 14, cursor_y + 2, hud_w - 28, 22),
                Qt.AlignmentFlag.AlignVCenter,
                f"站位建议：{order_names}",
            )

        # Footer hotkey bar
        painter.setFont(QFont("Microsoft YaHei UI", 8))
        painter.setPen(QColor("#64748B"))
        footer = f"[F8] 显隐   [F9] {'保存校准' if self._calibration_mode else '校准框'}   (只读穿透)"
        painter.drawText(QRectF(x0 + 14, y0 + hud_h - 22, hud_w - 28, 18), Qt.AlignmentFlag.AlignVCenter, footer)

    def _paint_primary_target(self, painter: QPainter, win: WindowRect) -> None:
        live = (self._payload or {}).get("live")
        recs = (((live or {}).get("analysis") or {}).get("advice") or {}).get("recommendations") or []
        if not recs:
            return
        target = recs[0].get("target") or {}
        b1, b2, badge = compute_target_boxes(win, self.calibration, target)
        if b1 is None:
            return

        r1 = self._to_logical_rectf(b1)
        # Soft outer glow + sharp emerald frame
        painter.setBrush(QColor(34, 197, 94, 24))
        painter.setPen(QPen(QColor(34, 197, 94, 90), 6.0))
        painter.drawRoundedRect(r1.adjusted(-2, -2, 2, 2), 12, 12)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#22C55E"), 2.8))
        painter.drawRoundedRect(r1, 10, 10)

        if badge:
            font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold)
            painter.setFont(font)
            fm = QFontMetrics(font)
            tw = max(78, fm.horizontalAdvance(badge) + 22)
            th = 24
            cx = r1.center().x()
            ty = max(14.0, r1.top() - th - 6)
            pill = QRectF(cx - tw * 0.5, ty, tw, th)
            painter.setBrush(QColor(6, 78, 59, 238))
            painter.setPen(QPen(QColor("#34D399"), 1.4))
            painter.drawRoundedRect(pill, 8, 8)
            painter.setPen(QColor("#ECFDF5"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, badge)

        if b2 is not None:
            r2 = self._to_logical_rectf(b2)
            dash_pen = QPen(QColor("#38BDF8"), 2.8, Qt.PenStyle.DashLine)
            painter.setBrush(QColor(56, 189, 248, 22))
            painter.setPen(dash_pen)
            painter.drawRoundedRect(r2, 10, 10)

            self._draw_arrow(painter, r1.center(), r2.center())

    @staticmethod
    def _draw_arrow(painter: QPainter, start: QPointF, end: QPointF) -> None:
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        dist = math.hypot(dx, dy)
        if dist < 12:
            return
        ux, uy = dx / dist, dy / dist
        # Shorten ends slightly so arrow sits cleanly between centers
        p1 = QPointF(start.x() + ux * 16, start.y() + uy * 16)
        p2 = QPointF(end.x() - ux * 18, end.y() - uy * 18)

        painter.setPen(QPen(QColor(56, 189, 248, 235), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(p1, p2)

        # Arrowhead
        head_len = 16.0
        head_w = 8.5
        base = QPointF(p2.x() - ux * head_len, p2.y() - uy * head_len)
        px, py = -uy * head_w, ux * head_w
        tri = QPolygonF([p2, QPointF(base.x() + px, base.y() + py), QPointF(base.x() - px, base.y() - py)])
        path = QPainterPath()
        path.addPolygon(tri)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#38BDF8")))
        painter.drawPath(path)
