"""Read-only click-through Windows desktop Overlay for AutoTavern Coach.

Displays live recommendations, official Chinese card names, and visual slot
arrows directly over the Hearthstone client window using Tkinter + Win32
WS_EX_TRANSPARENT / WS_EX_LAYERED flags. Never injects into Hearthstone or
sends simulated mouse/keyboard inputs.
"""

from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tkinter as tk
except ImportError:  # Allows Qt desktop build to import geometry helpers without bundling Tcl/Tk
    tk = None  # type: ignore[assignment]

TRANSPARENT_KEY = "#010101"
DEFAULT_CALIBRATION_PATH = Path("data/overlay_calibration.json")

BUTTON_LABELS_ZH: dict[str, str] = {
    "upgrade": "升本",
    "refresh": "刷新",
    "freeze": "冻结",
    "hero_power": "技能",
    "end_turn": "结束回合",
}

ROW_LABELS_ZH: dict[str, str] = {
    "shop_y": "商店行（拖拽对齐）",
    "board_y": "场面行（拖拽对齐）",
    "hand_y": "手牌行（拖拽对齐）",
}

_PHASE_ZH: dict[str, str] = {
    "recruit": "招募阶段",
    "combat": "战斗阶段",
    "hero_select": "选择英雄",
    "gameover": "对局结束",
    "game_over": "对局结束",
}

# Win32 constants for topmost, click-through transparent overlay
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
VK_F8 = 0x77
VK_F9 = 0x78


@dataclass
class WindowRect:
    left: int
    top: int
    width: int
    height: int
    is_foreground: bool = True


def _default_calibration() -> dict[str, Any]:
    """16:9 Hearthstone Battlegrounds defaults (aligned for 2560x1440 & 1920x1080)."""
    return {
        "shop_y": 0.355,
        "board_y": 0.545,
        "hand_y": 0.915,
        "slot_dx": 0.086,
        "hand_dx": 0.056,
        "buttons": {
            "upgrade": [0.352, 0.255],
            "refresh": [0.618, 0.255],
            "freeze": [0.676, 0.255],
            "hero_power": [0.585, 0.775],
            "end_turn": [0.868, 0.485],
        },
    }


def load_calibration(path: Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    cal = _default_calibration()
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            for k in ("shop_y", "board_y", "hand_y", "slot_dx", "hand_dx"):
                if k in saved:
                    cal[k] = float(saved[k])
            if isinstance(saved.get("buttons"), dict):
                cal["buttons"].update(saved["buttons"])
        except Exception:
            pass
    return cal


def save_calibration(cal: dict[str, Any], path: Path = DEFAULT_CALIBRATION_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")


def _playfield_rect(win: WindowRect) -> tuple[float, float, float, float]:
    """Return centered 16:9 playfield (x0, y0, pw, ph) inside window client rect."""
    aspect = 16.0 / 9.0
    if win.width / max(1, win.height) >= aspect:
        ph = float(win.height)
        pw = ph * aspect
    else:
        pw = float(win.width)
        ph = pw / aspect
    fx = win.left + (win.width - pw) * 0.5
    fy = win.top + (win.height - ph) * 0.5
    return fx, fy, pw, ph


def compute_slot_box(
    win: WindowRect,
    norm_y: float,
    idx: int,
    total: int,
    dx: float,
    box_w: float = 0.076,
    box_h: float = 0.14,
) -> tuple[int, int, int, int]:
    fx, fy, pw, ph = _playfield_rect(win)
    n = max(1, total)
    cx = fx + pw * (0.5 + (idx - (n - 1) * 0.5) * dx)
    cy = fy + ph * norm_y
    hw = pw * box_w * 0.5
    hh = ph * box_h * 0.5
    return int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh)


def compute_button_box(
    win: WindowRect,
    norm_xy: list[float] | tuple[float, float],
    box_w: float = 0.068,
    box_h: float = 0.08,
) -> tuple[int, int, int, int]:
    fx, fy, pw, ph = _playfield_rect(win)
    cx = fx + pw * float(norm_xy[0])
    cy = fy + ph * float(norm_xy[1])
    hw = pw * box_w * 0.5
    hh = ph * box_h * 0.5
    return int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh)


def compute_target_boxes(
    win: WindowRect,
    cal: dict[str, Any],
    target: dict[str, Any],
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, str]:
    """Return (primary_box, dest_box, badge_text) in window-local coordinates."""
    kind = target.get("kind", "")
    name = target.get("name_zh") or ""
    to_local = lambda b: (b[0] - win.left, b[1] - win.top, b[2] - win.left, b[3] - win.top)

    if kind == "buy":
        b = compute_slot_box(win, cal["shop_y"], int(target.get("slot", 0)), int(target.get("total", 5)), cal["slot_dx"])
        return to_local(b), None, f"买 {name}".strip()
    if kind == "sell":
        b = compute_slot_box(win, cal["board_y"], int(target.get("slot", 0)), int(target.get("total", 5)), cal["slot_dx"])
        return to_local(b), None, f"卖 {name}".strip()
    if kind == "activate":
        b = compute_slot_box(win, cal["board_y"], int(target.get("slot", 0)), int(target.get("total", 5)), cal["slot_dx"])
        return to_local(b), None, f"激活 {name}".strip()
    if kind == "play":
        hb = compute_slot_box(
            win, cal["hand_y"], int(target.get("hand_idx", 0)), int(target.get("hand_total", 3)), cal["hand_dx"], box_w=0.052, box_h=0.095
        )
        bb = compute_slot_box(
            win, cal["board_y"], int(target.get("board_pos", 0)), max(1, int(target.get("board_total", 4)) + 1), cal["slot_dx"]
        )
        return to_local(hb), to_local(bb), f"打出 {name}".strip()
    if kind == "magnetize":
        hb = compute_slot_box(
            win, cal["hand_y"], int(target.get("hand_idx", 0)), int(target.get("hand_total", 3)), cal["hand_dx"], box_w=0.052, box_h=0.095
        )
        bb = compute_slot_box(
            win, cal["board_y"], int(target.get("board_idx", 0)), max(1, int(target.get("board_total", 4))), cal["slot_dx"]
        )
        return to_local(hb), to_local(bb), f"磁力 {name}".strip()
    if kind == "move":
        n_b = max(2, int(target.get("board_total", 4)))
        sb = compute_slot_box(win, cal["board_y"], int(target.get("src", 0)), n_b, cal["slot_dx"])
        db = compute_slot_box(win, cal["board_y"], int(target.get("dst", 0)), n_b, cal["slot_dx"])
        return to_local(sb), to_local(db), f"移位 {name}".strip()
    if kind == "choose":
        b = compute_slot_box(win, 0.49, int(target.get("slot", 0)), int(target.get("total", 3)), 0.19, box_w=0.14, box_h=0.25)
        return to_local(b), None, f"选 {name}".strip()
    if kind in cal["buttons"]:
        b = compute_button_box(win, cal["buttons"][kind])
        return to_local(b), None, BUTTON_LABELS_ZH.get(kind, "推荐操作")
    return None, None, ""


def find_hearthstone_window() -> WindowRect | None:
    """Locate visible Hearthstone client window geometry via read-only Win32 API."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    hwnd = 0
    for title in ("炉石传说", "Hearthstone"):
        hwnd = user32.FindWindowW(None, title)
        if hwnd:
            break
    if not hwnd or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None

    rc = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
        return None
    pt = POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    w = int(rc.right - rc.left)
    h = int(rc.bottom - rc.top)
    if w < 320 or h < 240:
        return None
    fg = user32.GetForegroundWindow()
    return WindowRect(left=int(pt.x), top=int(pt.y), width=w, height=h, is_foreground=(fg == hwnd))


def _set_click_through(tk_root: tk.Tk, click_through: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(tk_root.winfo_id()) or tk_root.winfo_id()
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        base_flags = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        if click_through:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | base_flags | WS_EX_TRANSPARENT)
        else:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, (style | base_flags) & ~WS_EX_TRANSPARENT)
    except Exception:
        pass


def fetch_live_latest(api_base: str) -> dict[str, Any] | None:
    url = f"{api_base.rstrip('/')}/api/live/latest"
    try:
        with urllib.request.urlopen(url, timeout=1.2) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def sample_demo_payload() -> dict[str, Any]:
    return {
        "watcher_running": True,
        "watcher_path": "DEMO_PREVIEW",
        "live": {
            "snapshot": {
                "turn": 7,
                "phase": "recruit",
                "phase_zh": "招募阶段",
                "hero_name_zh": "舞者达瑞尔",
                "gold": 9,
                "tier": 4,
                "health": 28,
                "armor": 5,
            },
            "analysis": {
                "advice": {
                    "expected_placement": 2.15,
                    "first_prob": 0.312,
                    "top4_prob": 0.884,
                    "combat_odds": {"win": 0.642, "tie": 0.115, "loss": 0.243},
                    "recommendations": [
                        {
                            "action": 10,
                            "label_zh": "购买酒馆 [3] 爆裂飓风",
                            "prob": 0.614,
                            "target": {"kind": "buy", "slot": 2, "total": 5, "name_zh": "爆裂飓风"},
                        },
                        {
                            "action": 50,
                            "label_zh": "打出手牌 [1] 布莱恩·铜须 到位置 4",
                            "prob": 0.245,
                            "target": {
                                "kind": "play",
                                "hand_idx": 0,
                                "hand_total": 3,
                                "board_pos": 3,
                                "board_total": 5,
                                "name_zh": "布莱恩·铜须",
                            },
                        },
                        {"action": 1, "label_zh": "刷新酒馆", "prob": 0.082, "target": {"kind": "refresh"}},
                    ],
                },
                "positioning": {
                    "improved": True,
                    "delta_win": 0.084,
                    "best_order": [
                        {"name_zh": "死神4000型"},
                        {"name_zh": "青铜龙执事"},
                        {"name_zh": "布莱恩·铜须"},
                    ],
                },
            },
        },
    }


class CoachOverlayApp:
    """Topmost click-through overlay synced to Hearthstone window and Coach backend."""

    def __init__(
        self,
        api_base: str = "http://127.0.0.1:8765",
        calibration_path: Path = DEFAULT_CALIBRATION_PATH,
        demo: bool = False,
        preview_on_desktop: bool = False,
    ):
        self.api_base = api_base
        self.calibration_path = calibration_path
        self.calibration = load_calibration(calibration_path)
        self.demo = demo
        self.preview_on_desktop = preview_on_desktop

        self.visible = True
        self.calibration_mode = False
        self._stop = False
        self._latest: dict[str, Any] | None = sample_demo_payload() if demo else None
        self._lock = threading.Lock()
        self._f8_prev = False
        self._f9_prev = False
        self._drag_kind: str | None = None
        self._drag_last_win: WindowRect | None = None

        if sys.platform == "win32":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass

        self.root = tk.Tk()
        self.root.title("AutoTavern Coach Overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.config(bg=TRANSPARENT_KEY)
        if sys.platform == "win32":
            self.root.attributes("-transparentcolor", TRANSPARENT_KEY)

        self.canvas = tk.Canvas(self.root, bg=TRANSPARENT_KEY, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.root.geometry("800x600+0+0")
        self.root.update_idletasks()
        _set_click_through(self.root, True)

        self._poll_thread = threading.Thread(target=self._poll_backend, daemon=True, name="overlay-poll")
        self._poll_thread.start()

    def _on_mouse_down(self, event: tk.Event) -> None:
        if not self.calibration_mode:
            return
        win = self._target_window()
        if win is None:
            return
        self._drag_last_win = win
        fx, fy, pw, ph = _playfield_rect(win)
        nx = (win.left + event.x - fx) / max(1.0, pw)
        ny = (win.top + event.y - fy) / max(1.0, ph)
        best_kind, best_dist = None, 0.10
        for k, xy in self.calibration["buttons"].items():
            d = abs(nx - xy[0]) + abs(ny - xy[1])
            if d < best_dist:
                best_dist = d
                best_kind = f"btn:{k}"
        if 0.22 <= nx <= 0.78:
            for row_key in ("shop_y", "board_y", "hand_y"):
                d = abs(ny - self.calibration[row_key])
                if d < best_dist:
                    best_dist = d
                    best_kind = f"row:{row_key}"
        self._drag_kind = best_kind

    def _on_mouse_drag(self, event: tk.Event) -> None:
        if not self.calibration_mode or not self._drag_kind or self._drag_last_win is None:
            return
        win = self._drag_last_win
        fx, fy, pw, ph = _playfield_rect(win)
        nx = max(0.02, min(0.98, (win.left + event.x - fx) / max(1.0, pw)))
        ny = max(0.02, min(0.98, (win.top + event.y - fy) / max(1.0, ph)))
        if self._drag_kind.startswith("btn:"):
            k = self._drag_kind[4:]
            self.calibration["buttons"][k] = [round(nx, 4), round(ny, 4)]
        elif self._drag_kind.startswith("row:"):
            k = self._drag_kind[4:]
            self.calibration[k] = round(ny, 4)

    def _on_mouse_up(self, _event: tk.Event) -> None:
        self._drag_kind = None

    def _poll_backend(self) -> None:
        while not self._stop:
            if not self.demo:
                data = fetch_live_latest(self.api_base)
                if data is not None:
                    with self._lock:
                        self._latest = data
            time.sleep(0.5)

    def _poll_hotkeys(self) -> None:
        if sys.platform != "win32":
            return
        user32 = ctypes.windll.user32
        s8 = user32.GetAsyncKeyState(VK_F8)
        s9 = user32.GetAsyncKeyState(VK_F9)
        f8 = bool(s8 & 0x8000)
        f9 = bool(s9 & 0x8000)
        if (f8 and not self._f8_prev) or (not f8 and (s8 & 0x0001)):
            self.visible = not self.visible
        if (f9 and not self._f9_prev) or (not f9 and (s9 & 0x0001)):
            self.calibration_mode = not self.calibration_mode
            _set_click_through(self.root, not self.calibration_mode)
            try:
                self.root.attributes("-alpha", 0.85 if self.calibration_mode else 1.0)
            except Exception:
                pass
            if not self.calibration_mode:
                save_calibration(self.calibration, self.calibration_path)
        self._f8_prev = f8
        self._f9_prev = f9

    def _hotkey_loop(self) -> None:
        self._poll_hotkeys()
        if not self._stop:
            self.root.after(80, self._hotkey_loop)

    def _target_window(self) -> WindowRect | None:
        win = find_hearthstone_window()
        if win is not None:
            return win
        if self.demo or self.preview_on_desktop:
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            return WindowRect(left=0, top=0, width=sw, height=sh, is_foreground=True)
        return None

    def _box_for_target(self, win: WindowRect, target: dict[str, Any]) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, str]:
        return compute_target_boxes(win, self.calibration, target)

    def _redraw(self) -> None:
        win = self._target_window()
        should_hide = (
            win is None
            or not self.visible
            or (not win.is_foreground and not self.demo and not self.preview_on_desktop and not self.calibration_mode)
        )
        if should_hide:
            self.root.withdraw()
            self.root.after(250, self._redraw)
            return

        self.root.deiconify()
        self.root.geometry(f"{win.width}x{win.height}{win.left:+d}{win.top:+d}")
        self.canvas.delete("all")

        with self._lock:
            payload = self._latest

        live = (payload or {}).get("live")
        if self.calibration_mode:
            # Draw non-colorkey drag handles so LWA_COLORKEY does not pass clicks through
            for k, xy in self.calibration["buttons"].items():
                b = compute_button_box(win, xy)
                lb = (b[0] - win.left, b[1] - win.top, b[2] - win.left, b[3] - win.top)
                self.canvas.create_rectangle(*lb, fill="#1F2937", outline="#F59E0B", width=2)
                blabel = BUTTON_LABELS_ZH.get(k, "按钮")
                self.canvas.create_text((lb[0] + lb[2]) // 2, (lb[1] + lb[3]) // 2, text=f"拖:{blabel}", fill="#FDE68A", font=("Microsoft YaHei UI", 8, "bold"))
            fx, fy, pw, ph = _playfield_rect(win)
            for row_key, rlabel in ROW_LABELS_ZH.items():
                ry = int(fy + ph * self.calibration[row_key] - win.top)
                rx0, rx1 = int(fx + pw * 0.25 - win.left), int(fx + pw * 0.75 - win.left)
                self.canvas.create_rectangle(rx0, ry - 12, rx1, ry + 12, fill="#0F172A", outline="#38BDF8", width=1)
                self.canvas.create_text((rx0 + rx1) // 2, ry, text=rlabel, fill="#7DD3FC", font=("Microsoft YaHei UI", 8, "bold"))

        # Top-right HUD card
        hud_w, hud_x0, hud_y0 = 340, max(12, win.width - 360), 16
        snap = (live or {}).get("snapshot") or {}
        analysis = (live or {}).get("analysis") or {}
        advice = analysis.get("advice") or {}
        recs = advice.get("recommendations") or []
        pos = analysis.get("positioning") or {}
        odds = advice.get("combat_odds") or {}

        hud_h = 118 + max(1, min(3, len(recs))) * 24 + (26 if pos.get("improved") else 0)
        self.canvas.create_rectangle(hud_x0, hud_y0, hud_x0 + hud_w, hud_y0 + hud_h, fill="#111827", outline="#374151", width=2)
        phase_txt = snap.get("phase_zh") or _PHASE_ZH.get(str(snap.get("phase") or "").lower(), "等待对局")
        hdr = f"AutoTavern 教练 · 第{snap.get('turn', '-')}回合 ({phase_txt})"
        if not live:
            hdr = "AutoTavern 教练 · 等待对局日志..."
        self.canvas.create_text(hud_x0 + 12, hud_y0 + 14, anchor="w", text=hdr, fill="#F9FAFB", font=("Microsoft YaHei UI", 10, "bold"))

        sub = f"金币 {snap.get('gold', '-')} · {snap.get('tier', '-')}本 · 血 {snap.get('health', '-')}+{snap.get('armor', 0)}"
        if advice.get("expected_placement") is not None:
            sub += f" | 预计 #{advice['expected_placement']} (前4 {advice['top4_prob']*100:.0f}%)"
        self.canvas.create_text(hud_x0 + 12, hud_y0 + 36, anchor="w", text=sub, fill="#9CA3AF", font=("Microsoft YaHei UI", 9))

        if odds:
            odds_txt = f"下轮模拟: 胜 {odds.get('win', 0)*100:.1f}% · 平 {odds.get('tie', 0)*100:.1f}% · 负 {odds.get('loss', 0)*100:.1f}%"
            self.canvas.create_text(hud_x0 + 12, hud_y0 + 56, anchor="w", text=odds_txt, fill="#34D399", font=("Microsoft YaHei UI", 9, "bold"))

        y_cursor = hud_y0 + 80
        for idx, r in enumerate(recs[:3]):
            prob = r.get("prob")
            score_txt = f"{prob*100:.1f}%" if prob is not None else ""
            color = "#22C55E" if idx == 0 else "#E5E7EB"
            self.canvas.create_text(
                hud_x0 + 12,
                y_cursor,
                anchor="w",
                text=f"#{idx + 1} {r.get('label_zh', '')} {score_txt}",
                fill=color,
                font=("Microsoft YaHei UI", 9, "bold" if idx == 0 else "normal"),
            )
            y_cursor += 22

        if pos.get("improved") and pos.get("best_order"):
            order_names = " → ".join(m.get("name_zh", "") for m in pos["best_order"][:5])
            self.canvas.create_text(
                hud_x0 + 12,
                y_cursor + 2,
                anchor="w",
                text=f"站位建议: {order_names}",
                fill="#FBBF24",
                font=("Microsoft YaHei UI", 8),
            )

        self.canvas.create_text(
            hud_x0 + 12,
            hud_y0 + hud_h - 12,
            anchor="w",
            text=f"[F8] 显隐  [F9] {'退出并保存校准' if self.calibration_mode else '校准框'}  (只读无注入)",
            fill="#6B7280",
            font=("Microsoft YaHei UI", 8),
        )

        # Primary visual indicator over hearthstone playfield
        if recs:
            target = recs[0].get("target") or {}
            b1, b2, badge = self._box_for_target(win, target)
            if b1 is not None:
                self.canvas.create_rectangle(*b1, outline="#22C55E", width=3)
                if badge:
                    tx, ty = (b1[0] + b1[2]) // 2, max(14, b1[1] - 12)
                    self.canvas.create_rectangle(tx - 65, ty - 11, tx + 65, ty + 11, fill="#065F46", outline="#34D399")
                    self.canvas.create_text(tx, ty, text=badge, fill="#ECFDF5", font=("Microsoft YaHei UI", 9, "bold"))
            if b1 is not None and b2 is not None:
                self.canvas.create_rectangle(*b2, outline="#38BDF8", width=3, dash=(6, 3))
                x1, y1 = (b1[0] + b1[2]) // 2, (b1[1] + b1[3]) // 2
                x2, y2 = (b2[0] + b2[2]) // 2, (b2[1] + b2[3]) // 2
                self.canvas.create_line(x1, y1, x2, y2, fill="#38BDF8", width=4, arrow=tk.LAST, arrowshape=(14, 18, 6))

        self.root.after(250, self._redraw)

    def run(self) -> None:
        try:
            self.root.after(50, self._redraw)
            self.root.after(80, self._hotkey_loop)
            self.root.mainloop()
        finally:
            self._stop = True
