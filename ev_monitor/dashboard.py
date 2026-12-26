"""Giao diện Dashboard giám sát an toàn tủ sạc xe điện (AIoT).

Bố cục bám sát AIoT_1050.png (header tối, 3 thẻ trái, 3 dạng sóng phải, footer gọn),
tối ưu High-DPI cho Windows 11, dùng bộ icon duotone/flat vẽ bằng Pillow supersampling,
đường ngưỡng, đuôi dự báo LSTM 6 bước (+12 s), Live MAE và ghi log CSV UTF-8.

Đây là hệ thống mô phỏng học tập AIoT; không thay thế thiết bị cảnh báo an toàn thật.
"""

from __future__ import annotations

import ctypes
import math
import queue
import sys
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Affine2D
from PIL import Image, ImageDraw, ImageOps, ImageTk

# Đảm bảo chữ và đường cong sắc nét tối đa trên mọi mức DPI
matplotlib.rcParams["text.antialiased"] = True
matplotlib.rcParams["path.simplify"] = False

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ev_monitor.monitor_engine import (  # noqa: E402
    PACKAGE_DIR,
    REPO_ROOT,
    HORIZON,
    PERIOD_MS,
    POINTS,
    SENSORS,
    STEP_SECONDS,
    WINDOW,
    AppConfig,
    GasLSTMForecaster,
    LiveMaeTracker,
    SensorStatus,
    SessionCsvLogger,
    classify_gas_status,
    classify_scalar_status,
    fetch_sensor_data,
    load_config,
    overall_status_level,
)


def enable_windows_dpi_awareness() -> None:
    """Bật Per-Monitor DPI Awareness trên Windows trước khi khởi tạo tk.Tk()."""
    if sys.platform != "win32":
        return
    try:
        shcore = ctypes.windll.shcore
        try:
            shcore.SetProcessDpiAwareness(2)
        except Exception:
            shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _resolve_font_family() -> str:
    if sys.platform == "win32":
        try:
            from matplotlib import font_manager

            if any(f.name == "Segoe UI" for f in font_manager.fontManager.ttflist):
                return "Segoe UI"
        except Exception:
            pass
    return "DejaVu Sans"


FONT_FAMILY = _resolve_font_family()

# Bảng màu đồng bộ baseline AIoT_1050.png
BG = "#EFF4F9"
WHITE = "#FFFFFF"
NAVY = "#102C46"
INK = "#142D46"
MUTED = "#526981"
BORDER = "#DBE4ED"
GREEN, GREEN_BG = "#087A56", "#E6F7F0"
AMBER, AMBER_BG = "#B45309", "#FEF3C7"
RED, RED_BG = "#C43445", "#FDE9ED"
ORANGE, BLUE, TEAL, PURPLE = "#EB6B27", "#2479DE", "#009381", "#7852CA"

_ICON_CACHE: dict[tuple[int, str], Image.Image] = {}
_LOGO_CACHE: dict[str, Image.Image] = {}
_SUPERSAMPLE = 256
_FINAL_ICON_PX = 128


@dataclass(frozen=True)
class RenderSnapshot:
    rows: tuple[tuple[float, float, float, float], ...]
    forecast: tuple[float, ...] | None
    forecast_mae: float
    statuses: tuple[SensorStatus, SensorStatus, SensorStatus]
    ml_state: str
    live_mae: float | None
    csv_name: str
    error: bool
    connected: bool
    source_label: str
    student_label: str


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    h = value.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _bezier_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 36,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _stroke_smooth_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    fill: tuple[int, int, int, int],
    width: int,
) -> None:
    draw.line(pts, fill=fill, width=width, joint="curve")
    r = width / 2.0
    for px, py in (pts[0], pts[-1]):
        draw.ellipse((px - r, py - r, px + r, py + r), fill=fill)


def build_logo(logo_path: Path | None = None) -> Image.Image:
    """Ưu tiên nạp logo.png cắt tròn; không có thì vẽ logo sạc EV gradient supersampling."""
    target = logo_path or (PACKAGE_DIR / "logo.png" if (PACKAGE_DIR / "logo.png").exists() else REPO_ROOT / "assets" / "logo.png")
    cache_key = str(target)
    if cache_key in _LOGO_CACHE:
        return _LOGO_CACHE[cache_key]

    if target.exists():
        try:
            with Image.open(target) as img:
                im = ImageOps.fit(img.convert("RGBA"), (_SUPERSAMPLE, _SUPERSAMPLE), method=Image.Resampling.LANCZOS)
            mask = Image.new("L", (_SUPERSAMPLE, _SUPERSAMPLE), 0)
            ImageDraw.Draw(mask).ellipse((4, 4, _SUPERSAMPLE - 4, _SUPERSAMPLE - 4), fill=255)
            out = Image.composite(im, Image.new("RGBA", im.size, (0, 0, 0, 0)), mask)
            out = out.resize((_FINAL_ICON_PX, _FINAL_ICON_PX), Image.Resampling.LANCZOS)
            _LOGO_CACHE[cache_key] = out
            return out
        except (OSError, ValueError):
            pass

    s = _SUPERSAMPLE
    yy, xx = np.mgrid[0:s, 0:s]
    t = np.clip((xx + yy) / (2.0 * (s - 1)), 0.0, 1.0)
    c1 = np.array([14, 165, 164], dtype=np.float32)   # #0EA5A4 xanh ngọc
    c2 = np.array([29, 78, 216], dtype=np.float32)    # #1D4ED8 xanh dương
    rgb = (c1 * (1.0 - t[..., None]) + c2 * t[..., None]).astype(np.uint8)
    alpha = np.full((s, s, 1), 255, dtype=np.uint8)
    grad = Image.fromarray(np.concatenate([rgb, alpha], axis=-1), mode="RGBA")

    canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    # Viền sáng mảnh ngoài cùng
    outer_ring = ImageDraw.Draw(canvas)
    outer_ring.ellipse((4, 4, s - 4, s - 4), fill=(94, 234, 212, 120))

    # Vòng tròn gradient chính
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).ellipse((14, 14, s - 14, s - 14), fill=255)
    canvas = Image.composite(grad, canvas, mask)

    draw = ImageDraw.Draw(canvas)
    # Viền trắng mờ tinh tế bên trong
    draw.ellipse((24, 24, s - 24, s - 24), outline=(255, 255, 255, 125), width=5)

    # Tia sét sạc xe điện cân tâm, có bóng đổ nhẹ
    bolt = [(142, 48), (78, 138), (124, 138), (108, 208), (178, 114), (132, 114)]
    shadow = [(x + 2, y + 6) for x, y in bolt]
    draw.polygon(shadow, fill=(15, 23, 42, 70))
    draw.polygon(bolt, fill=(255, 255, 255, 255))

    out = canvas.resize((_FINAL_ICON_PX, _FINAL_ICON_PX), Image.Resampling.LANCZOS)
    _LOGO_CACHE[cache_key] = out
    return out


def _draw_pastel_base(bg_hex: str, ring_hex: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    s = _SUPERSAMPLE
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg_rgb = _hex_to_rgb(bg_hex)
    ring_rgb = _hex_to_rgb(ring_hex)
    draw.ellipse((8, 8, s - 8, s - 8), fill=(*bg_rgb, 255), outline=(*ring_rgb, 255), width=6)
    return img, draw


def _render_thermometer(tone: str) -> Image.Image:
    if tone == "warning":
        img, draw = _draw_pastel_base("#FEE2E2", "#FECACA")
        accent = (*_hex_to_rgb("#DC2626"), 255)
        mercury_top = 84
    else:
        img, draw = _draw_pastel_base("#FFF1E6", "#FDE0C8")
        accent = (*_hex_to_rgb("#EA580C"), 255)
        mercury_top = 104

    white = (255, 255, 255, 255)
    # Viền ngoài thân và bầu nhiệt kế (vẽ trước để tạo hình liền mạch)
    draw.rounded_rectangle((100, 48, 140, 168), radius=20, fill=white, outline=accent, width=10)
    draw.ellipse((84, 134, 156, 206), fill=white, outline=accent, width=10)
    # Che đường nối giữa thân và bầu
    draw.rectangle((110, 132, 130, 168), fill=white)

    # Cột và bầu thủy ngân bên trong
    draw.rounded_rectangle((113, mercury_top, 127, 174), radius=7, fill=accent)
    draw.ellipse((98, 148, 142, 192), fill=accent)
    # Chấm bóng sáng trên bầu thủy ngân
    draw.ellipse((106, 156, 118, 168), fill=(255, 255, 255, 165))

    # 3 vạch chia mảnh gọn bên phải
    for y_tick, length in ((72, 22), (96, 15), (120, 22)):
        _stroke_smooth_polyline(draw, [(154, y_tick), (154 + length, y_tick)], accent, 9)

    return img.resize((_FINAL_ICON_PX, _FINAL_ICON_PX), Image.Resampling.LANCZOS)


def _render_droplet(tone: str) -> Image.Image:
    if tone == "warning":
        img, draw = _draw_pastel_base("#FEE2E2", "#FECACA")
        main = (*_hex_to_rgb("#DC2626"), 255)
        dark = (*_hex_to_rgb("#B91C1C"), 255)
    else:
        img, draw = _draw_pastel_base("#E8F2FF", "#CFE4FE")
        main = (*_hex_to_rgb("#2563EB"), 255)
        dark = (*_hex_to_rgb("#1D4ED8"), 255)

    # Đường Bezier đối xứng chuẩn giọt nước (vẽ ở 256×256 để mượt tối đa)
    top = (128.0, 48.0)
    right = (182.0, 148.0)
    bottom = (128.0, 206.0)
    left = (74.0, 148.0)
    drop_pts = (
        _bezier_points(top, (144.0, 74.0), (182.0, 114.0), right, 32)
        + _bezier_points(right, (182.0, 182.0), (159.0, 206.0), bottom, 28)
        + _bezier_points(bottom, (97.0, 206.0), (74.0, 182.0), left, 28)
        + _bezier_points(left, (74.0, 114.0), (112.0, 74.0), top, 32)
    )
    draw.polygon(drop_pts, fill=main)

    # Mảng đổ bóng duotone nhẹ ở góc dưới phải
    shade = Image.new("RGBA", (_SUPERSAMPLE, _SUPERSAMPLE), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    sd.ellipse((116, 112, 224, 224), fill=(*dark[:3], 85))
    mask = Image.new("L", (_SUPERSAMPLE, _SUPERSAMPLE), 0)
    ImageDraw.Draw(mask).polygon(drop_pts, fill=255)
    img = Image.composite(Image.alpha_composite(img, shade), img, mask)

    # Vệt phản quang trắng mờ tinh tế bên trái
    draw = ImageDraw.Draw(img)
    sheen = _bezier_points((96.0, 140.0), (95.0, 158.0), (103.0, 174.0), (118.0, 181.0), 24)
    _stroke_smooth_polyline(draw, sheen, (255, 255, 255, 195), 10)
    draw.ellipse((100, 116, 112, 128), fill=(255, 255, 255, 185))

    return img.resize((_FINAL_ICON_PX, _FINAL_ICON_PX), Image.Resampling.LANCZOS)


def _render_gas(tone: str) -> Image.Image:
    if tone == "warning":
        img, draw = _draw_pastel_base("#FEE2E2", "#FECACA")
        accent = (*_hex_to_rgb("#DC2626"), 255)
        soft = (*_hex_to_rgb("#EF4444"), 150)
    elif tone == "early":
        img, draw = _draw_pastel_base("#FEF3C7", "#FDE68A")
        accent = (*_hex_to_rgb("#D97706"), 255)
        soft = (*_hex_to_rgb("#F59E0B"), 160)
    else:
        img, draw = _draw_pastel_base("#E0F7F4", "#B9ECE5")
        accent = (*_hex_to_rgb("#0D9488"), 255)
        soft = (*_hex_to_rgb("#14B8A6"), 150)

    # Ba dải luồng khí / khói uốn mềm cân tâm
    top_wave = (
        _bezier_points((62, 98), (94, 98), (118, 98), (140, 98), 16)
        + _bezier_points((140, 98), (168, 98), (170, 62), (142, 62), 28)
        + _bezier_points((142, 62), (128, 62), (124, 72), (124, 76), 14)
    )
    mid_wave = (
        _bezier_points((54, 132), (104, 132), (146, 132), (176, 132), 18)
        + _bezier_points((176, 132), (206, 132), (206, 98), (182, 98), 26)
        + _bezier_points((182, 98), (172, 98), (168, 105), (168, 110), 12)
    )
    bot_wave = (
        _bezier_points((70, 166), (102, 166), (132, 166), (154, 166), 16)
        + _bezier_points((154, 166), (182, 166), (180, 198), (154, 198), 28)
        + _bezier_points((154, 198), (142, 198), (138, 190), (138, 185), 12)
    )

    _stroke_smooth_polyline(draw, top_wave, accent, 14)
    _stroke_smooth_polyline(draw, mid_wave, accent, 14)
    _stroke_smooth_polyline(draw, bot_wave, soft, 13)

    # Hai hạt khói nhỏ cân đối tạo nét hiện đại
    draw.ellipse((68, 68, 86, 86), fill=soft)
    draw.ellipse((190, 158, 204, 172), fill=soft)

    return img.resize((_FINAL_ICON_PX, _FINAL_ICON_PX), Image.Resampling.LANCZOS)


def get_sensor_icon(idx: int, level: str) -> Image.Image:
    """Trả về icon Pillow supersampled đã cache theo loại cảm biến và mức cảnh báo."""
    if level in ("warning", "error"):
        tone = "warning"
    elif level == "early_warning":
        tone = "early"
    else:
        tone = "normal"
    key = (idx, tone)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]
    if idx == 0:
        icon = _render_thermometer(tone)
    elif idx == 1:
        icon = _render_droplet(tone)
    else:
        icon = _render_gas(tone)
    _ICON_CACHE[key] = icon
    return icon


def format_clock(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


class MonitorView:
    """Một Figure Matplotlib duy nhất đồng bộ pixel 1:1 theo DPI thực của màn hình."""

    def __init__(self, config: AppConfig, dpi: float = 96.0) -> None:
        clamped_dpi = max(96.0, min(240.0, float(dpi)))
        self.fig = Figure(figsize=(1050.0 / 96.0, 680.0 / 96.0), dpi=clamped_dpi, facecolor=BG)
        self.mark = build_logo()
        self.snapshot = RenderSnapshot(
            rows=(),
            forecast=None,
            forecast_mae=0.0,
            statuses=(
                SensorStatus("waiting", "Đang chờ"),
                SensorStatus("waiting", "Đang chờ"),
                SensorStatus("waiting", "Đang chờ"),
            ),
            ml_state="LSTM · Đang chờ",
            live_mae=None,
            csv_name="—",
            error=False,
            connected=False,
            source_label=config.source_label,
            student_label=config.student_label,
        )
        self.layout_scale = 1.0
        self.scale = clamped_dpi / 96.0
        self.w = 1050.0
        self.h = 680.0
        self.transform = Affine2D()

    def set_dpi(self, dpi: float) -> None:
        clamped = max(96.0, min(240.0, float(dpi)))
        self.fig.set_dpi(clamped)

    def resize_pixels(self, width_px: float, height_px: float) -> None:
        dpi = float(self.fig.dpi)
        if width_px > 1 and height_px > 1 and dpi > 0:
            self.fig.set_size_inches(width_px / dpi, height_px / dpi, forward=False)

    def _pt(self, size_design_px: float) -> float:
        """Quy đổi kích thước thiết kế (theo chuẩn 96 DPI) sang point sắc nét."""
        return size_design_px * self.layout_scale * 0.75

    def _text(
        self,
        x: float,
        y: float,
        value: str,
        size: float,
        color: str = INK,
        bold: bool = False,
        align: str = "left",
    ) -> None:
        self.fig.text(
            x / self.w,
            1.0 - y / self.h,
            value,
            color=color,
            ha=align,
            va="center",
            family=FONT_FAMILY,
            weight="bold" if bold else "normal",
            fontsize=self._pt(size),
        )

    def _box(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        radius: float,
        color: str,
        border: str = "none",
        lw: float = 0.75,
    ) -> None:
        rect = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=color,
            edgecolor=border,
            linewidth=lw * self.layout_scale,
            transform=self.transform,
            zorder=-3,
        )
        self.fig.add_artist(rect)

    def _dot(self, x: float, y: float, r: float, color: str) -> None:
        self.fig.add_artist(Circle((x, y), r, transform=self.transform, ec="none", fc=color, zorder=3))

    def _status_colors(self, level: str) -> tuple[str, str]:
        if level in ("warning", "error"):
            return RED, RED_BG
        if level == "early_warning":
            return AMBER, AMBER_BG
        if level == "normal":
            return GREEN, GREEN_BG
        return MUTED, "#EDF3F9"

    def _draw_header(self, snap: RenderSnapshot) -> None:
        self._box(0, 0, self.w, 86, 0, NAVY)
        logo_ax = self.fig.add_axes([20 / self.w, 1.0 - 74 / self.h, 62 / self.w, 62 / self.h])
        logo_ax.imshow(self.mark, interpolation="lanczos")
        logo_ax.set_axis_off()
        self._text(96, 31, "HỆ THỐNG GIÁM SÁT AN TOÀN TỦ SẠC XE ĐIỆN (AIoT)", 19.5, WHITE, True)
        self._dot(101, 60, 3.8, "#FB7979" if snap.error else "#39DFC0")
        self._text(
            113,
            60,
            f"{snap.source_label}   •   Chu kỳ {STEP_SECONDS:g} giây   •   Mô phỏng học tập",
            12.2,
            "#C2DFEF",
        )
        stamp = format_clock(snap.rows[-1][0]) if snap.rows else "—"
        self._text(self.w - 26, 31, stamp, 21, WHITE, True, "right")
        self._text(self.w - 26, 59, "Cập nhật gần nhất", 11.8, "#BCD4E4", align="right")

    def _draw_card(self, idx: int, y: float, row_h: float, left_w: float, snap: RenderSnapshot) -> None:
        _, label, unit, limit = SENSORS[idx]
        st = snap.statuses[idx]
        self._box(20, y + 2, left_w, row_h, 14, "#E2EAF2")
        self._box(20, y, left_w, row_h, 14, WHITE, "#DFE8F0")

        val: float | None = None
        if snap.rows and not snap.error:
            raw_v = snap.rows[-1][idx + 1]
            if math.isfinite(raw_v):
                val = raw_v

        mid = y + row_h * 0.37
        icon_d = 60.0
        icon_cx = 68.0
        icon_ax = self.fig.add_axes(
            [
                (icon_cx - icon_d / 2.0) / self.w,
                1.0 - (mid + icon_d / 2.0) / self.h,
                icon_d / self.w,
                icon_d / self.h,
            ],
            facecolor="none",
        )
        icon_ax.imshow(get_sensor_icon(idx, st.level), interpolation="lanczos")
        icon_ax.set_axis_off()

        self._text(112, mid - 20, label, 13.6, MUTED, True)
        number = "—" if val is None else (f"{val:.0f}" if idx == 2 else f"{val:.1f}")
        num_size = min(33.0, 290.0 / max(4, len(number) + len(unit) + 1))
        val_color = RED if st.level in ("warning", "error") else (AMBER if st.level == "early_warning" else INK)
        self._text(112, mid + 14, f"{number} {unit}", num_size, val_color, True)

        tone, pill_bg = self._status_colors(st.level)
        ty = y + row_h * 0.785
        pill_w = 132 if st.level == "early_warning" else 116
        self._box(36, ty - 13, pill_w, 26, 13, pill_bg)
        self._dot(49, ty, 3.3, tone)
        self._text(60, ty, st.label, 11.2, tone, True)
        self._text(left_w + 4, ty, f"Ngưỡng {limit:g} {unit}", 11.2, MUTED, align="right")
        if st.detail:
            self._text(38, y + row_h * 0.915, st.detail, 10.2, AMBER, True)

    def _draw_plot(self, idx: int, x: float, y: float, width: float, height: float, snap: RenderSnapshot) -> None:
        _, label, unit, limit = SENSORS[idx]
        color = (ORANGE, BLUE, TEAL)[idx]
        self._box(x, y + 2, width, height, 14, "#E2EAF2")
        self._box(x, y, width, height, 14, WHITE, "#DFE8F0")
        self._text(x + 18, y + 20, f"{label} ({unit})", 13.2, bold=True)

        if idx == 2:
            legend_items = [
                (x + width - 252, "Số đo API", color, "-"),
                (x + width - 136, f"LSTM (+{int(HORIZON * STEP_SECONDS)} s)", PURPLE, "--"),
            ]
            for pos, name, col, style in legend_items:
                self.fig.add_artist(
                    Line2D(
                        [pos, pos + 20],
                        [y + 20, y + 20],
                        transform=self.transform,
                        color=col,
                        ls=style,
                        lw=1.7 * self.layout_scale,
                    )
                )
                self._text(pos + 26, y + 20, name, 10.7, MUTED)
        else:
            self._text(x + width - 18, y + 20, f"{POINTS * STEP_SECONDS / 60:g} phút gần nhất", 11.2, MUTED, align="right")

        ax = self.fig.add_axes(
            [(x + 56) / self.w, 1.0 - (y + height - 27) / self.h, (width - 80) / self.w, (height - 64) / self.h],
            facecolor="none",
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=4, labelsize=self._pt(10.0), colors=MUTED)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily(FONT_FAMILY)
        ax.grid(axis="y", color="#E4EBF3", lw=0.65 * self.layout_scale)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.4g}"))

        if not snap.rows:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "Đang chờ dữ liệu...",
                transform=ax.transAxes,
                color=MUTED,
                ha="center",
                va="center",
                fontfamily=FONT_FAMILY,
                fontsize=self._pt(11.5),
            )
            return

        ts = [r[0] for r in snap.rows]
        vals = [r[idx + 1] for r in snap.rows]
        future_pad = HORIZON * STEP_SECONDS if idx == 2 else STEP_SECONDS
        end = ts[-1] + future_pad
        start = ts[-1] - STEP_SECONDS * (POINTS - 1)
        ax.set_xticks([start + k * (end - start) / 4 for k in range(5)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: format_clock(t)))
        ax.set_xlim(start - 1, end + 1)

        series_vals = [v for v in vals if math.isfinite(v)]
        series_vals.append(limit)

        if idx == 2 and snap.forecast:
            last_t = ts[-1]
            last_v = vals[-1]
            if math.isfinite(last_v):
                f_ts = [last_t] + [last_t + (k + 1) * STEP_SECONDS for k in range(len(snap.forecast))]
                f_vals = [last_v] + list(snap.forecast)
                mae = max(0.0, snap.forecast_mae)
                lower = [max(0.0, v - mae) for v in f_vals]
                upper = [v + mae for v in f_vals]
                series_vals.extend(upper)
                series_vals.extend(lower)
                ax.fill_between(f_ts, lower, upper, color=PURPLE, alpha=0.14, linewidth=0, zorder=2)
                ax.plot(
                    f_ts,
                    f_vals,
                    lw=1.7 * self.layout_scale,
                    color=PURPLE,
                    linestyle=(0, (4, 3)),
                    marker=".",
                    markevery=list(range(1, len(f_vals))),
                    ms=5.2 * self.layout_scale,
                    zorder=4,
                )

        low, high = min(series_vals), max(series_vals)
        pad = max((high - low) * 0.14, (0.8, 1.5, 14.0)[idx])
        bottom = max(0.0, low - pad) if idx in (1, 2) else low - pad
        ax.set_ylim(bottom, high + pad)

        ax.axhline(limit, color=RED, linestyle=(0, (2, 3)), linewidth=1.0 * self.layout_scale, alpha=0.68, zorder=1)
        ax.fill_between(ts, vals, bottom, color=color, alpha=0.085, linewidth=0, zorder=2)
        ax.plot(
            ts,
            vals,
            lw=1.65 * self.layout_scale,
            color=color,
            solid_capstyle="round",
            marker="o",
            markevery=[-1],
            ms=5.2 * self.layout_scale,
            mec=WHITE,
            mew=1.0 * self.layout_scale,
            zorder=3,
        )

    def _draw_footer(self, snap: RenderSnapshot) -> None:
        self._box(0, self.h - 46, self.w, 46, 0, WHITE, BORDER)
        if snap.error:
            api_desc, api_dot, api_col = "API · Mất kết nối", RED, RED
        elif snap.connected:
            api_desc, api_dot, api_col = "API · Đã kết nối", GREEN, INK
        else:
            api_desc, api_dot, api_col = "API · Đang kết nối", BLUE, INK
        self._dot(24, self.h - 23, 3.8, api_dot)
        self._text(36, self.h - 23, api_desc, 11.2, api_col, True)

        ml_text = snap.ml_state
        if snap.live_mae is not None and not snap.error:
            ml_text = f"{snap.ml_state}  |  MAE {snap.live_mae:.1f} ppm"
        ml_color = RED if "Lỗi" in snap.ml_state else MUTED
        self._text(self.w * 0.45, self.h - 23, ml_text, 10.9, ml_color, align="center")

        student = snap.student_label
        if len(student) > 36:
            student = student[:35].rstrip() + "…"
        self._text(self.w - 24, self.h - 23, f"SV thực hiện · {student}", 10.8, MUTED, align="right")

    def draw(self, snapshot: RenderSnapshot | None = None) -> None:
        if snapshot is not None:
            self.snapshot = snapshot
        snap = self.snapshot
        f = self.fig
        f.clear()
        dpi = float(f.dpi)
        px = max(1.0, f.get_figwidth() * dpi)
        py = max(1.0, f.get_figheight() * dpi)
        dpi_ratio = dpi / 96.0
        logical_w = px / dpi_ratio
        logical_h = py / dpi_ratio
        self.layout_scale = min(logical_w / 1050.0, logical_h / 680.0, 2.0)
        self.scale = self.layout_scale * dpi_ratio
        self.w = px / self.scale
        self.h = py / self.scale
        self.transform = Affine2D().scale(self.scale, -self.scale).translate(0, py)

        self._draw_header(snap)
        row_h = (self.h - 86 - 46 - 56) / 3.0
        left_w = (self.w - 54) * 0.35
        plot_x = 34 + left_w
        plot_w = self.w - left_w - 54
        for idx in range(3):
            y = 100 + idx * (row_h + 12)
            self._draw_card(idx, y, row_h, left_w, snap)
            self._draw_plot(idx, plot_x, y, plot_w, row_h, snap)
        self._draw_footer(snap)


class EvChargerDashboard(tk.Tk):
    """Ứng dụng Tkinter thu thập dữ liệu nền, chạy suy luận LSTM và ghi CSV."""

    def __init__(self, config: AppConfig | None = None) -> None:
        enable_windows_dpi_awareness()
        super().__init__()
        self.config_obj = config or load_config()
        self.title("AIoT • Giám sát an toàn tủ sạc xe điện")

        try:
            self._real_dpi = float(self.winfo_fpixels("1i"))
        except Exception:
            self._real_dpi = 96.0
        self._real_dpi = max(96.0, min(240.0, self._real_dpi))

        self.minsize(920, 580)
        try:
            self.state("zoomed")
        except tk.TclError:
            self.geometry("1280x760")

        # Khởi tạo ở 96 DPI để Matplotlib 3.11 nhân đúng 1 lần theo device_pixel_ratio của Windows
        self.view = MonitorView(self.config_obj, dpi=96.0)
        self.icon_photo = ImageTk.PhotoImage(self.view.mark.resize((48, 48), Image.Resampling.LANCZOS))
        self.iconphoto(True, self.icon_photo)

        self.canvas = FigureCanvasTkAgg(self.view.fig, master=self)
        self._tk_widget = self.canvas.get_tk_widget()
        self._tk_widget.configure(bg=BG, highlightthickness=0)
        self._tk_widget.pack(fill="both", expand=True)
        # Không nối mpl resize_event (truyền pixel logic gây hở 20% ở scale 125%).
        # Đồng bộ trực tiếp theo pixel thực của Tk Canvas kèm debounce nhẹ.
        self._resize_after_id: str | None = None
        self._last_canvas_size: tuple[int, int] = (0, 0)
        self._tk_widget.bind("<Configure>", self._schedule_resize, add="+")

        self._results: queue.Queue[RenderSnapshot] = queue.Queue()
        self._busy = False
        self._rows: deque[tuple[float, float, float, float]] = deque(maxlen=POINTS)
        self._gas_history: deque[float] = deque(maxlen=WINDOW)
        self._last_stamp: float | None = None
        self._mae_tracker = LiveMaeTracker(maxlen=POINTS)
        self._logger = SessionCsvLogger()
        self._forecaster, self._model_error = self._load_forecaster()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(60, self._sync_and_redraw)
        self.after(50, self._poll)
        self.after(120, self._tick)

    def _load_forecaster(self) -> tuple[GasLSTMForecaster | None, str]:
        try:
            return GasLSTMForecaster(), ""
        except Exception as exc:
            print("LSTM load:", type(exc).__name__, exc)
            return None, "LSTM · Lỗi nạp mô hình"

    def _schedule_resize(self, _event=None) -> None:
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except tk.TclError:
                pass
        self._resize_after_id = self.after(50, self._sync_and_redraw)

    def _sync_and_redraw(self) -> None:
        self._resize_after_id = None
        cw = self._tk_widget.winfo_width()
        ch = self._tk_widget.winfo_height()
        if cw <= 1 or ch <= 1:
            return

        dpr = float(getattr(self.canvas, "device_pixel_ratio", 1.0) or 1.0)
        if dpr <= 1.01 and abs(float(self.view.fig.dpi) - self._real_dpi) > 0.5:
            self.view.set_dpi(self._real_dpi)

        self.view.resize_pixels(cw, ch)
        photo = getattr(self.canvas, "_tkphoto", None)
        if photo is not None:
            if int(photo.width()) != int(cw) or int(photo.height()) != int(ch):
                self.canvas.resize(SimpleNamespace(width=cw, height=ch))
        self._last_canvas_size = (cw, ch)
        self.view.draw()
        self.canvas.draw_idle()

    def _on_close(self) -> None:
        self._logger.close()
        self.destroy()

    def _tick(self) -> None:
        if not self._busy:
            self._busy = True
            threading.Thread(target=self._worker, daemon=True).start()
        self.after(PERIOD_MS, self._tick)

    def _build_error_snapshot(self) -> RenderSnapshot:
        return RenderSnapshot(
            rows=tuple(self._rows),
            forecast=None,
            forecast_mae=self._forecaster.meta.test_mae_ppm if self._forecaster else 0.0,
            statuses=(
                classify_scalar_status(None, SENSORS[0][3], is_error=True),
                classify_scalar_status(None, SENSORS[1][3], is_error=True),
                classify_gas_status(None, None, SENSORS[2][3], STEP_SECONDS, is_error=True),
            ),
            ml_state="LSTM · Chờ dữ liệu (giữ lịch sử cũ)",
            live_mae=self._mae_tracker.value,
            csv_name=self._logger.path.name,
            error=True,
            connected=False,
            source_label=self.config_obj.source_label,
            student_label=self.config_obj.student_label,
        )

    def _worker(self) -> None:
        try:
            reading = fetch_sensor_data(self.config_obj)
        except Exception as exc:
            print("API:", type(exc).__name__)
            self._gas_history.clear()
            self._mae_tracker.reset()
            self._results.put(self._build_error_snapshot())
            return

        now = time.time()
        if self._last_stamp is not None and now - self._last_stamp > 1.6 * STEP_SECONDS:
            self._gas_history.clear()
            self._mae_tracker.reset()
            self._rows.append((self._last_stamp + STEP_SECONDS, math.nan, math.nan, math.nan))
        self._last_stamp = now

        self._rows.append((now, reading.temperature, reading.humidity, reading.gas))
        self._gas_history.append(reading.gas)

        forecast: tuple[float, ...] | None = None
        if self._forecaster is None:
            ml_state = self._model_error or "LSTM · Chưa có mô hình"
        else:
            try:
                forecast = self._forecaster.predict(self._gas_history)
                if forecast is None:
                    ml_state = f"LSTM · Thu thập {len(self._gas_history)}/{self._forecaster.meta.window} mẫu"
                else:
                    ml_state = "LSTM · +12 s"
            except Exception as exc:
                print("LSTM infer:", type(exc).__name__, exc)
                ml_state = "LSTM · Lỗi suy luận"

        live_mae = self._mae_tracker.update(reading.gas, forecast)
        temp_st = classify_scalar_status(reading.temperature, SENSORS[0][3])
        hum_st = classify_scalar_status(reading.humidity, SENSORS[1][3])
        gas_st = classify_gas_status(reading.gas, forecast, SENSORS[2][3], STEP_SECONDS)
        level = overall_status_level(temp_st, hum_st, gas_st)
        self._logger.write(now, reading.temperature, reading.humidity, reading.gas, forecast, level)

        self._results.put(
            RenderSnapshot(
                rows=tuple(self._rows),
                forecast=forecast,
                forecast_mae=self._forecaster.meta.test_mae_ppm if self._forecaster else 0.0,
                statuses=(temp_st, hum_st, gas_st),
                ml_state=ml_state,
                live_mae=live_mae,
                csv_name=self._logger.path.name,
                error=False,
                connected=True,
                source_label=self.config_obj.source_label,
                student_label=self.config_obj.student_label,
            )
        )

    def _poll(self) -> None:
        try:
            snap = self._results.get_nowait()
        except queue.Empty:
            pass
        else:
            self._busy = False
            self.view.draw(snap)
            self.canvas.draw_idle()
        self.after(75, self._poll)


def main() -> None:
    enable_windows_dpi_awareness()
    app = EvChargerDashboard()
    app.mainloop()


if __name__ == "__main__":
    main()
