"""Giao diện Desktop PyQt5 giám sát an toàn tủ sạc xe điện (AIoT).

Dùng widget chuẩn PyQt5 + QSS hiện đại, nhúng 3 đồ thị Matplotlib qua FigureCanvasQTAgg,
tách luồng đọc/ghi mạng nền để không đơ UI khi mất kết nối, hỗ trợ đồng bộ 2 chiều
Firebase Realtime Database / API cục bộ và dự báo đa bước LSTM (+12 s).

Đây là hệ thống mô phỏng học tập AIoT; không thay thế thiết bị cảnh báo cháy nổ thật.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import PyQt5
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image, ImageDraw, ImageOps

# Fix PyQt5 5.15.x không tự tìm được thư mục plugins khi đường dẫn chứa ký tự Unicode (vd "Năm 3")
_QT_PLUGINS_DIR = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
if _QT_PLUGINS_DIR.is_dir():
    os.environ.setdefault("QT_PLUGIN_PATH", str(_QT_PLUGINS_DIR))
    _QT_PLATFORMS_DIR = _QT_PLUGINS_DIR / "platforms"
    if _QT_PLATFORMS_DIR.is_dir():
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(_QT_PLATFORMS_DIR))

from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QIcon, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

matplotlib.rcParams["text.antialiased"] = True
matplotlib.rcParams["path.simplify"] = False

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ev_monitor.firebase_client import ControlState  # noqa: E402
from ev_monitor.monitor_engine import (  # noqa: E402
    HORIZON,
    PACKAGE_DIR,
    PERIOD_MS,
    POINTS,
    REPO_ROOT,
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
    fetch_controls,
    fetch_sensor_data,
    load_config,
    overall_status_level,
    push_controls,
)

FONT_FAMILY = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"

# Bảng màu đồng bộ
BG = "#F1F5F9"
WHITE = "#FFFFFF"
NAVY = "#0F2942"
HEADER_TEXT = "#0F172A"
INK = "#142D46"
MUTED = "#526981"
BORDER = "#DFE8F0"
FOOTER_BORDER = "#DBE4ED"
GREEN, GREEN_BG = "#087A56", "#E6F7F0"
AMBER, AMBER_BG = "#B45309", "#FEF3C7"
RED, RED_BG = "#C43445", "#FDE9ED"
ORANGE, BLUE, TEAL, PURPLE = "#EB6B27", "#2479DE", "#009381", "#7852CA"
DEFAULT_HCMUTE_LOGO_PATH = REPO_ROOT / "assets" / "logo_hcmute.png"
DEVICES_ASSETS_DIR = REPO_ROOT / "assets" / "devices"
DEVICE_ICON_FILES: dict[tuple[str, bool], str] = {
    ("fan", False): "fan_off.png",
    ("fan", True): "fan_on.png",
    ("charger_cutoff", False): "charger_cutoff_off.png",
    ("charger_cutoff", True): "charger_cutoff_on.png",
}
_DEVICE_PIXMAP_CACHE: dict[tuple[str, bool, int], QPixmap] = {}

_SUPERSAMPLE = 256
_FINAL_ICON_PX = 128
_ICON_CACHE: dict[tuple[int, str], Image.Image] = {}
_LOGO_CACHE: dict[str, Image.Image] = {}


@dataclass(frozen=True)
class RenderSnapshot:
    rows: tuple[tuple[float, float, float, float], ...]
    forecast: tuple[float, ...] | None
    forecast_mae: float
    statuses: tuple[SensorStatus, SensorStatus, SensorStatus]
    ml_state: str
    live_mae: float | None
    error: bool
    connected: bool
    source_label: str
    footer_source_label: str
    student_label: str
    controls: ControlState = ControlState()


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
    default_target = (
        PACKAGE_DIR / "logo.png"
        if (PACKAGE_DIR / "logo.png").exists()
        else REPO_ROOT / "assets" / "logo.png"
    )
    target = logo_path or default_target
    cache_key = str(target)
    if cache_key in _LOGO_CACHE:
        return _LOGO_CACHE[cache_key]

    if target.exists():
        try:
            with Image.open(target) as img:
                im = ImageOps.fit(
                    img.convert("RGBA"),
                    (_SUPERSAMPLE, _SUPERSAMPLE),
                    method=Image.Resampling.LANCZOS,
                )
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
    c1 = np.array([14, 165, 164], dtype=np.float32)
    c2 = np.array([29, 78, 216], dtype=np.float32)
    rgb = (c1 * (1.0 - t[..., None]) + c2 * t[..., None]).astype(np.uint8)
    alpha = np.full((s, s, 1), 255, dtype=np.uint8)
    grad = Image.fromarray(np.concatenate([rgb, alpha], axis=-1), mode="RGBA")

    canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).ellipse((4, 4, s - 4, s - 4), fill=(94, 234, 212, 120))
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).ellipse((14, 14, s - 14, s - 14), fill=255)
    canvas = Image.composite(grad, canvas, mask)

    draw = ImageDraw.Draw(canvas)
    draw.ellipse((24, 24, s - 24, s - 24), outline=(255, 255, 255, 130), width=5)
    bolt = [(142, 48), (78, 138), (124, 138), (108, 208), (178, 114), (132, 114)]
    draw.polygon([(x + 2, y + 6) for x, y in bolt], fill=(15, 23, 42, 70))
    draw.polygon(bolt, fill=(255, 255, 255, 255))

    out = canvas.resize((_FINAL_ICON_PX, _FINAL_ICON_PX), Image.Resampling.LANCZOS)
    _LOGO_CACHE[cache_key] = out
    return out


def _draw_pastel_base(bg_hex: str, ring_hex: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    s = _SUPERSAMPLE
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse(
        (8, 8, s - 8, s - 8),
        fill=(*_hex_to_rgb(bg_hex), 255),
        outline=(*_hex_to_rgb(ring_hex), 255),
        width=6,
    )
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
    draw.rounded_rectangle((100, 48, 140, 168), radius=20, fill=white, outline=accent, width=10)
    draw.ellipse((84, 134, 156, 206), fill=white, outline=accent, width=10)
    draw.rectangle((110, 132, 130, 168), fill=white)
    draw.rounded_rectangle((113, mercury_top, 127, 174), radius=7, fill=accent)
    draw.ellipse((98, 148, 142, 192), fill=accent)
    draw.ellipse((106, 156, 118, 168), fill=(255, 255, 255, 165))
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

    top, right, bottom, left = (128.0, 48.0), (182.0, 148.0), (128.0, 206.0), (74.0, 148.0)
    drop_pts = (
        _bezier_points(top, (144.0, 74.0), (182.0, 114.0), right, 32)
        + _bezier_points(right, (182.0, 182.0), (159.0, 206.0), bottom, 28)
        + _bezier_points(bottom, (97.0, 206.0), (74.0, 182.0), left, 28)
        + _bezier_points(left, (74.0, 114.0), (112.0, 74.0), top, 32)
    )
    draw.polygon(drop_pts, fill=main)

    shade = Image.new("RGBA", (_SUPERSAMPLE, _SUPERSAMPLE), (0, 0, 0, 0))
    ImageDraw.Draw(shade).ellipse((116, 112, 224, 224), fill=(*dark[:3], 85))
    mask = Image.new("L", (_SUPERSAMPLE, _SUPERSAMPLE), 0)
    ImageDraw.Draw(mask).polygon(drop_pts, fill=255)
    img = Image.composite(Image.alpha_composite(img, shade), img, mask)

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
    icon = _render_thermometer(tone) if idx == 0 else (_render_droplet(tone) if idx == 1 else _render_gas(tone))
    _ICON_CACHE[key] = icon
    return icon


def pil_to_qpixmap(img: Image.Image, target_px: int) -> QPixmap:
    """Chuyển ảnh PIL RGBA sang QPixmap sắc nét cho High-DPI."""
    rgba = img.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    qimg = QImage(data, rgba.width, rgba.height, rgba.width * 4, QImage.Format_RGBA8888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(target_px * 2, target_px * 2, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def load_hcmute_logo_pixmap(
    target_height: int = 80,
    logo_path: Path | None = None,
) -> QPixmap | None:
    """Nạp logo HCMUTE thật qua bytes để tránh lỗi đường dẫn Unicode trên Windows."""
    path = logo_path or DEFAULT_HCMUTE_LOGO_PATH
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    pix = QPixmap()
    if not pix.loadFromData(data):
        return None
    scaled = pix.scaledToHeight(target_height * 2, Qt.SmoothTransformation)
    scaled.setDevicePixelRatio(2.0)
    return scaled


def load_device_pixmap(key: str, is_on: bool, target_px: int = 52) -> QPixmap | None:
    """Nạp và cache icon PNG trạng thái thiết bị qua bytes (an toàn đường dẫn Unicode)."""
    cache_key = (key, bool(is_on), target_px)
    if cache_key in _DEVICE_PIXMAP_CACHE:
        return _DEVICE_PIXMAP_CACHE[cache_key]
    filename = DEVICE_ICON_FILES.get((key, bool(is_on)))
    if not filename:
        return None
    path = DEVICES_ASSETS_DIR / filename
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    pix = QPixmap()
    if not pix.loadFromData(data):
        return None
    scaled = pix.scaled(target_px * 2, target_px * 2, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    scaled.setDevicePixelRatio(2.0)
    _DEVICE_PIXMAP_CACHE[cache_key] = scaled
    return scaled


def format_student_header_lines(student_label: str) -> tuple[str, str]:
    """Tách nhãn sinh viên thành 2 dòng hiển thị ở góc phải header trường."""
    text = student_label.strip()
    if not text:
        return ("", "")
    if " - " in text:
        name, sid = text.split(" - ", 1)
    elif "-" in text:
        name, sid = text.split("-", 1)
    else:
        return (text.upper(), "")
    line1 = name.strip().upper()
    sid_clean = sid.strip()
    if not sid_clean:
        return (line1, "")
    line2 = sid_clean if sid_clean.upper().startswith("MSSV") else f"MSSV: {sid_clean}"
    return (line1, line2)


def format_clock(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _pill_style(level: str) -> tuple[str, str]:
    if level in ("warning", "error"):
        return RED, RED_BG
    if level == "early_warning":
        return AMBER, AMBER_BG
    if level == "normal":
        return GREEN, GREEN_BG
    return MUTED, "#EDF3F9"


class MetricCardWidget(QFrame):
    """Thẻ hiển thị 1 thông số cảm biến ở cột trái."""

    def __init__(self, idx: int, label: str, unit: str, limit: float, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._idx = idx
        self._unit = unit
        self._limit = limit
        self._icon_size = 54
        self.setObjectName("Card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(14)

        self._icon_lbl = QLabel()
        self._icon_lbl.setFixedSize(self._icon_size, self._icon_size)
        self._icon_lbl.setScaledContents(True)
        self._last_tone = ""
        self._set_icon("waiting")
        top.addWidget(self._icon_lbl, 0, Qt.AlignVCenter)

        val_col = QVBoxLayout()
        val_col.setSpacing(2)
        self._name_lbl = QLabel(label)
        self._name_lbl.setObjectName("CardTitle")
        self._val_lbl = QLabel(f"— {unit}")
        self._val_lbl.setObjectName("MetricValue")
        val_col.addWidget(self._name_lbl)
        val_col.addWidget(self._val_lbl)
        top.addLayout(val_col, 1)
        root.addLayout(top)

        root.addStretch(1)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self._pill_lbl = QLabel("● Đang chờ")
        self._pill_lbl.setObjectName("StatusPill")
        self._pill_lbl.setAlignment(Qt.AlignCenter)
        self._limit_lbl = QLabel(f"Ngưỡng {limit:g} {unit}")
        self._limit_lbl.setObjectName("LimitLabel")
        bottom.addWidget(self._pill_lbl, 0, Qt.AlignLeft)
        bottom.addStretch(1)
        bottom.addWidget(self._limit_lbl, 0, Qt.AlignRight)
        root.addLayout(bottom)

        self._detail_lbl = QLabel("")
        self._detail_lbl.setObjectName("DetailAmber")
        self._detail_lbl.setVisible(False)
        root.addWidget(self._detail_lbl)

    def _set_icon(self, level: str) -> None:
        tone = "warning" if level in ("warning", "error") else ("early" if level == "early_warning" else "normal")
        if tone != self._last_tone:
            self._last_tone = tone
            self._icon_lbl.setPixmap(pil_to_qpixmap(get_sensor_icon(self._idx, level), self._icon_size))

    def update_metric(self, value: float | None, status: SensorStatus) -> None:
        self._set_icon(status.level)
        if value is None or not math.isfinite(value):
            num_txt = "—"
        elif self._idx == 2:
            num_txt = f"{value:.0f}"
        else:
            num_txt = f"{value:.1f}"

        val_color = RED if status.level in ("warning", "error") else (AMBER if status.level == "early_warning" else INK)
        self._val_lbl.setText(f"{num_txt} {self._unit}")
        self._val_lbl.setStyleSheet(f"color: {val_color}; font-size: 25px; font-weight: 700;")

        fg, bg = _pill_style(status.level)
        self._pill_lbl.setText(f"● {status.label}")
        self._pill_lbl.setStyleSheet(
            f"background: {bg}; color: {fg}; border-radius: 11px; "
            "padding: 3px 11px; font-size: 11.5px; font-weight: 600;"
        )
        if status.detail:
            self._detail_lbl.setText(status.detail)
            self._detail_lbl.setVisible(True)
        else:
            self._detail_lbl.setText("")
            self._detail_lbl.setVisible(False)


class DeviceControlPanel(QFrame):
    """Khối điều khiển 2 thiết bị dạng 2 ô dọc cạnh nhau, đồng bộ Firebase / API cục bộ."""

    device_toggled = pyqtSignal(str, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._state = ControlState()
        self._icon_size = 52
        self._icon_states: dict[str, bool] = {}
        self.icon_labels: dict[str, QLabel] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(8)

        title = QLabel("Điều khiển thiết bị")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        tiles_row = QHBoxLayout()
        tiles_row.setSpacing(10)

        self._rows: dict[str, tuple[QFrame, QLabel, QLabel, QPushButton, QPushButton, str, str, str, str, str, str]] = {}
        self._add_tile(
            tiles_row,
            key="fan",
            name="Quạt hút khí",
            off_text="TẮT",
            on_text="ĐANG BẬT",
            off_text_color="#64748B",
            on_color="#0284C7",
            on_bg="#F0F9FF",
            on_border="#BAE6FD",
        )
        self._add_tile(
            tiles_row,
            key="charger_cutoff",
            name="Ngắt nguồn sạc",
            off_text="BÌNH THƯỜNG",
            on_text="ĐÃ NGẮT",
            off_text_color="#16A34A",
            on_color="#DC2626",
            on_bg="#FEF2F2",
            on_border="#FECACA",
        )
        layout.addLayout(tiles_row)

    def _add_tile(
        self,
        parent_layout: QHBoxLayout,
        key: str,
        name: str,
        off_text: str,
        on_text: str,
        off_text_color: str,
        on_color: str,
        on_bg: str,
        on_border: str,
    ) -> None:
        tile = QFrame()
        tile.setObjectName("ControlTile")
        tile.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        col = QVBoxLayout(tile)
        col.setContentsMargins(8, 10, 8, 9)
        col.setSpacing(4)

        lbl_icon = QLabel()
        lbl_icon.setFixedSize(self._icon_size, self._icon_size)
        lbl_icon.setScaledContents(False)
        lbl_icon.setAlignment(Qt.AlignCenter)
        col.addWidget(lbl_icon, 0, Qt.AlignHCenter)
        self.icon_labels[key] = lbl_icon

        lbl_name = QLabel(name)
        lbl_name.setObjectName("ControlName")
        lbl_name.setAlignment(Qt.AlignCenter)
        col.addWidget(lbl_name)

        lbl_state = QLabel(off_text)
        lbl_state.setObjectName("ControlState")
        lbl_state.setAlignment(Qt.AlignCenter)
        col.addWidget(lbl_state)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 3, 0, 0)
        btn_row.setSpacing(6)
        btn_row.setAlignment(Qt.AlignCenter)

        btn_on = QPushButton("ON")
        btn_off = QPushButton("OFF")
        btn_on.setFixedSize(44, 26)
        btn_off.setFixedSize(44, 26)
        btn_on.setCursor(Qt.PointingHandCursor)
        btn_off.setCursor(Qt.PointingHandCursor)
        btn_on.clicked.connect(lambda _=False, k=key: self.device_toggled.emit(k, True))
        btn_off.clicked.connect(lambda _=False, k=key: self.device_toggled.emit(k, False))
        btn_row.addWidget(btn_on)
        btn_row.addWidget(btn_off)
        col.addLayout(btn_row)

        parent_layout.addWidget(tile, 1)
        self._rows[key] = (
            tile,
            lbl_icon,
            lbl_state,
            btn_on,
            btn_off,
            off_text,
            on_text,
            off_text_color,
            on_color,
            on_bg,
            on_border,
        )
        self._apply_row(key, False)

    def _apply_row(self, key: str, is_on: bool) -> None:
        (
            tile,
            lbl_icon,
            lbl_state,
            btn_on,
            btn_off,
            off_text,
            on_text,
            off_text_color,
            on_color,
            on_bg,
            on_border,
        ) = self._rows[key]
        is_on_bool = bool(is_on)
        if self._icon_states.get(key) != is_on_bool:
            pix = load_device_pixmap(key, is_on_bool, self._icon_size)
            if pix is not None:
                lbl_icon.setPixmap(pix)
                self._icon_states[key] = is_on_bool

        if is_on_bool:
            tile.setStyleSheet(
                f"QFrame#ControlTile {{ background: {on_bg}; border: 1px solid {on_border}; border-radius: 10px; }}"
            )
            lbl_state.setText(on_text)
            lbl_state.setStyleSheet(f"color: {on_color}; font-size: 10.5px; font-weight: 700; border: none; background: transparent;")
            btn_on.setStyleSheet(
                f"background: {on_color}; color: #FFFFFF; border: none; "
                "border-radius: 6px; font-size: 11px; font-weight: 700;"
            )
            btn_off.setStyleSheet(
                "background: #FFFFFF; color: #526981; border: 1px solid #CBD5E1; "
                "border-radius: 6px; font-size: 11px; font-weight: 600;"
            )
        else:
            tile.setStyleSheet(
                "QFrame#ControlTile { background: #F8FAFC; border: 1px solid #E4EBF3; border-radius: 10px; }"
            )
            lbl_state.setText(off_text)
            lbl_state.setStyleSheet(f"color: {off_text_color}; font-size: 10.5px; font-weight: 700; border: none; background: transparent;")
            btn_on.setStyleSheet(
                "background: #FFFFFF; color: #526981; border: 1px solid #CBD5E1; "
                "border-radius: 6px; font-size: 11px; font-weight: 600;"
            )
            btn_off.setStyleSheet(
                "background: #334E68; color: #FFFFFF; border: none; "
                "border-radius: 6px; font-size: 11px; font-weight: 700;"
            )

    def set_controls(self, state: ControlState) -> None:
        self._state = state
        self._apply_row("fan", state.fan)
        self._apply_row("charger_cutoff", state.charger_cutoff)


class SensorChartWidget(QFrame):
    """Thẻ chứa đồ thị Matplotlib nhúng trực tiếp bằng FigureCanvasQTAgg."""

    def __init__(self, idx: int, label: str, unit: str, limit: float, color: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._idx = idx
        self._limit = limit
        self._color = color
        self.setObjectName("Card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 8)
        layout.setSpacing(2)

        head = QHBoxLayout()
        title = QLabel(f"{label} ({unit})")
        title.setObjectName("ChartTitle")
        head.addWidget(title)
        head.addStretch(1)
        if idx == 2:
            leg_api = QLabel(f'<span style="color:{color};font-weight:700;">—</span> Số đo')
            leg_lstm = QLabel(
                f'<span style="color:{PURPLE};font-weight:700;">--</span> LSTM (+{int(HORIZON * STEP_SECONDS)} s)'
            )
            leg_api.setObjectName("LegendLabel")
            leg_lstm.setObjectName("LegendLabel")
            head.addWidget(leg_api)
            head.addSpacing(12)
            head.addWidget(leg_lstm)
        else:
            span_lbl = QLabel(f"{POINTS * STEP_SECONDS / 60:g} phút gần nhất")
            span_lbl.setObjectName("LegendLabel")
            head.addWidget(span_lbl)
        layout.addLayout(head)

        self.fig = Figure(figsize=(6.4, 1.9), dpi=100, facecolor=WHITE)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.canvas, 1)

        self._last_args: tuple[
            tuple[tuple[float, float, float, float], ...],
            tuple[float, ...] | None,
            float,
        ] = ((), None, 0.0)
        self._last_n_ticks = 5
        self._apply_responsive_margins()
        self.update_chart((), None, 0.0)

    def _apply_responsive_margins(self) -> int:
        canvas_w = max(self.canvas.width(), 320)
        right = min(0.952, max(0.910, 1.0 - 38.0 / canvas_w))
        left = min(0.115, max(0.068, 46.0 / canvas_w))
        self.fig.subplots_adjust(left=left, right=right, top=0.91, bottom=0.20)
        return 4 if canvas_w < 640 else 5

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._last_args[0]:
            rows, forecast, forecast_mae = self._last_args
            n_ticks = self._apply_responsive_margins()
            if n_ticks != self._last_n_ticks:
                self.update_chart(rows, forecast, forecast_mae)
            else:
                self.canvas.draw_idle()

    def update_chart(
        self,
        rows: tuple[tuple[float, float, float, float], ...],
        forecast: tuple[float, ...] | None,
        forecast_mae: float,
    ) -> None:
        self._last_args = (rows, forecast, forecast_mae)
        n_ticks = self._apply_responsive_margins()
        self._last_n_ticks = n_ticks
        ax = self.ax
        ax.clear()
        ax.set_facecolor(WHITE)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=8.5, colors=MUTED)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily(FONT_FAMILY)
        ax.grid(axis="y", color="#E4EBF3", lw=0.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.4g}"))

        if not rows:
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
                fontsize=9.5,
            )
            self.canvas.draw_idle()
            return

        ts = [r[0] for r in rows]
        vals = [r[self._idx + 1] for r in rows]
        future_pad = HORIZON * STEP_SECONDS if self._idx == 2 else STEP_SECONDS
        end = ts[-1] + future_pad
        start = ts[-1] - STEP_SECONDS * (POINTS - 1)
        ax.set_xticks([start + k * (end - start) / (n_ticks - 1) for k in range(n_ticks)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: format_clock(t)))
        ax.set_xlim(start - 1.5, end + 1.5)

        series_vals = [v for v in vals if math.isfinite(v)]
        series_vals.append(self._limit)

        if self._idx == 2 and forecast:
            last_t = ts[-1]
            last_v = vals[-1]
            if math.isfinite(last_v):
                f_ts = [last_t] + [last_t + (k + 1) * STEP_SECONDS for k in range(len(forecast))]
                f_vals = [last_v] + list(forecast)
                mae = max(0.0, forecast_mae)
                lower = [max(0.0, v - mae) for v in f_vals]
                upper = [v + mae for v in f_vals]
                series_vals.extend(upper)
                series_vals.extend(lower)
                ax.fill_between(f_ts, lower, upper, color=PURPLE, alpha=0.14, linewidth=0, zorder=2)
                ax.plot(
                    f_ts,
                    f_vals,
                    lw=1.7,
                    color=PURPLE,
                    linestyle=(0, (4, 3)),
                    marker=".",
                    markevery=list(range(1, len(f_vals))),
                    ms=5.2,
                    zorder=4,
                )

        low, high = min(series_vals), max(series_vals)
        pad = max((high - low) * 0.14, (0.8, 1.5, 14.0)[self._idx])
        bottom = max(0.0, low - pad) if self._idx in (1, 2) else low - pad
        ax.set_ylim(bottom, high + pad)

        ax.axhline(self._limit, color=RED, linestyle=(0, (2, 3)), linewidth=1.0, alpha=0.72, zorder=1)
        ax.fill_between(ts, vals, bottom, color=self._color, alpha=0.09, linewidth=0, zorder=2)
        ax.plot(
            ts,
            vals,
            lw=1.75,
            color=self._color,
            solid_capstyle="round",
            marker="o",
            markevery=[-1],
            ms=5.4,
            mec=WHITE,
            mew=1.0,
            zorder=3,
        )
        self.canvas.draw_idle()


class _WorkerSignals(QObject):
    snapshot_ready = pyqtSignal(object)
    controls_ready = pyqtSignal(object)


class EvChargerWindow(QMainWindow):
    """Cửa sổ chính PyQt5 đồng bộ cảm biến, LSTM và điều khiển thiết bị 2 chiều."""

    def __init__(self, config: AppConfig | None = None, start_workers: bool = True) -> None:
        super().__init__()
        self.config_obj = config or load_config()
        self.setWindowTitle("AIoT • Giám sát an toàn tủ sạc xe điện")
        self.setMinimumSize(920, 620)
        icon_pix = load_hcmute_logo_pixmap(48)
        self.setWindowIcon(QIcon(icon_pix if icon_pix is not None else pil_to_qpixmap(build_logo(), 48)))

        self._signals = _WorkerSignals()
        self._signals.snapshot_ready.connect(self.apply_snapshot)
        self._signals.controls_ready.connect(self._on_controls_synced)

        self._controls = ControlState()
        self._busy = False
        self._rows: deque[tuple[float, float, float, float]] = deque(maxlen=POINTS)
        self._gas_history: deque[float] = deque(maxlen=WINDOW)
        self._last_stamp: float | None = None
        self._mae_tracker = LiveMaeTracker(maxlen=POINTS)
        self._logger = SessionCsvLogger() if start_workers else None
        self._forecaster, self._model_error = self._load_forecaster()

        self._build_ui()
        self._apply_stylesheet()

        self._timer: QTimer | None = None
        if start_workers:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(PERIOD_MS)
            QTimer.singleShot(120, self._tick)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("RootBg")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame()
        header.setObjectName("Header")
        header.setMinimumHeight(92)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(20, 6, 22, 6)
        h_layout.setSpacing(12)

        left_box = QWidget()
        left_box.setMinimumWidth(88)
        left_hdr = QHBoxLayout(left_box)
        left_hdr.setContentsMargins(0, 0, 0, 0)
        self._logo_lbl = QLabel()
        self._logo_lbl.setScaledContents(False)
        self._logo_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hcmute_pix = load_hcmute_logo_pixmap(76)
        if hcmute_pix is not None:
            self._logo_lbl.setPixmap(hcmute_pix)
        left_hdr.addWidget(self._logo_lbl, 0, Qt.AlignLeft | Qt.AlignVCenter)
        h_layout.addWidget(left_box, 1)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        school_lbl = QLabel("TRƯỜNG ĐẠI HỌC SƯ PHẠM KỸ THUẬT TP.HCM")
        school_lbl.setObjectName("HeaderSchool")
        school_lbl.setAlignment(Qt.AlignCenter)
        faculty_lbl = QLabel("KHOA ĐIỆN - ĐIỆN TỬ")
        faculty_lbl.setObjectName("HeaderSubLine")
        faculty_lbl.setAlignment(Qt.AlignCenter)
        course_lbl = QLabel("CƠ SỞ VÀ ỨNG DỤNG IOT")
        course_lbl.setObjectName("HeaderSubLine")
        course_lbl.setAlignment(Qt.AlignCenter)
        title_col.addWidget(school_lbl)
        title_col.addWidget(faculty_lbl)
        title_col.addWidget(course_lbl)
        h_layout.addLayout(title_col, 4)

        right_box = QWidget()
        right_box.setMinimumWidth(118)
        student_col = QVBoxLayout(right_box)
        student_col.setContentsMargins(0, 0, 0, 0)
        student_col.setSpacing(3)
        student_col.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        student_name, student_id = format_student_header_lines(self.config_obj.student_label)
        self._student_name_lbl = QLabel(student_name)
        self._student_name_lbl.setObjectName("HeaderStudent")
        self._student_name_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._student_id_lbl = QLabel(student_id)
        self._student_id_lbl.setObjectName("HeaderStudent")
        self._student_id_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._student_id_lbl.setVisible(bool(student_id))
        student_col.addWidget(self._student_name_lbl)
        student_col.addWidget(self._student_id_lbl)
        h_layout.addWidget(right_box, 1)
        outer.addWidget(header)

        topic_bar = QFrame()
        topic_bar.setObjectName("TopicBar")
        topic_bar.setMinimumHeight(34)
        tb_layout = QHBoxLayout(topic_bar)
        tb_layout.setContentsMargins(20, 5, 22, 5)
        tb_layout.setSpacing(12)

        topic_title = QLabel("Đề tài: HỆ THỐNG GIÁM SÁT AN TOÀN TỦ SẠC XE ĐIỆN (AIoT)")
        topic_title.setObjectName("TopicTitle")
        self._topic_meta_lbl = QLabel(
            f'<span style="color:{GREEN};">●</span> {self.config_obj.source_label}'
            f"  •  {STEP_SECONDS:g} s  •  Cập nhật —"
        )
        self._topic_meta_lbl.setObjectName("TopicMeta")
        self._topic_meta_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        tb_layout.addWidget(topic_title, 1)
        tb_layout.addWidget(self._topic_meta_lbl, 0, Qt.AlignRight | Qt.AlignVCenter)
        outer.addWidget(topic_bar)

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(16, 12, 16, 12)
        body_layout.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)
        self.cards: list[MetricCardWidget] = []
        for idx, (_, label, unit, limit) in enumerate(SENSORS):
            card = MetricCardWidget(idx, label, unit, limit)
            card.setMinimumWidth(260)
            self.cards.append(card)
            left_col.addWidget(card, 1)

        self.control_panel = DeviceControlPanel()
        self.control_panel.device_toggled.connect(self.toggle_device)
        left_col.addWidget(self.control_panel, 0)
        body_layout.addLayout(left_col, 32)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        self.charts: list[SensorChartWidget] = []
        colors = (ORANGE, BLUE, TEAL)
        for idx, (_, label, unit, limit) in enumerate(SENSORS):
            chart = SensorChartWidget(idx, label, unit, limit, colors[idx])
            self.charts.append(chart)
            right_col.addWidget(chart, 1)
        body_layout.addLayout(right_col, 68)
        outer.addWidget(body, 1)

        footer = QFrame()
        footer.setObjectName("Footer")
        footer.setFixedHeight(36)
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(20, 0, 22, 0)
        f_layout.setSpacing(12)

        self._footer_api = QLabel(f"● {self.config_obj.footer_source_label} · Đang kết nối")
        self._footer_api.setObjectName("FooterApi")
        self._footer_api.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._footer_ml = QLabel("LSTM · Đang chờ")
        self._footer_ml.setObjectName("FooterMl")
        self._footer_ml.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        f_layout.addWidget(self._footer_api, 1)
        f_layout.addWidget(self._footer_ml, 1)
        outer.addWidget(footer)

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(
            f"""
            QWidget {{
                font-family: "{FONT_FAMILY}";
                color: {INK};
            }}
            QWidget#RootBg {{
                background: {BG};
            }}
            QFrame#Header {{
                background: {WHITE};
                border-bottom: 1px solid #CBD5E1;
            }}
            QLabel#HeaderSchool {{
                color: {HEADER_TEXT};
                font-size: 18px;
                font-weight: 700;
            }}
            QLabel#HeaderSubLine {{
                color: {HEADER_TEXT};
                font-size: 15px;
                font-weight: 700;
            }}
            QLabel#HeaderStudent {{
                color: {HEADER_TEXT};
                font-size: 14.5px;
                font-weight: 700;
            }}
            QFrame#TopicBar {{
                background: #F8FAFC;
                border-bottom: 1px solid #E2E8F0;
            }}
            QLabel#TopicTitle {{
                color: {NAVY};
                font-size: 13.5px;
                font-weight: 700;
            }}
            QLabel#TopicMeta {{
                color: #475569;
                font-size: 12px;
            }}
            QFrame#Card {{
                background: {WHITE};
                border: 1px solid {BORDER};
                border-radius: 12px;
            }}
            QFrame#ControlTile {{
                background: #F8FAFC;
                border: 1px solid #E4EBF3;
                border-radius: 10px;
            }}
            QLabel#CardTitle {{
                color: {MUTED};
                font-size: 12.5px;
                font-weight: 600;
            }}
            QLabel#SectionTitle {{
                color: {INK};
                font-size: 12.5px;
                font-weight: 700;
            }}
            QLabel#ControlName {{
                color: {INK};
                font-size: 11.5px;
                font-weight: 600;
                border: none;
                background: transparent;
            }}
            QLabel#LimitLabel {{
                color: {MUTED};
                font-size: 11px;
            }}
            QLabel#DetailAmber {{
                color: {AMBER};
                font-size: 10.5px;
                font-weight: 700;
            }}
            QLabel#ChartTitle {{
                color: {INK};
                font-size: 12.5px;
                font-weight: 700;
            }}
            QLabel#LegendLabel {{
                color: {MUTED};
                font-size: 11px;
            }}
            QFrame#Footer {{
                background: {WHITE};
                border-top: 1px solid {FOOTER_BORDER};
            }}
            QLabel#FooterApi {{
                color: {INK};
                font-size: 11.5px;
                font-weight: 700;
            }}
            QLabel#FooterMl {{
                color: {MUTED};
                font-size: 11.5px;
            }}
            QLabel#FooterStudent {{
                color: {MUTED};
                font-size: 11.5px;
            }}
            """
        )

    def _load_forecaster(self) -> tuple[GasLSTMForecaster | None, str]:
        try:
            return GasLSTMForecaster(), ""
        except Exception as exc:
            print("LSTM load:", type(exc).__name__, exc)
            return None, "LSTM · Lỗi nạp mô hình"

    def toggle_device(self, key: str, value: bool) -> None:
        if key not in ("fan", "charger_cutoff"):
            return
        new_state = ControlState(
            fan=value if key == "fan" else self._controls.fan,
            charger_cutoff=value if key == "charger_cutoff" else self._controls.charger_cutoff,
            updated_by="dashboard",
            timestamp=time.time(),
        )
        self._controls = new_state
        self.control_panel.set_controls(new_state)

        def _push_bg() -> None:
            try:
                saved = push_controls(self.config_obj, new_state)
                self._signals.controls_ready.emit(saved)
            except Exception as exc:
                print("Controls sync:", type(exc).__name__)

        threading.Thread(target=_push_bg, daemon=True).start()

    def _on_controls_synced(self, state: ControlState) -> None:
        self._controls = state
        self.control_panel.set_controls(state)

    def _tick(self) -> None:
        if not self._busy:
            self._busy = True
            threading.Thread(target=self._worker, daemon=True).start()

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
            error=True,
            connected=False,
            source_label=self.config_obj.source_label,
            footer_source_label=self.config_obj.footer_source_label,
            student_label=self.config_obj.student_label,
            controls=self._controls,
        )

    def _worker(self) -> None:
        try:
            reading = fetch_sensor_data(self.config_obj)
        except Exception as exc:
            print("Sensor fetch:", type(exc).__name__)
            self._gas_history.clear()
            self._mae_tracker.reset()
            self._signals.snapshot_ready.emit(self._build_error_snapshot())
            return

        try:
            self._controls = fetch_controls(self.config_obj, timeout=(1.0, 1.5))
        except Exception:
            pass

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
        if self._logger is not None:
            self._logger.write(now, reading.temperature, reading.humidity, reading.gas, forecast, level)

        self._signals.snapshot_ready.emit(
            RenderSnapshot(
                rows=tuple(self._rows),
                forecast=forecast,
                forecast_mae=self._forecaster.meta.test_mae_ppm if self._forecaster else 0.0,
                statuses=(temp_st, hum_st, gas_st),
                ml_state=ml_state,
                live_mae=live_mae,
                error=False,
                connected=True,
                source_label=self.config_obj.source_label,
                footer_source_label=self.config_obj.footer_source_label,
                student_label=self.config_obj.student_label,
                controls=self._controls,
            )
        )

    def apply_snapshot(self, snap: RenderSnapshot) -> None:
        """Cập nhật toàn bộ giao diện từ RenderSnapshot (an toàn luồng Qt chính)."""
        self._busy = False
        dot_color = "#DC2626" if snap.error else GREEN
        clock_text = format_clock(snap.rows[-1][0]) if snap.rows else "—"
        self._topic_meta_lbl.setText(
            f'<span style="color:{dot_color};">●</span> {snap.source_label}'
            f"  •  {STEP_SECONDS:g} s  •  Cập nhật {clock_text}"
        )

        student_name, student_id = format_student_header_lines(snap.student_label)
        self._student_name_lbl.setText(student_name)
        self._student_id_lbl.setText(student_id)
        self._student_id_lbl.setVisible(bool(student_id))

        for idx in range(3):
            val: float | None = None
            if snap.rows and not snap.error:
                raw_v = snap.rows[-1][idx + 1]
                if math.isfinite(raw_v):
                    val = raw_v
            self.cards[idx].update_metric(val, snap.statuses[idx])
            self.charts[idx].update_chart(
                snap.rows,
                snap.forecast if idx == 2 else None,
                snap.forecast_mae,
            )

        self._controls = snap.controls
        self.control_panel.set_controls(snap.controls)

        if snap.error:
            self._footer_api.setText(f"● {snap.footer_source_label} · Mất kết nối")
            self._footer_api.setStyleSheet(f"color: {RED}; font-size: 11.5px; font-weight: 700;")
        elif snap.connected:
            self._footer_api.setText(
                f'<span style="color:{GREEN};">●</span> {snap.footer_source_label} · Đã kết nối'
            )
            self._footer_api.setStyleSheet(f"color: {INK}; font-size: 11.5px; font-weight: 700;")
        else:
            self._footer_api.setText(f"● {snap.footer_source_label} · Đang kết nối")
            self._footer_api.setStyleSheet(f"color: {MUTED}; font-size: 11.5px; font-weight: 700;")

        ml_text = snap.ml_state
        if snap.live_mae is not None and not snap.error:
            ml_text = f"{snap.ml_state}  |  MAE {snap.live_mae:.1f} ppm"
        self._footer_ml.setText(ml_text)
        self._footer_ml.setStyleSheet(
            f"color: {RED if 'Lỗi' in snap.ml_state else MUTED}; font-size: 11.5px;"
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._timer is not None:
            self._timer.stop()
        if self._logger is not None:
            self._logger.close()
        super().closeEvent(event)


def create_app() -> QApplication:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont(FONT_FAMILY, 10))
    return app


def main() -> int:
    app = create_app()
    window = EvChargerWindow()
    window.showMaximized()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
