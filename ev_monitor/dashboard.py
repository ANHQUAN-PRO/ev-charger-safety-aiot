"""Giao diện Desktop PyQt5 nạp trực tiếp từ ui/dashboard.ui (Qt Designer).

Dùng QGroupBox, QLCDNumber, QStatusBar chuẩn từ ui/dashboard.ui kết hợp 3 đồ thị
Matplotlib nhúng qua FigureCanvasQTAgg, đồng bộ 2 chiều Firebase Realtime Database /
API cục bộ và dự báo đa bước LSTM (+12 s).

Đây là hệ thống mô phỏng học tập AIoT; không thay thế thiết bị cảnh báo cháy nổ thật.
"""

from __future__ import annotations

import io
import math
import os
import sys
import threading
import time
import types
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
import PyQt5
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image

# Fix PyQt5 5.15.x không tự tìm được thư mục plugins khi đường dẫn chứa ký tự Unicode (vd "Năm 3")
_QT_PLUGINS_DIR = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
if _QT_PLUGINS_DIR.is_dir():
    os.environ.setdefault("QT_PLUGIN_PATH", str(_QT_PLUGINS_DIR))
    _QT_PLATFORMS_DIR = _QT_PLUGINS_DIR / "platforms"
    if _QT_PLATFORMS_DIR.is_dir():
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(_QT_PLATFORMS_DIR))

from PyQt5 import uic
from PyQt5.QtCore import QEvent, QObject, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QGroupBox,
    QLabel,
    QLCDNumber,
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

WHITE = "#FFFFFF"
MUTED = "#526981"
GREEN = "#15803D"
AMBER = "#B45309"
RED = "#DC2626"
ORANGE, BLUE, TEAL, PURPLE = "#EB6B27", "#2479DE", "#009381", "#7852CA"

DEFAULT_UI_PATH = REPO_ROOT / "ui" / "dashboard.ui"
DEFAULT_HCMUTE_SVG_PATH = REPO_ROOT / "assets" / "logo_hcmute.svg"
DEFAULT_HCMUTE_LOGO_PATH = REPO_ROOT / "assets" / "logo_hcmute.png"
SENSORS_ASSETS_DIR = REPO_ROOT / "assets" / "sensors"
SENSOR_ICON_FILES: dict[str, str] = {
    "temp": "temp_icon.png",
    "hum": "hum_icon.png",
    "gas": "gas_icon.png",
}
DEVICES_ASSETS_DIR = REPO_ROOT / "assets" / "devices"
DEVICE_ICON_FILES: dict[tuple[str, bool], str] = {
    ("fan", False): "fan_off.png",
    ("fan", True): "fan_on.png",
    ("charging", True): "charger_on.png",
    ("charging", False): "charger_off.png",
}
_SENSOR_PIXMAP_CACHE: dict[tuple[str, int, int], QPixmap] = {}
_DEVICE_PIXMAP_CACHE: dict[tuple[str, bool, int, int], QPixmap] = {}
_HCMUTE_PIXMAP_CACHE: dict[tuple[str, int, int], QPixmap] = {}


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


def _normalize_dpr(dpr: float | None) -> float:
    if dpr is None or not math.isfinite(dpr) or dpr <= 0.0:
        return 1.0
    return max(1.0, min(4.0, float(dpr)))


def load_hcmute_logo_pixmap(
    target_height: int = 74,
    logo_path: Path | None = None,
    dpr: float = 1.0,
) -> QPixmap | None:
    """Nạp logo HCM-UTE thật (ưu tiên SVG nếu có, hoặc PNG pre-filter LANCZOS) chuẩn High-DPI."""
    safe_dpr = _normalize_dpr(dpr)
    if logo_path is not None:
        path = logo_path
    elif DEFAULT_HCMUTE_SVG_PATH.is_file():
        path = DEFAULT_HCMUTE_SVG_PATH
    else:
        path = DEFAULT_HCMUTE_LOGO_PATH
    if not path.is_file():
        return None

    cache_key = (str(path), target_height, round(safe_dpr * 100))
    if cache_key in _HCMUTE_PIXMAP_CACHE:
        return _HCMUTE_PIXMAP_CACHE[cache_key]

    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return None

    if path.suffix.lower() == ".svg":
        try:
            from PyQt5.QtSvg import QSvgRenderer

            renderer = QSvgRenderer(raw_bytes)
            if not renderer.isValid():
                return None
            default_size = renderer.defaultSize()
            ratio = (default_size.width() / default_size.height()) if default_size.height() > 0 else 1.0
            phys_h = max(1, round(target_height * safe_dpr))
            phys_w = max(1, round(phys_h * ratio))
            pix = QPixmap(QSize(phys_w, phys_h))
            pix.fill(Qt.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            renderer.render(painter)
            painter.end()
            pix.setDevicePixelRatio(safe_dpr)
            _HCMUTE_PIXMAP_CACHE[cache_key] = pix
            return pix
        except Exception:
            return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgba = img.convert("RGBA")
            bbox = rgba.getbbox()
            if bbox:
                pad_x = round((bbox[2] - bbox[0]) * 0.02)
                pad_y = round((bbox[3] - bbox[1]) * 0.02)
                crop_box = (
                    max(0, bbox[0] - pad_x),
                    max(0, bbox[1] - pad_y),
                    min(rgba.width, bbox[2] + pad_x),
                    min(rgba.height, bbox[3] + pad_y),
                )
                rgba = rgba.crop(crop_box)
            ratio = rgba.width / rgba.height if rgba.height > 0 else 1.0
            target_w = max(1, round(target_height * ratio))
            phys_w = max(1, round(target_w * safe_dpr))
            phys_h = max(1, round(target_height * safe_dpr))
            resized = rgba.resize((phys_w, phys_h), Image.Resampling.LANCZOS)
    except (OSError, ValueError):
        return None

    data = resized.tobytes("raw", "RGBA")
    qimg = QImage(data, resized.width, resized.height, resized.width * 4, QImage.Format_RGBA8888).copy()
    pix = QPixmap.fromImage(qimg)
    pix = pix.scaled(phys_w, phys_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pix.setDevicePixelRatio(safe_dpr)
    _HCMUTE_PIXMAP_CACHE[cache_key] = pix
    return pix


def load_sensor_pixmap(
    key: str,
    target_px: int = 44,
    dpr: float = 1.0,
) -> QPixmap | None:
    """Nạp và cache icon PNG cảm biến chuẩn High-DPI qua bytes (an toàn đường dẫn Unicode)."""
    safe_dpr = _normalize_dpr(dpr)
    cache_key = (key, target_px, round(safe_dpr * 100))
    if cache_key in _SENSOR_PIXMAP_CACHE:
        return _SENSOR_PIXMAP_CACHE[cache_key]
    filename = SENSOR_ICON_FILES.get(key)
    if not filename:
        return None
    path = SENSORS_ASSETS_DIR / filename
    if not path.is_file():
        return None
    try:
        raw_bytes = path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgba = img.convert("RGBA")
            phys_px = max(1, round(target_px * safe_dpr))
            resized = rgba.resize((phys_px, phys_px), Image.Resampling.LANCZOS)
    except (OSError, ValueError):
        return None
    data = resized.tobytes("raw", "RGBA")
    qimg = QImage(data, resized.width, resized.height, resized.width * 4, QImage.Format_RGBA8888).copy()
    pix = QPixmap.fromImage(qimg)
    pix = pix.scaled(phys_px, phys_px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pix.setDevicePixelRatio(safe_dpr)
    _SENSOR_PIXMAP_CACHE[cache_key] = pix
    return pix


def load_device_pixmap(
    key: str,
    is_on: bool,
    target_px: int = 52,
    dpr: float = 1.0,
) -> QPixmap | None:
    """Nạp và cache icon PNG trạng thái thiết bị chuẩn High-DPI qua bytes (an toàn đường dẫn Unicode)."""
    safe_dpr = _normalize_dpr(dpr)
    cache_key = (key, bool(is_on), target_px, round(safe_dpr * 100))
    if cache_key in _DEVICE_PIXMAP_CACHE:
        return _DEVICE_PIXMAP_CACHE[cache_key]
    filename = DEVICE_ICON_FILES.get((key, bool(is_on)))
    if not filename:
        return None
    path = DEVICES_ASSETS_DIR / filename
    if not path.is_file():
        return None
    try:
        raw_bytes = path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgba = img.convert("RGBA")
            phys_px = max(1, round(target_px * safe_dpr))
            resized = rgba.resize((phys_px, phys_px), Image.Resampling.LANCZOS)
    except (OSError, ValueError):
        return None
    data = resized.tobytes("raw", "RGBA")
    qimg = QImage(data, resized.width, resized.height, resized.width * 4, QImage.Format_RGBA8888).copy()
    pix = QPixmap.fromImage(qimg)
    pix = pix.scaled(phys_px, phys_px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pix.setDevicePixelRatio(safe_dpr)
    _DEVICE_PIXMAP_CACHE[cache_key] = pix
    return pix


def format_student_header_lines(student_label: str) -> tuple[str, str]:
    """Tách nhãn sinh viên thành 2 dòng hiển thị góc phải header trường."""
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


def _status_color(level: str) -> str:
    if level in ("warning", "error"):
        return RED
    if level == "early_warning":
        return AMBER
    if level == "normal":
        return GREEN
    return MUTED


class EmbeddedChart(QObject):
    """Nhúng một FigureCanvasQTAgg vào QWidget trống trong ui/dashboard.ui."""

    def __init__(self, host: QWidget, idx: int, limit: float, color: str) -> None:
        super().__init__(host)
        self._host = host
        self._idx = idx
        self._limit = limit
        self._color = color

        layout = host.layout()
        if layout is None:
            layout = QVBoxLayout(host)
            layout.setContentsMargins(2, 2, 2, 2)
            layout.setSpacing(0)

        self.fig = Figure(figsize=(6.4, 1.9), dpi=100, facecolor=WHITE)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.canvas)
        host.installEventFilter(self)

        self._last_args: tuple[
            tuple[tuple[float, float, float, float], ...],
            tuple[float, ...] | None,
            float,
        ] = ((), None, 0.0)
        self._last_n_ticks = 5
        self._apply_responsive_margins()
        self.update_chart((), None, 0.0)

    def _apply_responsive_margins(self) -> int:
        canvas_w = max(self.canvas.width(), self._host.width(), 320)
        right = min(0.952, max(0.908, 1.0 - 40.0 / canvas_w))
        left = min(0.118, max(0.068, 46.0 / canvas_w))
        self.fig.subplots_adjust(left=left, right=right, top=0.90, bottom=0.22)
        return 4 if canvas_w < 640 else 5

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self._host and event.type() == QEvent.Resize and self._last_args[0]:
            rows, forecast, forecast_mae = self._last_args
            n_ticks = self._apply_responsive_margins()
            if n_ticks != self._last_n_ticks:
                self.update_chart(rows, forecast, forecast_mae)
            else:
                self.canvas.draw_idle()
        return super().eventFilter(obj, event)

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
        ax.grid(axis="y", color="#E2E8F0", lw=0.7)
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
                    ms=5.0,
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
            ms=5.2,
            mec=WHITE,
            mew=1.0,
            zorder=3,
        )
        self.canvas.draw_idle()


class _WorkerSignals(QObject):
    snapshot_ready = pyqtSignal(object)
    controls_ready = pyqtSignal(object)


class EvChargerWindow(QMainWindow):
    """Cửa sổ chính PyQt5 nạp trực tiếp ui/dashboard.ui và gắn logic AIoT."""

    def __init__(
        self,
        config: AppConfig | None = None,
        start_workers: bool = True,
        ui_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.config_obj = config or load_config()
        self._ui_path = ui_path or DEFAULT_UI_PATH
        self._load_ui_file()

        self._last_dpr = _normalize_dpr(self.devicePixelRatioF())
        self._icon_states: dict[str, tuple[bool, int]] = {}
        self._controls = ControlState()
        self._busy = False
        self._rows: deque[tuple[float, float, float, float]] = deque(maxlen=POINTS)
        self._gas_history: deque[float] = deque(maxlen=WINDOW)
        self._last_stamp: float | None = None
        self._mae_tracker = LiveMaeTracker(maxlen=POINTS)
        self._logger = SessionCsvLogger() if start_workers else None
        self._forecaster, self._model_error = self._load_forecaster()

        self._bind_widgets()
        self._refresh_hidpi_assets(force=True)
        self._apply_device_ui("fan", False)
        self._apply_device_ui("charging", True)

        self._signals = _WorkerSignals()
        self._signals.snapshot_ready.connect(self.apply_snapshot)
        self._signals.controls_ready.connect(self._on_controls_synced)

        self._timer: QTimer | None = None
        if start_workers:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(PERIOD_MS)
            QTimer.singleShot(120, self._tick)

    def _load_ui_file(self) -> None:
        # Đảm bảo uic.loadUi không lỗi khi chưa chạy pyrcc5 tạo resources_rc.py;
        # ảnh thật sẽ được nạp lại chuẩn High-DPI từ assets/ ngay sau khi loadUi.
        if "resources_rc" not in sys.modules:
            sys.modules["resources_rc"] = types.ModuleType("resources_rc")
        uic.loadUi(str(self._ui_path), self)

    def _bind_widgets(self) -> None:
        self.lbl_logo: QLabel = self.findChild(QLabel, "lbl_logo")
        self.lbl_title: QLabel = self.findChild(QLabel, "lbl_title")
        self.lbl_student: QLabel = self.findChild(QLabel, "lbl_student")
        self.lbl_update: QLabel = self.findChild(QLabel, "lbl_update")

        self.sensor_icon_labels: dict[str, QLabel] = {
            "temp": self.findChild(QLabel, "lbl_temp_img"),
            "hum": self.findChild(QLabel, "lbl_hum_img"),
            "gas": self.findChild(QLabel, "lbl_gas_img"),
        }
        self.lbl_temp_img = self.sensor_icon_labels["temp"]
        self.lbl_hum_img = self.sensor_icon_labels["hum"]
        self.lbl_gas_img = self.sensor_icon_labels["gas"]

        self.lcds: tuple[QLCDNumber, QLCDNumber, QLCDNumber] = (
            self.findChild(QLCDNumber, "lcd_temp"),
            self.findChild(QLCDNumber, "lcd_hum"),
            self.findChild(QLCDNumber, "lcd_gas"),
        )
        self.state_labels: tuple[QLabel, QLabel, QLabel] = (
            self.findChild(QLabel, "lbl_temp_state"),
            self.findChild(QLabel, "lbl_hum_state"),
            self.findChild(QLabel, "lbl_gas_state"),
        )
        self.lbl_gas_detail: QLabel = self.findChild(QLabel, "lbl_gas_detail")
        self.lbl_gas_detail.setVisible(False)

        self.grp_fan: QGroupBox = self.findChild(QGroupBox, "grp_fan")
        self.grp_charge: QGroupBox = self.findChild(QGroupBox, "grp_charge")
        self.lbl_fan_img: QLabel = self.findChild(QLabel, "lbl_fan_img")
        self.lbl_fan_state: QLabel = self.findChild(QLabel, "lbl_fan_state")
        self.btn_fan_on: QPushButton = self.findChild(QPushButton, "btn_fan_on")
        self.btn_fan_off: QPushButton = self.findChild(QPushButton, "btn_fan_off")
        self.lbl_charge_img: QLabel = self.findChild(QLabel, "lbl_charge_img")
        self.lbl_charge_state: QLabel = self.findChild(QLabel, "lbl_charge_state")
        self.btn_charge_on: QPushButton = self.findChild(QPushButton, "btn_charge_on")
        self.btn_charge_off: QPushButton = self.findChild(QPushButton, "btn_charge_off")

        for btn in (self.btn_fan_on, self.btn_fan_off, self.btn_charge_on, self.btn_charge_off):
            btn.setCursor(Qt.PointingHandCursor)

        self.btn_fan_on.clicked.connect(lambda _=False: self.toggle_device("fan", True))
        self.btn_fan_off.clicked.connect(lambda _=False: self.toggle_device("fan", False))
        self.btn_charge_on.clicked.connect(lambda _=False: self.toggle_device("charging", True))
        self.btn_charge_off.clicked.connect(lambda _=False: self.toggle_device("charging", False))

        self.device_icon_labels = {"fan": self.lbl_fan_img, "charging": self.lbl_charge_img}
        self.device_state_labels = {"fan": self.lbl_fan_state, "charging": self.lbl_charge_state}

        self.charts: list[EmbeddedChart] = [
            EmbeddedChart(self.findChild(QWidget, "chart_temp"), 0, SENSORS[0][3], ORANGE),
            EmbeddedChart(self.findChild(QWidget, "chart_hum"), 1, SENSORS[1][3], BLUE),
            EmbeddedChart(self.findChild(QWidget, "chart_gas"), 2, SENSORS[2][3], TEAL),
        ]

        # QStatusBar chuẩn của QMainWindow
        sbar = self.statusBar()
        sbar.setSizeGripEnabled(False)
        self.lbl_status_conn = QLabel(f"Trạng thái: {self.config_obj.footer_source_label} - Đang kết nối")
        self.lbl_status_conn.setStyleSheet("padding-left: 8px; font-weight: bold; color: #334155;")
        self.lbl_status_lstm = QLabel("LSTM (+12s) | Đang chờ")
        self.lbl_status_lstm.setStyleSheet("padding-right: 10px; color: #475569;")
        sbar.addWidget(self.lbl_status_conn, 1)
        sbar.addPermanentWidget(self.lbl_status_lstm)

        name, sid = format_student_header_lines(self.config_obj.student_label)
        self.lbl_student.setText(f"{name}\n{sid}" if sid else name)
        self.lbl_update.setText(f"{self.config_obj.source_label} - Chu kỳ {STEP_SECONDS:g} giây")

    def _refresh_hidpi_assets(self, force: bool = False) -> None:
        dpr = _normalize_dpr(self.devicePixelRatioF())
        if not force and abs(dpr - self._last_dpr) <= 0.01:
            return
        self._last_dpr = dpr
        self.lbl_logo.setScaledContents(False)
        for lbl in self.sensor_icon_labels.values():
            lbl.setScaledContents(False)
        self.lbl_fan_img.setScaledContents(False)
        self.lbl_charge_img.setScaledContents(False)

        logo_pix = load_hcmute_logo_pixmap(74, dpr=dpr)
        if logo_pix is not None:
            self.lbl_logo.setPixmap(logo_pix)

        for sensor_key, lbl in self.sensor_icon_labels.items():
            s_pix = load_sensor_pixmap(sensor_key, 44, dpr=dpr)
            if s_pix is not None:
                lbl.setPixmap(s_pix)

        self._icon_states.clear()
        self._apply_device_ui("fan", self._controls.fan)
        self._apply_device_ui("charging", self._controls.charging)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._refresh_hidpi_assets(force=False)

    def _apply_device_ui(self, key: str, is_on: bool) -> None:
        is_on_bool = bool(is_on)
        icon_key = (is_on_bool, round(self._last_dpr * 100))
        if self._icon_states.get(key) != icon_key:
            pix = load_device_pixmap(key, is_on_bool, 52, self._last_dpr)
            if pix is not None:
                self.device_icon_labels[key].setPixmap(pix)
                self._icon_states[key] = icon_key

        if key == "fan":
            if is_on_bool:
                self.grp_fan.setStyleSheet(
                    "QGroupBox#grp_fan { background-color: #F0F9FF; border: 1px solid #7DD3FC; "
                    "border-radius: 4px; margin-top: 9px; font-size: 12px; color: #0F172A; }"
                    "QGroupBox#grp_fan::title { background-color: #F0F9FF; left: 8px; padding: 0 4px; }"
                )
                self.lbl_fan_state.setText("ĐANG BẬT")
                self.lbl_fan_state.setStyleSheet("color: #0284C7; font-size: 11px; font-weight: bold;")
                self.btn_fan_on.setStyleSheet(
                    "background-color: #0284C7; color: #FFFFFF; border: 1px solid #0369A1; border-radius: 4px;"
                )
                self.btn_fan_off.setStyleSheet(
                    "background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;"
                )
            else:
                self.grp_fan.setStyleSheet(
                    "QGroupBox#grp_fan { background-color: #F8FAFC; border: 1px solid #CBD5E1; "
                    "border-radius: 4px; margin-top: 9px; font-size: 12px; color: #1E293B; }"
                    "QGroupBox#grp_fan::title { background-color: #F8FAFC; left: 8px; padding: 0 4px; }"
                )
                self.lbl_fan_state.setText("TẮT")
                self.lbl_fan_state.setStyleSheet("color: #475569; font-size: 11px; font-weight: bold;")
                self.btn_fan_on.setStyleSheet(
                    "background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;"
                )
                self.btn_fan_off.setStyleSheet(
                    "background-color: #334155; color: #FFFFFF; border: 1px solid #1E293B; border-radius: 4px;"
                )
        else:
            if is_on_bool:
                self.grp_charge.setStyleSheet(
                    "QGroupBox#grp_charge { background-color: #F0FDF4; border: 1px solid #86EFAC; "
                    "border-radius: 4px; margin-top: 9px; font-size: 12px; color: #0F172A; }"
                    "QGroupBox#grp_charge::title { background-color: #F0FDF4; left: 8px; padding: 0 4px; }"
                )
                self.lbl_charge_state.setText("ĐANG SẠC")
                self.lbl_charge_state.setStyleSheet("color: #16A34A; font-size: 11px; font-weight: bold;")
                self.btn_charge_on.setStyleSheet(
                    "background-color: #16A34A; color: #FFFFFF; border: 1px solid #15803D; border-radius: 4px;"
                )
                self.btn_charge_off.setStyleSheet(
                    "background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;"
                )
            else:
                self.grp_charge.setStyleSheet(
                    "QGroupBox#grp_charge { background-color: #FEF2F2; border: 1px solid #FCA5A5; "
                    "border-radius: 4px; margin-top: 9px; font-size: 12px; color: #0F172A; }"
                    "QGroupBox#grp_charge::title { background-color: #FEF2F2; left: 8px; padding: 0 4px; }"
                )
                self.lbl_charge_state.setText("ĐÃ NGẮT")
                self.lbl_charge_state.setStyleSheet("color: #DC2626; font-size: 11px; font-weight: bold;")
                self.btn_charge_on.setStyleSheet(
                    "background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;"
                )
                self.btn_charge_off.setStyleSheet(
                    "background-color: #DC2626; color: #FFFFFF; border: 1px solid #B91C1C; border-radius: 4px;"
                )

    def set_controls(self, state: ControlState) -> None:
        self._controls = state
        self._apply_device_ui("fan", state.fan)
        self._apply_device_ui("charging", state.charging)

    def _load_forecaster(self) -> tuple[GasLSTMForecaster | None, str]:
        try:
            return GasLSTMForecaster(), ""
        except Exception as exc:
            print("LSTM load:", type(exc).__name__, exc)
            return None, "LSTM lỗi nạp mô hình"

    def toggle_device(self, key: str, value: bool) -> None:
        if key not in ("fan", "charging"):
            return
        new_state = ControlState(
            fan=value if key == "fan" else self._controls.fan,
            charging=value if key == "charging" else self._controls.charging,
            updated_by="dashboard",
            timestamp=time.time(),
        )
        self.set_controls(new_state)

        def _push_bg() -> None:
            try:
                saved = push_controls(self.config_obj, new_state)
                self._signals.controls_ready.emit(saved)
            except Exception as exc:
                print("Controls sync:", type(exc).__name__)

        threading.Thread(target=_push_bg, daemon=True).start()

    def _on_controls_synced(self, state: ControlState) -> None:
        self.set_controls(state)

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
            ml_state="LSTM (+12s) - Chờ dữ liệu",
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
            ml_state = self._model_error or "LSTM chưa có mô hình"
        else:
            try:
                forecast = self._forecaster.predict(self._gas_history)
                if forecast is None:
                    ml_state = f"LSTM: Thu thập {len(self._gas_history)}/{self._forecaster.meta.window} mẫu"
                else:
                    ml_state = "LSTM (+12s)"
            except Exception as exc:
                print("LSTM infer:", type(exc).__name__, exc)
                ml_state = "LSTM lỗi suy luận"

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
        """Cập nhật toàn bộ widget nạp từ ui/dashboard.ui (an toàn luồng Qt chính)."""
        self._busy = False
        clock_text = format_clock(snap.rows[-1][0]) if snap.rows else "--:--:--"
        self.lbl_update.setText(f"{snap.source_label} - Chu kỳ {STEP_SECONDS:g} giây - Cập nhật {clock_text}")

        name, sid = format_student_header_lines(snap.student_label)
        self.lbl_student.setText(f"{name}\n{sid}" if sid else name)

        for idx in range(3):
            st = snap.statuses[idx]
            color = _status_color(st.level)
            val: float | None = None
            if snap.rows and not snap.error:
                raw_v = snap.rows[-1][idx + 1]
                if math.isfinite(raw_v):
                    val = raw_v

            lcd = self.lcds[idx]
            if val is None:
                lcd.display("----")
            elif idx == 2:
                lcd.display(f"{val:.0f}")
            else:
                lcd.display(f"{val:.1f}")
            lcd.setStyleSheet(
                f"QLCDNumber {{ background-color: #FFFFFF; border: 1px solid #B8C4CE; color: {color if st.level != 'normal' else '#0F172A'}; }}"
            )

            self.state_labels[idx].setText(st.label)
            self.state_labels[idx].setStyleSheet(f"color: {color}; font-size: 11.5px; font-weight: bold;")

            self.charts[idx].update_chart(
                snap.rows,
                snap.forecast if idx == 2 else None,
                snap.forecast_mae,
            )

        gas_detail = snap.statuses[2].detail
        self.lbl_gas_detail.setText(gas_detail)
        self.lbl_gas_detail.setVisible(bool(gas_detail))

        self.set_controls(snap.controls)

        if snap.error:
            self.lbl_status_conn.setText(f"Trạng thái: {snap.footer_source_label} - Mất kết nối")
            self.lbl_status_conn.setStyleSheet(f"padding-left: 8px; font-weight: bold; color: {RED};")
        elif snap.connected:
            self.lbl_status_conn.setText(f"Trạng thái: {snap.footer_source_label} - Đã kết nối")
            self.lbl_status_conn.setStyleSheet(f"padding-left: 8px; font-weight: bold; color: {GREEN};")
        else:
            self.lbl_status_conn.setText(f"Trạng thái: {snap.footer_source_label} - Đang kết nối")
            self.lbl_status_conn.setStyleSheet("padding-left: 8px; font-weight: bold; color: #334155;")

        ml_text = snap.ml_state
        if snap.live_mae is not None and not snap.error:
            ml_text = f"{snap.ml_state} | MAE: {snap.live_mae:.1f} ppm"
        self.lbl_status_lstm.setText(ml_text)
        self.lbl_status_lstm.setStyleSheet(
            f"padding-right: 10px; color: {RED if 'lỗi' in snap.ml_state.lower() else '#475569'};"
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
