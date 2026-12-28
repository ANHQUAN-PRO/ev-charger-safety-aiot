import csv
import io
import json
import math
import os
import sys
import threading
import time
import types
import webbrowser
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import PyQt5
import requests
import torch
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image

# Chi dinh duong dan Qt plugins de tranh loi khi thu muc chua ky tu Unicode
QT_PLUGINS_DIR = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
if QT_PLUGINS_DIR.is_dir():
    os.environ.setdefault("QT_PLUGIN_PATH", str(QT_PLUGINS_DIR))
    qt_platforms = QT_PLUGINS_DIR / "platforms"
    if qt_platforms.is_dir():
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(qt_platforms))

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

import firebase_db
import sensor_api

matplotlib.rcParams["text.antialiased"] = True
matplotlib.rcParams["path.simplify"] = False

BASE_DIR = Path(__file__).resolve().parent
UI_PATH = BASE_DIR / "ui" / "dashboard.ui"
MODEL_PATH = BASE_DIR / "models" / "gas_lstm_forecast.pt"
META_PATH = BASE_DIR / "models" / "gas_lstm_metadata.json"
LOGS_DIR = BASE_DIR / "logs"

ASSETS_DIR = BASE_DIR / "assets"
LOGO_SVG_PATH = ASSETS_DIR / "logo_hcmute.svg"
LOGO_PNG_PATH = ASSETS_DIR / "logo_hcmute.png"
SENSOR_ICONS = {
    "temp": ASSETS_DIR / "sensors" / "temp_icon.png",
    "hum": ASSETS_DIR / "sensors" / "hum_icon.png",
    "gas": ASSETS_DIR / "sensors" / "gas_icon.png",
}
DEVICE_ICONS = {
    ("fan", False): ASSETS_DIR / "devices" / "fan_off.png",
    ("fan", True): ASSETS_DIR / "devices" / "fan_on.png",
    ("charging", True): ASSETS_DIR / "devices" / "charger_on.png",
    ("charging", False): ASSETS_DIR / "devices" / "charger_off.png",
}

DEFAULT_API_URL = "http://127.0.0.1:8000/sensors"
DEFAULT_CONTROLS_URL = "http://127.0.0.1:8000/controls"
DEFAULT_STUDENT = "Võ Anh Quân - 24119180"
PERIOD_MS = 2000
STEP_SECONDS = 2.0
POINTS = 60
WINDOW = 12
HORIZON = 6
MAX_DATA_AGE_SECONDS = 12.0

LIMITS = (45.0, 80.0, 400.0)
FONT_FAMILY = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
WHITE = "#FFFFFF"
MUTED = "#526981"
GREEN = "#15803D"
AMBER = "#B45309"
RED = "#DC2626"
ORANGE, BLUE, TEAL, PURPLE = "#EB6B27", "#2479DE", "#009381", "#7852CA"
LEVEL_RANK = {"waiting": 0, "normal": 1, "early_warning": 2, "warning": 3, "error": 4}

_PIXMAP_CACHE = {}


def _safe_dpr(dpr):
    if dpr is None or not math.isfinite(dpr) or dpr <= 0:
        return 1.0
    return max(1.0, min(4.0, float(dpr)))


# Nap anh logo hoac icon bang Pillow theo dung ti le DPI man hinh
def load_pixmap_hidpi(path, target_w, target_h, dpr=1.0, crop_alpha=False):
    safe_dpr = _safe_dpr(dpr)
    key = (str(path), target_w, target_h, round(safe_dpr * 100), crop_alpha)
    if key in _PIXMAP_CACHE:
        return _PIXMAP_CACHE[key]
    if not path.is_file():
        return None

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
            sz = renderer.defaultSize()
            ratio = (sz.width() / sz.height()) if sz.height() > 0 else 1.0
            phys_h = max(1, round(target_h * safe_dpr))
            phys_w = max(1, round(phys_h * ratio))
            pix = QPixmap(QSize(phys_w, phys_h))
            pix.fill(Qt.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            renderer.render(painter)
            painter.end()
            pix.setDevicePixelRatio(safe_dpr)
            _PIXMAP_CACHE[key] = pix
            return pix
        except Exception:
            return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgba = img.convert("RGBA")
            if crop_alpha:
                bbox = rgba.getbbox()
                if bbox:
                    pad_x = round((bbox[2] - bbox[0]) * 0.02)
                    pad_y = round((bbox[3] - bbox[1]) * 0.02)
                    rgba = rgba.crop((
                        max(0, bbox[0] - pad_x),
                        max(0, bbox[1] - pad_y),
                        min(rgba.width, bbox[2] + pad_x),
                        min(rgba.height, bbox[3] + pad_y),
                    ))
                ratio = rgba.width / rgba.height if rgba.height > 0 else 1.0
                phys_h = max(1, round(target_h * safe_dpr))
                phys_w = max(1, round(round(target_h * ratio) * safe_dpr))
            else:
                phys_w = max(1, round(target_w * safe_dpr))
                phys_h = max(1, round(target_h * safe_dpr))
            resized = rgba.resize((phys_w, phys_h), Image.Resampling.LANCZOS)
    except (OSError, ValueError):
        return None

    data = resized.tobytes("raw", "RGBA")
    qimg = QImage(data, resized.width, resized.height, resized.width * 4, QImage.Format_RGBA8888).copy()
    pix = QPixmap.fromImage(qimg).scaled(phys_w, phys_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pix.setDevicePixelRatio(safe_dpr)
    _PIXMAP_CACHE[key] = pix
    return pix


def format_student_lines(label):
    text = str(label or "").strip()
    if not text:
        return "", ""
    if " - " in text:
        name, sid = text.split(" - ", 1)
    elif "-" in text:
        name, sid = text.split("-", 1)
    else:
        return text.upper(), ""
    sid = sid.strip()
    if not sid:
        return name.strip().upper(), ""
    line2 = sid if sid.upper().startswith("MSSV") else f"MSSV: {sid}"
    return name.strip().upper(), line2


def format_clock(ts):
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def status_color(level):
    if level in ("warning", "error"):
        return RED
    if level == "early_warning":
        return AMBER
    if level == "normal":
        return GREEN
    return MUTED


# Kiem tra du lieu JSON cam bien truoc khi dua len giao dien
def parse_sensor_payload(data):
    if not isinstance(data, dict):
        raise ValueError("Du lieu cam bien khong phai JSON object")
    temp = data.get("temperature", data.get("Nhiet do"))
    hum = data.get("humidity", data.get("Do am"))
    gas = data.get("gas", data.get("Gas"))
    for name, val in (("temperature", temp), ("humidity", hum), ("gas", gas)):
        if val is None or isinstance(val, bool):
            raise ValueError(f"Gia tri {name} khong hop le")
    temp, hum, gas = float(temp), float(hum), float(gas)
    if not all(math.isfinite(v) for v in (temp, hum, gas)):
        raise ValueError("Gia tri cam bien phai huu han")
    if not 0.0 <= hum <= 100.0 or gas < 0.0:
        raise ValueError("Gia tri cam bien nam ngoai gioi han")
    raw_ts = data.get("timestamp", 0.0)
    ts = float(raw_ts) if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) else 0.0
    return {
        "temperature": temp,
        "humidity": hum,
        "gas": gas,
        "scenario": str(data.get("scenario", "api")),
        "timestamp": ts,
    }


def classify_scalar(value, limit, is_error=False):
    if is_error:
        return {"level": "error", "label": "Mất dữ liệu", "detail": ""}
    if value is None or not math.isfinite(value):
        return {"level": "waiting", "label": "Đang chờ", "detail": ""}
    if value >= limit:
        return {"level": "warning", "label": "Cảnh báo", "detail": ""}
    return {"level": "normal", "label": "Bình thường", "detail": ""}


def classify_gas(value, forecast, limit=400.0, is_error=False):
    if is_error:
        return {"level": "error", "label": "Mất dữ liệu", "detail": ""}
    if value is None or not math.isfinite(value):
        return {"level": "waiting", "label": "Đang chờ", "detail": ""}
    if value >= limit:
        return {"level": "warning", "label": "Cảnh báo", "detail": ""}
    if forecast:
        for idx, pred in enumerate(forecast, start=1):
            if math.isfinite(pred) and pred >= limit:
                eta = int(round(idx * STEP_SECONDS))
                return {
                    "level": "early_warning",
                    "label": "Cảnh báo sớm",
                    "detail": f"Dự báo vượt ngưỡng ~{eta} s",
                }
    return {"level": "normal", "label": "Bình thường", "detail": ""}


# Nap mo hinh LSTM da huan luyen san trong thu muc models/
class GasLSTMModel:
    def __init__(self, model_path=MODEL_PATH, meta_path=META_PATH):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.window = int(meta["window"])
        self.horizon = int(meta["horizon"])
        self.offset = float(meta["offset"])
        self.scale = float(meta["scale"])
        self.test_mae = float(meta.get("test_mae_ppm", 0.0))
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Thong so scale trong metadata khong hop le")
        # Doc qua BytesIO de tranh loi duong dan co dau Unicode
        self._model = torch.export.load(io.BytesIO(model_path.read_bytes())).module()
        print("Da nap mo hinh LSTM thanh cong")

    def predict(self, history):
        if len(history) < self.window:
            return None
        seq = list(history)[-self.window :]
        norm = ((np.asarray(seq, dtype=np.float32) - self.offset) / self.scale).reshape(1, self.window, 1)
        with torch.inference_mode():
            pred_norm = self._model(torch.from_numpy(norm)).squeeze(0).cpu().numpy()
        return [max(0.0, float(y) * self.scale + self.offset) for y in pred_norm]


# Nhung bieu do Matplotlib vao QWidget trong ui/dashboard.ui
class ChartWidget(QObject):
    def __init__(self, host, idx, limit, color):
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

        self._last_data = ([], None, 0.0)
        self._last_ticks = 5
        self.update_chart([], None, 0.0)

    def _adjust_margins(self):
        w = max(self.canvas.width(), self._host.width(), 320)
        right = min(0.952, max(0.908, 1.0 - 40.0 / w))
        left = min(0.118, max(0.068, 46.0 / w))
        self.fig.subplots_adjust(left=left, right=right, top=0.90, bottom=0.22)
        return 4 if w < 640 else 5

    def eventFilter(self, obj, event):
        if obj is self._host and event.type() == QEvent.Resize and self._last_data[0]:
            rows, forecast, mae = self._last_data
            ticks = self._adjust_margins()
            if ticks != self._last_ticks:
                self.update_chart(rows, forecast, mae)
            else:
                self.canvas.draw_idle()
        return super().eventFilter(obj, event)

    def update_chart(self, rows, forecast, forecast_mae):
        self._last_data = (rows, forecast, forecast_mae)
        n_ticks = self._adjust_margins()
        self._last_ticks = n_ticks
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
                0.5, 0.5, "Đang chờ dữ liệu...",
                transform=ax.transAxes, color=MUTED,
                ha="center", va="center", fontfamily=FONT_FAMILY, fontsize=9.5,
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
            last_t, last_v = ts[-1], vals[-1]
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
                    f_ts, f_vals, lw=1.7, color=PURPLE, linestyle=(0, (4, 3)),
                    marker=".", markevery=list(range(1, len(f_vals))), ms=5.0, zorder=4,
                )

        low, high = min(series_vals), max(series_vals)
        pad = max((high - low) * 0.14, (0.8, 1.5, 14.0)[self._idx])
        bottom = max(0.0, low - pad) if self._idx in (1, 2) else low - pad
        ax.set_ylim(bottom, high + pad)
        ax.axhline(self._limit, color=RED, linestyle=(0, (2, 3)), linewidth=1.0, alpha=0.72, zorder=1)
        ax.fill_between(ts, vals, bottom, color=self._color, alpha=0.09, linewidth=0, zorder=2)
        ax.plot(
            ts, vals, lw=1.75, color=self._color, solid_capstyle="round",
            marker="o", markevery=[-1], ms=5.2, mec=WHITE, mew=1.0, zorder=3,
        )
        self.canvas.draw_idle()


class DashboardWindow(QMainWindow):
    data_ready = pyqtSignal(dict)
    controls_synced = pyqtSignal(dict)

    def __init__(self, server_info=None, start_workers=True):
        super().__init__()
        self.server_info = server_info

        # Doc cau hinh tu .env
        firebase_db.load_env()
        self.api_url = os.getenv("EV_API_URL", DEFAULT_API_URL).strip() or DEFAULT_API_URL
        self.controls_url = self.api_url.replace("/sensors", "/controls") if "/sensors" in self.api_url else DEFAULT_CONTROLS_URL
        self.use_firebase = firebase_db.is_firebase_enabled()
        self.student_label = os.getenv("STUDENT_LABEL", DEFAULT_STUDENT).strip() or DEFAULT_STUDENT
        self.source_label = "Firebase Realtime DB" if self.use_firebase else "API cục bộ"
        self.footer_source = "Firebase" if self.use_firebase else "API cục bộ"

        # Nap giao dien Qt Designer truc tiep tu ui/dashboard.ui
        if "resources_rc" not in sys.modules:
            sys.modules["resources_rc"] = types.ModuleType("resources_rc")
        uic.loadUi(str(UI_PATH), self)

        self.last_dpr = _safe_dpr(self.devicePixelRatioF())
        self.icon_cache_keys = {}
        self.controls = {"fan": False, "charging": True, "updated_by": "system", "timestamp": 0.0}
        self.busy = False
        self.rows = deque(maxlen=POINTS)
        self.gas_history = deque(maxlen=WINDOW)
        self.last_stamp = None
        self.pending_pred = None
        self.abs_errors = deque(maxlen=POINTS)

        self.csv_file = None
        self.csv_writer = None
        if start_workers:
            self._open_csv_log()

        self.lstm_model = None
        self.model_error = ""
        try:
            self.lstm_model = GasLSTMModel()
        except Exception as exc:
            self.model_error = "LSTM lỗi nạp mô hình"
            print("Khong nap duoc LSTM:", exc)

        self._bind_widgets()
        self._refresh_icons(force=True)
        self._apply_device_ui("fan", False)
        self._apply_device_ui("charging", True)

        self.data_ready.connect(self.update_ui)
        self.controls_synced.connect(self.apply_controls)

        self.timer = None
        if start_workers:
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._tick)
            self.timer.start(PERIOD_MS)
            QTimer.singleShot(150, self._tick)

    def _open_csv_log(self):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = LOGS_DIR / f"session_{stamp}.csv"
        self.csv_file = path.open("w", encoding="utf-8", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(
            ("timestamp", "temperature", "humidity", "gas", "lstm_next_1", "lstm_max_6", "status_level")
        )
        self.csv_file.flush()

    def _bind_widgets(self):
        self.lbl_logo = self.findChild(QLabel, "lbl_logo")
        self.lbl_student = self.findChild(QLabel, "lbl_student")
        self.lbl_update = self.findChild(QLabel, "lbl_update")
        self.lbl_temp_img = self.findChild(QLabel, "lbl_temp_img")
        self.lbl_hum_img = self.findChild(QLabel, "lbl_hum_img")
        self.lbl_gas_img = self.findChild(QLabel, "lbl_gas_img")
        self.lcds = (
            self.findChild(QLCDNumber, "lcd_temp"),
            self.findChild(QLCDNumber, "lcd_hum"),
            self.findChild(QLCDNumber, "lcd_gas"),
        )
        self.state_labels = (
            self.findChild(QLabel, "lbl_temp_state"),
            self.findChild(QLabel, "lbl_hum_state"),
            self.findChild(QLabel, "lbl_gas_state"),
        )
        self.lbl_gas_detail = self.findChild(QLabel, "lbl_gas_detail")
        self.lbl_gas_detail.setVisible(False)

        self.grp_fan = self.findChild(QGroupBox, "grp_fan")
        self.grp_charge = self.findChild(QGroupBox, "grp_charge")
        self.lbl_fan_img = self.findChild(QLabel, "lbl_fan_img")
        self.lbl_fan_state = self.findChild(QLabel, "lbl_fan_state")
        self.btn_fan_on = self.findChild(QPushButton, "btn_fan_on")
        self.btn_fan_off = self.findChild(QPushButton, "btn_fan_off")
        self.lbl_charge_img = self.findChild(QLabel, "lbl_charge_img")
        self.lbl_charge_state = self.findChild(QLabel, "lbl_charge_state")
        self.btn_charge_on = self.findChild(QPushButton, "btn_charge_on")
        self.btn_charge_off = self.findChild(QPushButton, "btn_charge_off")

        # Noi su kien nut bam
        for btn in (self.btn_fan_on, self.btn_fan_off, self.btn_charge_on, self.btn_charge_off):
            btn.setCursor(Qt.PointingHandCursor)
        self.btn_fan_on.clicked.connect(lambda: self.toggle_device("fan", True))
        self.btn_fan_off.clicked.connect(lambda: self.toggle_device("fan", False))
        self.btn_charge_on.clicked.connect(lambda: self.toggle_device("charging", True))
        self.btn_charge_off.clicked.connect(lambda: self.toggle_device("charging", False))

        self.charts = [
            ChartWidget(self.findChild(QWidget, "chart_temp"), 0, LIMITS[0], ORANGE),
            ChartWidget(self.findChild(QWidget, "chart_hum"), 1, LIMITS[1], BLUE),
            ChartWidget(self.findChild(QWidget, "chart_gas"), 2, LIMITS[2], TEAL),
        ]

        sbar = self.statusBar()
        sbar.setSizeGripEnabled(False)
        self.lbl_status_conn = QLabel(f"Trạng thái: {self.footer_source} - Đang kết nối")
        self.lbl_status_conn.setStyleSheet("padding-left: 8px; font-weight: bold; color: #334155;")
        self.lbl_status_lstm = QLabel("LSTM (+12s) | Đang chờ")
        self.lbl_status_lstm.setStyleSheet("padding-right: 10px; color: #475569;")
        sbar.addWidget(self.lbl_status_conn, 1)
        sbar.addPermanentWidget(self.lbl_status_lstm)

        name, sid = format_student_lines(self.student_label)
        self.lbl_student.setText(f"{name}\n{sid}" if sid else name)
        self.lbl_update.setText(f"{self.source_label} - Chu kỳ {STEP_SECONDS:g} giây")

    def _refresh_icons(self, force=False):
        dpr = _safe_dpr(self.devicePixelRatioF())
        if not force and abs(dpr - self.last_dpr) <= 0.01:
            return
        self.last_dpr = dpr

        for lbl in (self.lbl_logo, self.lbl_temp_img, self.lbl_hum_img, self.lbl_gas_img, self.lbl_fan_img, self.lbl_charge_img):
            lbl.setScaledContents(False)

        logo_path = LOGO_SVG_PATH if LOGO_SVG_PATH.is_file() else LOGO_PNG_PATH
        logo_pix = load_pixmap_hidpi(logo_path, 74, 74, dpr, crop_alpha=True)
        if logo_pix is not None:
            self.lbl_logo.setPixmap(logo_pix)

        for key, lbl in (("temp", self.lbl_temp_img), ("hum", self.lbl_hum_img), ("gas", self.lbl_gas_img)):
            pix = load_pixmap_hidpi(SENSOR_ICONS[key], 44, 44, dpr)
            if pix is not None:
                lbl.setPixmap(pix)

        self.icon_cache_keys.clear()
        self._apply_device_ui("fan", self.controls["fan"])
        self._apply_device_ui("charging", self.controls["charging"])

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_icons(force=False)

    def _apply_device_ui(self, key, is_on):
        is_on = bool(is_on)
        icon_key = (is_on, round(self.last_dpr * 100))
        lbl_img = self.lbl_fan_img if key == "fan" else self.lbl_charge_img
        if self.icon_cache_keys.get(key) != icon_key:
            pix = load_pixmap_hidpi(DEVICE_ICONS[(key, is_on)], 52, 52, self.last_dpr)
            if pix is not None:
                lbl_img.setPixmap(pix)
                self.icon_cache_keys[key] = icon_key

        if key == "fan":
            if is_on:
                self.grp_fan.setStyleSheet(
                    "QGroupBox#grp_fan { background-color: #F0F9FF; border: 1px solid #7DD3FC; border-radius: 4px; margin-top: 9px; font-size: 12px; color: #0F172A; }"
                    "QGroupBox#grp_fan::title { background-color: #F0F9FF; left: 8px; padding: 0 4px; }"
                )
                self.lbl_fan_state.setText("ĐANG BẬT")
                self.lbl_fan_state.setStyleSheet("color: #0284C7; font-size: 11px; font-weight: bold;")
                self.btn_fan_on.setStyleSheet("background-color: #0284C7; color: #FFFFFF; border: 1px solid #0369A1; border-radius: 4px;")
                self.btn_fan_off.setStyleSheet("background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;")
            else:
                self.grp_fan.setStyleSheet(
                    "QGroupBox#grp_fan { background-color: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 4px; margin-top: 9px; font-size: 12px; color: #1E293B; }"
                    "QGroupBox#grp_fan::title { background-color: #F8FAFC; left: 8px; padding: 0 4px; }"
                )
                self.lbl_fan_state.setText("TẮT")
                self.lbl_fan_state.setStyleSheet("color: #475569; font-size: 11px; font-weight: bold;")
                self.btn_fan_on.setStyleSheet("background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;")
                self.btn_fan_off.setStyleSheet("background-color: #334155; color: #FFFFFF; border: 1px solid #1E293B; border-radius: 4px;")
        else:
            if is_on:
                self.grp_charge.setStyleSheet(
                    "QGroupBox#grp_charge { background-color: #F0FDF4; border: 1px solid #86EFAC; border-radius: 4px; margin-top: 9px; font-size: 12px; color: #0F172A; }"
                    "QGroupBox#grp_charge::title { background-color: #F0FDF4; left: 8px; padding: 0 4px; }"
                )
                self.lbl_charge_state.setText("ĐANG SẠC")
                self.lbl_charge_state.setStyleSheet("color: #16A34A; font-size: 11px; font-weight: bold;")
                self.btn_charge_on.setStyleSheet("background-color: #16A34A; color: #FFFFFF; border: 1px solid #15803D; border-radius: 4px;")
                self.btn_charge_off.setStyleSheet("background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;")
            else:
                self.grp_charge.setStyleSheet(
                    "QGroupBox#grp_charge { background-color: #FEF2F2; border: 1px solid #FCA5A5; border-radius: 4px; margin-top: 9px; font-size: 12px; color: #0F172A; }"
                    "QGroupBox#grp_charge::title { background-color: #FEF2F2; left: 8px; padding: 0 4px; }"
                )
                self.lbl_charge_state.setText("ĐÃ NGẮT")
                self.lbl_charge_state.setStyleSheet("color: #DC2626; font-size: 11px; font-weight: bold;")
                self.btn_charge_on.setStyleSheet("background-color: #FFFFFF; color: #334155; border: 1px solid #94A3B8; border-radius: 4px;")
                self.btn_charge_off.setStyleSheet("background-color: #DC2626; color: #FFFFFF; border: 1px solid #B91C1C; border-radius: 4px;")

    def apply_controls(self, ctrl):
        self.controls = dict(ctrl)
        self._apply_device_ui("fan", self.controls["fan"])
        self._apply_device_ui("charging", self.controls["charging"])

    def toggle_device(self, key, value):
        new_ctrl = {
            "fan": bool(value) if key == "fan" else self.controls["fan"],
            "charging": bool(value) if key == "charging" else self.controls["charging"],
            "updated_by": "dashboard",
            "timestamp": time.time(),
        }
        self.apply_controls(new_ctrl)

        def push_task():
            try:
                if self.use_firebase:
                    saved = firebase_db.send_controls(new_ctrl["fan"], new_ctrl["charging"], "dashboard")
                    try:
                        requests.post(self.controls_url, json=saved, timeout=(0.4, 0.6))
                    except Exception:
                        pass
                else:
                    resp = requests.post(self.controls_url, json=new_ctrl, timeout=(2.0, 3.0))
                    resp.raise_for_status()
                    saved = firebase_db.parse_controls(resp.json().get("controls", new_ctrl))
                self.controls_synced.emit(saved)
            except Exception as exc:
                print("Loi dong bo nut bam:", type(exc).__name__)

        threading.Thread(target=push_task, daemon=True).start()

    def _tick(self):
        if not self.busy:
            self.busy = True
            threading.Thread(target=self._fetch_worker, daemon=True).start()

    def _fetch_reading(self):
        if self.use_firebase:
            raw = firebase_db.get_sensor_data()
            if raw is None:
                raise ValueError("Chua co du lieu tren Firebase")
            reading = parse_sensor_payload(raw)
            if reading["scenario"] == "fault_api":
                raise ConnectionError("Nguon mo phong dang ngat API")
            if reading["timestamp"] > 0 and (time.time() - reading["timestamp"]) > MAX_DATA_AGE_SECONDS:
                raise TimeoutError("Du lieu Firebase da cu")
            return reading

        resp = requests.get(self.api_url, timeout=(2.0, 3.0))
        resp.raise_for_status()
        return parse_sensor_payload(resp.json())

    def _fetch_worker(self):
        try:
            reading = self._fetch_reading()
        except Exception:
            self.gas_history.clear()
            self.pending_pred = None
            live_mae = (sum(self.abs_errors) / len(self.abs_errors)) if self.abs_errors else None
            self.data_ready.emit({
                "rows": list(self.rows),
                "forecast": None,
                "forecast_mae": self.lstm_model.test_mae if self.lstm_model else 0.0,
                "statuses": (
                    classify_scalar(None, LIMITS[0], is_error=True),
                    classify_scalar(None, LIMITS[1], is_error=True),
                    classify_gas(None, None, LIMITS[2], is_error=True),
                ),
                "ml_state": "LSTM (+12s) - Chờ dữ liệu",
                "live_mae": live_mae,
                "error": True,
                "controls": dict(self.controls),
            })
            return

        try:
            if self.use_firebase:
                self.controls = firebase_db.get_controls(timeout=(1.0, 1.5))
            else:
                r = requests.get(self.controls_url, timeout=(1.0, 1.5))
                r.raise_for_status()
                self.controls = firebase_db.parse_controls(r.json())
        except Exception:
            pass

        now = time.time()
        if self.last_stamp is not None and (now - self.last_stamp) > 1.6 * STEP_SECONDS:
            self.gas_history.clear()
            self.pending_pred = None
            self.rows.append((self.last_stamp + STEP_SECONDS, math.nan, math.nan, math.nan))
        self.last_stamp = now

        self.rows.append((now, reading["temperature"], reading["humidity"], reading["gas"]))
        self.gas_history.append(reading["gas"])

        forecast = None
        if self.lstm_model is None:
            ml_state = self.model_error or "LSTM chưa có mô hình"
        else:
            try:
                forecast = self.lstm_model.predict(self.gas_history)
                if forecast is None:
                    ml_state = f"LSTM: Thu thập {len(self.gas_history)}/{self.lstm_model.window} mẫu"
                else:
                    ml_state = "LSTM (+12s)"
            except Exception:
                ml_state = "LSTM lỗi suy luận"

        if self.pending_pred is not None:
            self.abs_errors.append(abs(self.pending_pred - reading["gas"]))
        self.pending_pred = forecast[0] if forecast else None
        live_mae = (sum(self.abs_errors) / len(self.abs_errors)) if self.abs_errors else None

        statuses = (
            classify_scalar(reading["temperature"], LIMITS[0]),
            classify_scalar(reading["humidity"], LIMITS[1]),
            classify_gas(reading["gas"], forecast, LIMITS[2]),
        )
        level = max(statuses, key=lambda st: LEVEL_RANK.get(st["level"], 0))["level"]
        if self.csv_writer is not None:
            iso = datetime.fromtimestamp(now).isoformat(timespec="seconds")
            self.csv_writer.writerow((
                iso,
                f"{reading['temperature']:.2f}",
                f"{reading['humidity']:.2f}",
                f"{reading['gas']:.2f}",
                f"{forecast[0]:.2f}" if forecast else "",
                f"{max(forecast):.2f}" if forecast else "",
                level,
            ))
            self.csv_file.flush()

        self.data_ready.emit({
            "rows": list(self.rows),
            "forecast": forecast,
            "forecast_mae": self.lstm_model.test_mae if self.lstm_model else 0.0,
            "statuses": statuses,
            "ml_state": ml_state,
            "live_mae": live_mae,
            "error": False,
            "controls": dict(self.controls),
        })

    # Cap nhat LCD, trang thai va 3 do thi tren luong giao dien chinh
    def update_ui(self, snap):
        self.busy = False
        rows = snap["rows"]
        clock_text = format_clock(rows[-1][0]) if rows else "--:--:--"
        self.lbl_update.setText(f"{self.source_label} - Chu kỳ {STEP_SECONDS:g} giây - Cập nhật {clock_text}")

        for idx in range(3):
            st = snap["statuses"][idx]
            color = status_color(st["level"])
            val = None
            if rows and not snap["error"]:
                raw_v = rows[-1][idx + 1]
                if math.isfinite(raw_v):
                    val = raw_v

            lcd = self.lcds[idx]
            if val is None:
                lcd.display("----")
            elif idx == 2:
                lcd.display(f"{val:.0f}")
            else:
                lcd.display(f"{val:.1f}")
            lcd_color = color if st["level"] != "normal" else "#0F172A"
            lcd.setStyleSheet(
                f"QLCDNumber {{ background-color: #FFFFFF; border: 1px solid #B8C4CE; color: {lcd_color}; }}"
            )

            self.state_labels[idx].setText(st["label"])
            self.state_labels[idx].setStyleSheet(f"color: {color}; font-size: 11.5px; font-weight: bold;")
            self.charts[idx].update_chart(rows, snap["forecast"] if idx == 2 else None, snap["forecast_mae"])

        detail = snap["statuses"][2]["detail"]
        self.lbl_gas_detail.setText(detail)
        self.lbl_gas_detail.setVisible(bool(detail))
        self.apply_controls(snap["controls"])

        if snap["error"]:
            self.lbl_status_conn.setText(f"Trạng thái: {self.footer_source} - Mất kết nối")
            self.lbl_status_conn.setStyleSheet(f"padding-left: 8px; font-weight: bold; color: {RED};")
        else:
            self.lbl_status_conn.setText(f"Trạng thái: {self.footer_source} - Đã kết nối")
            self.lbl_status_conn.setStyleSheet(f"padding-left: 8px; font-weight: bold; color: {GREEN};")

        ml_text = snap["ml_state"]
        if snap["live_mae"] is not None and not snap["error"]:
            ml_text = f"{ml_text} | MAE: {snap['live_mae']:.1f} ppm"
        self.lbl_status_lstm.setText(ml_text)
        self.lbl_status_lstm.setStyleSheet(
            f"padding-right: 10px; color: {RED if 'lỗi' in snap['ml_state'].lower() else '#475569'};"
        )

    def closeEvent(self, event):
        if self.timer is not None:
            self.timer.stop()
        if self.csv_file is not None and not self.csv_file.closed:
            self.csv_file.close()
        if self.server_info is not None:
            sensor_api.stop_server(self.server_info)
        super().closeEvent(event)


if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    server_info = sensor_api.start_server(port=8000)
    print("Mo trang mo phong tai: http://127.0.0.1:8000/sim")
    webbrowser.open("http://127.0.0.1:8000/sim")

    app = QApplication(sys.argv)
    app.setFont(QFont(FONT_FAMILY, 10))
    win = DashboardWindow(server_info=server_info)
    win.showMaximized()
    sys.exit(app.exec_())
