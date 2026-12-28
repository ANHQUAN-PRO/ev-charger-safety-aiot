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

# Tro Qt plugins de tranh loi duong dan co dau Unicode
_qt = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
if _qt.is_dir():
    os.environ.setdefault("QT_PLUGIN_PATH", str(_qt))
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(_qt / "platforms"))

from PyQt5 import uic
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow, QSizePolicy, QVBoxLayout

import sensor_api

matplotlib.rcParams["text.antialiased"] = True
matplotlib.rcParams["path.simplify"] = False

BASE = Path(__file__).resolve().parent
ASSETS = BASE / "assets"
LIMITS = (45.0, 80.0, 400.0)
COLORS = ("#EB6B27", "#2479DE", "#009381")
GREEN, AMBER, RED, MUTED, PURPLE = "#15803D", "#B45309", "#DC2626", "#526981", "#7852CA"
POINTS, WINDOW, HORIZON, STEP_S = 60, 12, 6, 2.0
API_URL = "http://127.0.0.1:8000/sensors"
CTRL_URL = "http://127.0.0.1:8000/controls"
FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
_CACHE = {}

# Doc .env va lay cau hinh Firebase
def read_env():
    f = BASE / ".env"
    if f.is_file():
        for ln in f.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    url = (os.getenv("FIREBASE_URL") or os.getenv("FIREBASE_DB_URL") or "").strip().rstrip("/")
    for suf in ("/ev_charger/sensors.json", "/ev_charger/controls.json", ".json"):
        if url.endswith(suf):
            url = url[:-len(suf)].rstrip("/")
    tok = os.getenv("FIREBASE_ID_TOKEN", "").strip()
    use_fb = bool(url) and os.getenv("DATA_SOURCE", "auto").strip().lower() != "local"
    return url, tok, use_fb

FB_URL, FB_TOKEN, USE_FB = read_env()
FB_AUTH = {"auth": FB_TOKEN} if FB_TOKEN else {}

def fb_get(node, timeout=3):
    r = requests.get(FB_URL + node, params=FB_AUTH, timeout=timeout)
    r.raise_for_status()
    return r.json()

def fb_put(node, data, timeout=3):
    requests.put(FB_URL + node, params=FB_AUTH, json=data, timeout=timeout).raise_for_status()

def load_icon(path, w, h, dpr=1.0, crop=False):
    dpr = max(1.0, min(4.0, float(dpr or 1.0)))
    key = (str(path), w, h, round(dpr * 100), crop)
    if key in _CACHE:
        return _CACHE[key]
    if not path.is_file():
        return None
    with Image.open(io.BytesIO(path.read_bytes())) as im:
        im = im.convert("RGBA")
        if crop and im.getbbox():
            im = im.crop(im.getbbox())
            pw = max(1, round(h * im.width / im.height * dpr))
            ph = max(1, round(h * dpr))
        else:
            pw, ph = max(1, round(w * dpr)), max(1, round(h * dpr))
        im = im.resize((pw, ph), Image.Resampling.LANCZOS)
    qimg = QImage(im.tobytes("raw", "RGBA"), pw, ph, pw * 4, QImage.Format_RGBA8888).copy()
    pix = QPixmap.fromImage(qimg)
    pix.setDevicePixelRatio(dpr)
    _CACHE[key] = pix
    return pix

def classify(idx, val, fc=None, err=False):
    if err:
        return "error", "Mất dữ liệu", ""
    if val is None or not math.isfinite(val):
        return "waiting", "Đang chờ", ""
    if val >= LIMITS[idx]:
        return "warning", "Cảnh báo", ""
    if idx == 2 and fc:
        for i, p in enumerate(fc, 1):
            if p >= LIMITS[2]:
                return "early_warning", "Cảnh báo sớm", f"Dự báo vượt ngưỡng ~{int(round(i * STEP_S))} s"
    return "normal", "Bình thường", ""

class DashboardWindow(QMainWindow):
    data_ready = pyqtSignal(dict)
    ctrl_ready = pyqtSignal(dict)

    def __init__(self, server_info=None, start_workers=True):
        super().__init__()
        self.server_info = server_info
        self.src = "Firebase Realtime DB" if USE_FB else "API cục bộ"
        self.src_short = "Firebase" if USE_FB else "API cục bộ"
        self.rows = deque(maxlen=POINTS)
        self.gas_hist = deque(maxlen=WINDOW)
        self.abs_err = deque(maxlen=POINTS)
        self.last_pred = self.last_ts = self.last_snap = None
        self.busy = False
        self.controls = {"fan": False, "charging": True}
        self.icon_keys = {}
        self.dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))

        # Nap giao dien tu ui/dashboard.ui (Qt Designer)
        sys.modules.setdefault("resources_rc", types.ModuleType("resources_rc"))
        uic.loadUi(str(BASE / "ui" / "dashboard.ui"), self)

        # Nap mo hinh LSTM da train san
        self.lstm = None
        self.win_len, self.offset, self.scale, self.test_mae = WINDOW, 0.0, 1.0, 0.0
        try:
            m = json.loads((BASE / "models" / "gas_lstm_metadata.json").read_text(encoding="utf-8"))
            self.win_len = int(m["window"])
            self.offset, self.scale = float(m["offset"]), float(m["scale"])
            self.test_mae = float(m.get("test_mae_ppm", 0.0))
            self.lstm = torch.export.load(io.BytesIO((BASE / "models" / "gas_lstm_forecast.pt").read_bytes())).module()
            print("Da nap mo hinh LSTM thanh cong")
        except Exception as e:
            print("Khong nap duoc LSTM:", e)

        self.csv_file = self.csv_writer = None
        if start_workers:
            d = BASE / "logs"
            d.mkdir(exist_ok=True)
            self.csv_file = (d / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv").open("w", encoding="utf-8", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(("time", "temp", "hum", "gas", "pred_1", "pred_max", "status"))

        self._setup_ui()
        self._refresh_icons(True)
        self.apply_controls(self.controls)
        self.data_ready.connect(self.update_ui)
        self.ctrl_ready.connect(self.apply_controls)

        self.timer = None
        if start_workers:
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._tick)
            self.timer.start(2000)
            QTimer.singleShot(150, self._tick)

    def _setup_ui(self):
        self.s_imgs = {"temp": self.lbl_temp_img, "hum": self.lbl_hum_img, "gas": self.lbl_gas_img}
        self.lcds = (self.lcd_temp, self.lcd_hum, self.lcd_gas)
        self.st_lbls = (self.lbl_temp_state, self.lbl_hum_state, self.lbl_gas_state)
        self.lbl_gas_detail.setVisible(False)
        for btn, key, val in (
            (self.btn_fan_on, "fan", True),
            (self.btn_fan_off, "fan", False),
            (self.btn_charge_on, "charging", True),
            (self.btn_charge_off, "charging", False),
        ):
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key, v=val: self.toggle_device(k, v))

        self.figs, self.axes, self.canvases = [], [], []
        for i, host in enumerate((self.chart_temp, self.chart_hum, self.chart_gas)):
            lay = host.layout() or QVBoxLayout(host)
            lay.setContentsMargins(2, 2, 2, 2)
            fig = Figure(figsize=(6.4, 1.9), dpi=100, facecolor="#FFF")
            cv = FigureCanvasQTAgg(fig)
            cv.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            lay.addWidget(cv)
            self.figs.append(fig)
            self.axes.append(fig.add_subplot(111))
            self.canvases.append(cv)
            self.draw_chart(i, [], None)

        sbar = self.statusBar()
        sbar.setSizeGripEnabled(False)
        self.lbl_conn = QLabel(f"Trạng thái: {self.src_short} - Đang kết nối")
        self.lbl_conn.setStyleSheet("padding-left:8px;font-weight:bold;color:#334155")
        self.lbl_lstm = QLabel("LSTM (+12s) | Đang chờ")
        self.lbl_lstm.setStyleSheet("padding-right:10px;color:#475569")
        sbar.addWidget(self.lbl_conn, 1)
        sbar.addPermanentWidget(self.lbl_lstm)

        raw = os.getenv("STUDENT_LABEL", "Võ Anh Quân - 24119180").strip()
        if " - " in raw:
            nm, sid = raw.split(" - ", 1)
            raw = f"{nm.strip().upper()}\nMSSV: {sid.strip().removeprefix('MSSV:').strip()}"
        self.lbl_student.setText(raw)
        self.lbl_update.setText(f"{self.src} - Chu kỳ 2 giây")

    def _refresh_icons(self, force=False):
        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        if not force and abs(dpr - self.dpr) <= 0.01:
            return
        self.dpr = dpr
        for lbl in (self.lbl_logo, *self.s_imgs.values(), self.lbl_fan_img, self.lbl_charge_img):
            lbl.setScaledContents(False)
        if p := load_icon(ASSETS / "logo_hcmute.png", 74, 74, dpr, crop=True):
            self.lbl_logo.setPixmap(p)
        for k, lbl in self.s_imgs.items():
            if p := load_icon(ASSETS / "sensors" / f"{k}_icon.png", 44, 44, dpr):
                lbl.setPixmap(p)
        self.icon_keys.clear()
        self.apply_controls(self.controls)

    def showEvent(self, e):
        super().showEvent(e)
        self._refresh_icons(False)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.last_snap:
            for i in range(3):
                self.draw_chart(i, self.last_snap["rows"], self.last_snap["fc"] if i == 2 else None)

    def _style_device(self, key, on):
        if key == "fan":
            grp, img, st, b_on, b_off = self.grp_fan, self.lbl_fan_img, self.lbl_fan_state, self.btn_fan_on, self.btn_fan_off
            fn = "fan_on.png" if on else "fan_off.png"
            bg, bd, fg, txt = ("#F0F9FF", "#7DD3FC", "#0284C7", "ĐANG BẬT") if on else ("#F8FAFC", "#CBD5E1", "#475569", "TẮT")
            c_on, c_off = "#0284C7", "#334155"
        else:
            grp, img, st, b_on, b_off = self.grp_charge, self.lbl_charge_img, self.lbl_charge_state, self.btn_charge_on, self.btn_charge_off
            fn = "charger_on.png" if on else "charger_off.png"
            bg, bd, fg, txt = ("#F0FDF4", "#86EFAC", "#16A34A", "ĐANG SẠC") if on else ("#FEF2F2", "#FCA5A5", "#DC2626", "ĐÃ NGẮT")
            c_on, c_off = "#16A34A", "#DC2626"
        ck = (on, round(self.dpr * 100))
        if self.icon_keys.get(key) != ck and (p := load_icon(ASSETS / "devices" / fn, 52, 52, self.dpr)):
            img.setPixmap(p)
            self.icon_keys[key] = ck
        name = grp.objectName()
        grp.setStyleSheet(f"QGroupBox#{name}{{background:{bg};border:1px solid {bd};border-radius:4px;margin-top:9px;font-size:12px}}QGroupBox#{name}::title{{background:{bg};left:8px;padding:0 4px}}")
        st.setText(txt)
        st.setStyleSheet(f"color:{fg};font-size:11px;font-weight:bold")
        b_on.setStyleSheet(f"background:{c_on if on else '#FFF'};color:{'#FFF' if on else '#334155'};border:1px solid {c_on if on else '#94A3B8'};border-radius:4px")
        b_off.setStyleSheet(f"background:{'#FFF' if on else c_off};color:{'#334155' if on else '#FFF'};border:1px solid {'#94A3B8' if on else c_off};border-radius:4px")

    def apply_controls(self, ctrl):
        self.controls = {"fan": bool(ctrl.get("fan")), "charging": bool(ctrl.get("charging", True))}
        self._style_device("fan", self.controls["fan"])
        self._style_device("charging", self.controls["charging"])

    def toggle_device(self, key, val):
        ctrl = {**self.controls, key: bool(val), "updated_by": "dashboard", "timestamp": round(time.time(), 3)}
        self.apply_controls(ctrl)
        def push():
            try:
                if USE_FB:
                    fb_put("/ev_charger/controls.json", ctrl)
                    try:
                        requests.post(CTRL_URL, json=ctrl, timeout=0.6)
                    except Exception:
                        pass
                else:
                    requests.post(CTRL_URL, json=ctrl, timeout=2.5).raise_for_status()
                self.ctrl_ready.emit(ctrl)
            except Exception:
                pass
        threading.Thread(target=push, daemon=True).start()

    # Du bao 6 buoc (+12 s) nong do khi thoat
    def predict_gas(self, history=None):
        seq = list(self.gas_hist if history is None else history)
        if not self.lstm or len(seq) < self.win_len:
            return None
        x = ((np.asarray(seq[-self.win_len:], dtype=np.float32) - self.offset) / self.scale).reshape(1, self.win_len, 1)
        with torch.inference_mode():
            y = self.lstm(torch.from_numpy(x)).squeeze(0).cpu().numpy()
        return [max(0.0, float(v) * self.scale + self.offset) for v in y]

    def draw_chart(self, idx, rows, fc):
        fig, ax, cv = self.figs[idx], self.axes[idx], self.canvases[idx]
        w = max(cv.width(), 320)
        fig.subplots_adjust(left=min(0.118, max(0.068, 46.0 / w)), right=min(0.952, max(0.908, 1.0 - 40.0 / w)), top=0.90, bottom=0.22)
        ax.clear()
        ax.set_facecolor("#FFF")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=8.5, colors=MUTED)
        ax.grid(axis="y", color="#E2E8F0", lw=0.7)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.4g}"))
        if not rows:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "Đang chờ dữ liệu...", transform=ax.transAxes, color=MUTED, ha="center", va="center", fontfamily=FONT, fontsize=9.5)
            return cv.draw_idle()
        ts = [r[0] for r in rows]
        vals = [r[idx + 1] for r in rows]
        start = ts[-1] - STEP_S * (POINTS - 1)
        end = ts[-1] + (HORIZON * STEP_S if idx == 2 else STEP_S)
        nt = 4 if w < 640 else 5
        ax.set_xticks([start + k * (end - start) / (nt - 1) for k in range(nt)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: datetime.fromtimestamp(t).strftime("%H:%M:%S")))
        ax.set_xlim(start - 1.5, end + 1.5)
        all_v = [v for v in vals if math.isfinite(v)] + [LIMITS[idx]]
        if idx == 2 and fc and math.isfinite(vals[-1]):
            ft = [ts[-1] + k * STEP_S for k in range(len(fc) + 1)]
            fv = [vals[-1]] + list(fc)
            lo = [max(0.0, v - self.test_mae) for v in fv]
            hi = [v + self.test_mae for v in fv]
            all_v += lo + hi
            ax.fill_between(ft, lo, hi, color=PURPLE, alpha=0.14, lw=0)
            ax.plot(ft, fv, lw=1.7, color=PURPLE, ls=(0, (4, 3)), marker=".", markevery=list(range(1, len(fv))), ms=5)
        lo_y, hi_y = min(all_v), max(all_v)
        pad = max((hi_y - lo_y) * 0.14, (0.8, 1.5, 14.0)[idx])
        bot = max(0.0, lo_y - pad) if idx in (1, 2) else lo_y - pad
        ax.set_ylim(bot, hi_y + pad)
        ax.axhline(LIMITS[idx], color=RED, ls=(0, (2, 3)), lw=1.0, alpha=0.72)
        ax.fill_between(ts, vals, bot, color=COLORS[idx], alpha=0.09, lw=0)
        ax.plot(ts, vals, lw=1.75, color=COLORS[idx], marker="o", markevery=[-1], ms=5.2, mec="#FFF", mew=1.0)
        cv.draw_idle()

    def _tick(self):
        if not self.busy:
            self.busy = True
            threading.Thread(target=self._fetch_loop, daemon=True).start()

    def _fetch_loop(self):
        try:
            d = fb_get("/ev_charger/sensors.json") if USE_FB else requests.get(API_URL, timeout=3).json()
            if not isinstance(d, dict) or d.get("scenario") == "fault_api":
                raise ConnectionError()
            if USE_FB and float(d.get("timestamp") or 0) > 0 and time.time() - float(d["timestamp"]) > 12:
                raise TimeoutError()
            t, h, g = float(d["temperature"]), float(d["humidity"]), float(d["gas"])
            if not all(math.isfinite(x) for x in (t, h, g)) or not (0 <= h <= 100) or g < 0:
                raise ValueError()
        except Exception:
            self.gas_hist.clear()
            self.last_pred = None
            mae = sum(self.abs_err) / len(self.abs_err) if self.abs_err else None
            self.data_ready.emit({"rows": list(self.rows), "fc": None, "mae": mae, "ml": "LSTM (+12s) - Chờ dữ liệu",
                                  "st": tuple(classify(i, None, err=True) for i in range(3)), "err": True, "ctrl": self.controls})
            return
        try:
            c = fb_get("/ev_charger/controls.json", 1.5) if USE_FB else requests.get(CTRL_URL, timeout=1.5).json()
            if isinstance(c, dict):
                self.controls = {"fan": bool(c.get("fan")), "charging": bool(c.get("charging", True))}
        except Exception:
            pass
        now = time.time()
        if self.last_ts and now - self.last_ts > 1.6 * STEP_S:
            self.gas_hist.clear()
            self.last_pred = None
            self.rows.append((self.last_ts + STEP_S, math.nan, math.nan, math.nan))
        self.last_ts = now
        self.rows.append((now, t, h, g))
        self.gas_hist.append(g)
        fc = self.predict_gas() if self.lstm else None
        ml = "LSTM lỗi mô hình" if not self.lstm else (f"LSTM: Thu thập {len(self.gas_hist)}/{self.win_len} mẫu" if fc is None else "LSTM (+12s)")
        if self.last_pred is not None:
            self.abs_err.append(abs(self.last_pred - g))
        self.last_pred = fc[0] if fc else None
        mae = sum(self.abs_err) / len(self.abs_err) if self.abs_err else None
        st = (classify(0, t), classify(1, h), classify(2, g, fc))
        if self.csv_writer:
            lv = "warning" if any(s[0] == "warning" for s in st) else ("early_warning" if st[2][0] == "early_warning" else "normal")
            self.csv_writer.writerow((f"{datetime.fromtimestamp(now):%Y-%m-%dT%H:%M:%S}", f"{t:.2f}", f"{h:.2f}", f"{g:.2f}", f"{fc[0]:.2f}" if fc else "", f"{max(fc):.2f}" if fc else "", lv))
            self.csv_file.flush()
        self.data_ready.emit({"rows": list(self.rows), "fc": fc, "mae": mae, "ml": ml, "st": st, "err": False, "ctrl": self.controls})

    def update_ui(self, snap):
        self.busy = False
        self.last_snap = snap
        rows = snap["rows"]
        clk = datetime.fromtimestamp(rows[-1][0]).strftime("%H:%M:%S") if rows else "--:--:--"
        self.lbl_update.setText(f"{self.src} - Chu kỳ 2 giây - Cập nhật {clk}")
        for i in range(3):
            lvl, lbl, _ = snap["st"][i]
            col = RED if lvl in ("warning", "error") else (AMBER if lvl == "early_warning" else (GREEN if lvl == "normal" else MUTED))
            v = rows[-1][i + 1] if (rows and not snap["err"] and math.isfinite(rows[-1][i + 1])) else None
            self.lcds[i].display("----" if v is None else (f"{v:.0f}" if i == 2 else f"{v:.1f}"))
            self.lcds[i].setStyleSheet(f"QLCDNumber{{background:#FFF;border:1px solid #B8C4CE;color:{col if lvl != 'normal' else '#0F172A'}}}")
            self.st_lbls[i].setText(lbl)
            self.st_lbls[i].setStyleSheet(f"color:{col};font-size:11.5px;font-weight:bold")
            self.draw_chart(i, rows, snap["fc"] if i == 2 else None)
        det = snap["st"][2][2]
        self.lbl_gas_detail.setText(det)
        self.lbl_gas_detail.setVisible(bool(det))
        self.apply_controls(snap["ctrl"])
        self.lbl_conn.setText(f"Trạng thái: {self.src_short} - {'Mất kết nối' if snap['err'] else 'Đã kết nối'}")
        self.lbl_conn.setStyleSheet(f"padding-left:8px;font-weight:bold;color:{RED if snap['err'] else GREEN}")
        self.lbl_lstm.setText(f"{snap['ml']} | MAE: {snap['mae']:.1f} ppm" if (snap["mae"] is not None and not snap["err"]) else snap["ml"])

    def closeEvent(self, e):
        if self.timer:
            self.timer.stop()
        if self.csv_file and not self.csv_file.closed:
            self.csv_file.close()
        if self.server_info:
            sensor_api.stop_server(self.server_info)
        super().closeEvent(e)

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    srv = sensor_api.start_server(8000, FB_URL if USE_FB else "", FB_TOKEN)
    print("Mo trang mo phong tai: http://127.0.0.1:8000/sim")
    webbrowser.open("http://127.0.0.1:8000/sim")
    app = QApplication(sys.argv)
    app.setFont(QFont(FONT, 10))
    win = DashboardWindow(server_info=srv)
    win.showMaximized()
    sys.exit(app.exec_())
