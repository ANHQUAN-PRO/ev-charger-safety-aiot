import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import firebase_db

VALID_MODES = ("normal", "pre_fault", "spike", "fault_api")
MAX_BODY_BYTES = 16 * 1024
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_EXTERNAL_TTL = 10.0
FIREBASE_SYNC_SECONDS = 2.0

MODE_LABELS = {
    "normal": "Bình thường",
    "pre_fault": "Tiền sự cố",
    "spike": "Đột biến",
    "fault_api": "Ngắt API",
}

SIM_PAGE_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Mô phỏng tủ sạc xe điện</title>
  <style>
    :root {
      --bg: #f3f5f8;
      --card: #ffffff;
      --ink: #162a3e;
      --muted: #5c7085;
      --border: #dfe6ee;
      --green: #0a7f5a;
      --green-bg: #e7f6f0;
      --amber: #b45309;
      --amber-bg: #fef3c7;
      --red: #c43445;
      --red-bg: #fdecef;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
      background: var(--bg);
      color: var(--ink);
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    }
    .panel {
      width: 100%;
      max-width: 540px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      box-shadow: 0 8px 24px rgba(16, 44, 70, 0.06);
    }
    .head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }
    .head-text { min-width: 0; }
    h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .sub {
      margin: 4px 0 0;
      font-size: 13px;
      color: #64748b;
      line-height: 1.4;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: var(--green-bg);
      color: var(--green);
      white-space: nowrap;
    }
    .badge .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
    }
    .badge.down {
      background: var(--red-bg);
      color: var(--red);
    }
    .modes {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-bottom: 10px;
    }
    .mode-desc {
      margin: 0 0 14px;
      padding: 8px 11px;
      border-radius: 8px;
      background: #f8fafc;
      color: #475569;
      font-size: 13px;
      line-height: 1.45;
      min-height: 36px;
    }
    @media (max-width: 480px) {
      .modes { grid-template-columns: repeat(2, 1fr); }
    }
    button.mode-btn {
      appearance: none;
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--ink);
      border-radius: 9px;
      padding: 10px 8px;
      font: inherit;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    }
    button.mode-btn:hover { background: #eef3f8; }
    button.mode-btn.active[data-mode="normal"] {
      background: var(--green);
      border-color: var(--green);
      color: #fff;
    }
    button.mode-btn.active[data-mode="pre_fault"] {
      background: var(--amber);
      border-color: var(--amber);
      color: #fff;
    }
    button.mode-btn.active[data-mode="spike"],
    button.mode-btn.active[data-mode="fault_api"] {
      background: var(--red);
      border-color: var(--red);
      color: #fff;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }
    .metric {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      text-align: center;
    }
    .metric label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .metric strong {
      display: block;
      font-size: 22px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
    }
    .metric strong.err-val { color: var(--red); }
    .msg {
      margin: 10px 0 0;
      font-size: 12px;
      color: var(--red);
      text-align: center;
    }
    .msg:empty { display: none; }
    .sync-bar {
      margin-top: 12px;
      padding: 8px 11px;
      border-radius: 8px;
      background: #f8fafc;
      border: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 12px;
      color: #475569;
    }
    .sync-bar .fb-ok { color: var(--green); font-weight: 600; }
    .sync-bar .fb-err { color: var(--red); font-weight: 600; }
    .sync-bar .ctrl-on { color: #0284c7; font-weight: 600; }
    .sync-bar .ctrl-ok { color: var(--green); font-weight: 600; }
    .sync-bar .ctrl-cut { color: var(--red); font-weight: 600; }
    .fb-feedback {
      width: 100%;
      padding-top: 5px;
      border-top: 1px dashed #dce4ed;
      color: #475569;
      font-size: 12px;
    }
    .guide {
      margin-top: 16px;
      padding-top: 12px;
      border-top: 1px solid #e2e8f0;
    }
    .guide h2 {
      margin: 0 0 6px;
      font-size: 12.5px;
      font-weight: 600;
      color: #475569;
    }
    .guide ol {
      margin: 0;
      padding-left: 18px;
      font-size: 12.5px;
      color: #64748b;
      line-height: 1.55;
    }
    .guide li + li { margin-top: 2px; }
  </style>
</head>
<body>
  <main class="panel">
    <div class="head">
      <div class="head-text">
        <h1>Mô phỏng tủ sạc xe điện</h1>
        <p class="sub">Tạo dữ liệu cảm biến giả lập và gửi qua API về phần mềm giám sát.</p>
      </div>
      <span id="api-badge" class="badge"><span class="dot"></span><span id="api-label">API 200</span></span>
    </div>

    <div class="modes" role="group" aria-label="Chọn kịch bản mô phỏng">
      <button class="mode-btn" data-mode="normal" type="button">Bình thường</button>
      <button class="mode-btn" data-mode="pre_fault" type="button">Tiền sự cố</button>
      <button class="mode-btn" data-mode="spike" type="button">Đột biến</button>
      <button class="mode-btn" data-mode="fault_api" type="button">Ngắt API</button>
    </div>

    <p id="mode-desc" class="mode-desc">Bình thường: nhiệt độ, độ ẩm và khí thoát giữ ở mức an toàn.</p>

    <div class="metrics">
      <div class="metric">
        <label>Nhiệt độ (°C)</label>
        <strong id="val-temp">—</strong>
      </div>
      <div class="metric">
        <label>Độ ẩm (%)</label>
        <strong id="val-hum">—</strong>
      </div>
      <div class="metric">
        <label>Khí thoát (ppm)</label>
        <strong id="val-gas">—</strong>
      </div>
    </div>

    <div class="sync-bar">
      <span id="fb-status">Chế độ cục bộ</span>
      <span id="ctrl-status">Quạt hút: TẮT | Sạc điện: ĐANG SẠC</span>
      <span id="feedback-status" class="fb-feedback">Phản hồi: Không</span>
    </div>

    <div class="guide">
      <h2>Cách thử nhanh</h2>
      <ol>
        <li>Chờ khoảng 24 giây ở chế độ Bình thường để phần mềm gom đủ dữ liệu chạy dự báo LSTM.</li>
        <li>Bấm Tiền sự cố để xem đường dự báo tím vượt ngưỡng và bật cảnh báo sớm.</li>
        <li>Thử Đột biến hoặc Ngắt API để kiểm tra báo động đỏ và trạng thái mất kết nối.</li>
      </ol>
    </div>

    <p id="msg" class="msg" role="status" aria-live="polite"></p>
  </main>

  <script>
    const MODE_DESCRIPTIONS = {
      normal: "Bình thường: nhiệt độ, độ ẩm và khí thoát giữ ở mức an toàn.",
      pre_fault: "Tiền sự cố: nhiệt độ và khí thoát tăng dần để kiểm tra cảnh báo sớm của mô hình LSTM trước ngưỡng 400 ppm.",
      spike: "Đột biến: nhiệt độ và khí thoát tăng vọt vượt ngưỡng để kiểm tra cảnh báo đỏ.",
      fault_api: "Ngắt API: tạm dừng trả dữ liệu (HTTP 503) để kiểm tra phần mềm báo mất kết nối."
    };

    function renderStatus(data) {
      const mode = data.mode || "normal";
      const code = Number(data.sensors_http_status || 200);
      const isDown = mode === "fault_api" || code >= 400;

      const badge = document.getElementById("api-badge");
      badge.classList.toggle("down", isDown);
      document.getElementById("api-label").textContent = "API " + code;

      document.getElementById("mode-desc").textContent =
        MODE_DESCRIPTIONS[mode] || MODE_DESCRIPTIONS.normal;

      document.querySelectorAll("button.mode-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.mode === mode);
      });

      const elTemp = document.getElementById("val-temp");
      const elHum = document.getElementById("val-hum");
      const elGas = document.getElementById("val-gas");
      const r = data.last_reading;

      if (r && !isDown) {
        elTemp.textContent = Number(r.temperature).toFixed(1);
        elHum.textContent = Number(r.humidity).toFixed(1);
        elGas.textContent = Math.round(Number(r.gas));
        elTemp.classList.remove("err-val");
        elHum.classList.remove("err-val");
        elGas.classList.remove("err-val");
      } else {
        elTemp.textContent = "—";
        elHum.textContent = "—";
        elGas.textContent = "—";
        elTemp.classList.add("err-val");
        elHum.classList.add("err-val");
        elGas.classList.add("err-val");
      }

      const fbEl = document.getElementById("fb-status");
      if (data.firebase_enabled) {
        if (data.firebase_synced) {
          fbEl.textContent = "Firebase: Đã đồng bộ";
          fbEl.className = "fb-ok";
        } else {
          fbEl.textContent = "Firebase: " + (data.firebase_status || "Mất đồng bộ");
          fbEl.className = "fb-err";
        }
      } else {
        fbEl.textContent = "Chế độ cục bộ";
        fbEl.className = "";
      }

      const ctrl = data.controls || {};
      const fanOn = Boolean(ctrl.fan);
      const isCharging = typeof ctrl.charging === "boolean"
        ? ctrl.charging
        : !Boolean(ctrl.charger_cutoff);
      const fanTxt = fanOn ? "BẬT" : "TẮT";
      const chargeTxt = isCharging ? "ĐANG SẠC" : "ĐÃ NGẮT";
      const ctrlEl = document.getElementById("ctrl-status");
      ctrlEl.textContent = "Quạt hút: " + fanTxt + " | Sạc điện: " + chargeTxt;
      ctrlEl.className = !isCharging ? "ctrl-cut" : (fanOn ? "ctrl-on" : "ctrl-ok");

      const fbLine = document.getElementById("feedback-status");
      if (fbLine) {
        fbLine.textContent = "Phản hồi: " + (data.feedback_status || "Không");
      }
    }

    async function refreshStatus() {
      try {
        const res = await fetch("/sim/status", { cache: "no-store" });
        if (!res.ok) throw new Error("HTTP " + res.status);
        renderStatus(await res.json());
      } catch (err) {
        document.getElementById("msg").textContent = "Mất kết nối API: " + err.message;
      }
    }

    async function setMode(mode) {
      const msg = document.getElementById("msg");
      msg.textContent = "";
      try {
        const res = await fetch("/sim/mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode })
        });
        const body = await res.json();
        if (!res.ok) throw new Error(body.error || ("HTTP " + res.status));
        await refreshStatus();
      } catch (err) {
        msg.textContent = "Không đổi được chế độ: " + err.message;
      }
    }

    document.querySelectorAll("button.mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });
    refreshStatus();
    setInterval(refreshStatus, 2000);
  </script>
</body>
</html>
"""


def _clamp(value, low, high):
    return max(low, min(high, value))


# Kiem tra JSON gui vao POST /sensors
def validate_sensor_json(data):
    if not isinstance(data, dict):
        raise ValueError("Du lieu phai la JSON object")
    required = ("temperature", "humidity", "gas")
    for key in required:
        if key not in data or data[key] is None:
            raise ValueError(f"Thieu truong {key}")
    raw = [data[k] for k in required]
    if any(isinstance(v, bool) for v in raw):
        raise ValueError("Gia tri cam bien phai la so")
    temp, hum, gas = (float(v) for v in raw)
    if not all(math.isfinite(v) for v in (temp, hum, gas)):
        raise ValueError("Gia tri cam bien phai huu han")
    if not 0.0 <= hum <= 100.0:
        raise ValueError("Do am phai nam trong khoang [0, 100]")
    if gas < 0.0:
        raise ValueError("Nong do khi khong duoc am")
    return temp, hum, gas


# Mo ta ngan trang thai phan hoi vong kin cua quat va sac dien
def describe_feedback(controls):
    fan = bool(controls.get("fan", False))
    charging = bool(controls.get("charging", True))
    if fan and not charging:
        return "Ngắt sạc + Hút khí"
    if fan and charging:
        return "Đang hút khí xả nền"
    if not fan and not charging:
        return "Đã ngắt sạc (hạ chậm)"
    return "Không"


# Luu kich ban mo phong, trang thai dieu khien va tinh phan hoi vong kin
class SimulatorState:
    def __init__(self, external_ttl=DEFAULT_EXTERNAL_TTL, seed=None):
        self._lock = threading.Lock()
        self._rng = random.Random(seed)
        self._external_ttl = external_ttl
        self._mode = "normal"
        self._pre_fault_step = 0
        self._normal_state = [31.2, 58.5, 208.0]
        self._sim_temp = 31.2
        self._sim_hum = 58.5
        self._sim_gas = 208.0
        self._inertia_weight = 0.0
        self._last_sim_ts = None
        self._external_reading = None
        self._external_received_at = 0.0
        self._controls = {"fan": False, "charging": True, "updated_by": "system", "timestamp": 0.0}
        self._firebase_enabled = False
        self._firebase_synced = False
        self._firebase_status = "Chế độ cục bộ"
        self._last_reading = {
            "temperature": 31.2,
            "humidity": 58.5,
            "gas": 208.0,
            "scenario": "normal",
            "source": "simulator",
            "timestamp": time.time(),
        }

    def set_firebase_info(self, enabled, synced, status):
        with self._lock:
            self._firebase_enabled = bool(enabled)
            self._firebase_synced = bool(synced)
            self._firebase_status = str(status)

    def get_controls(self):
        with self._lock:
            return dict(self._controls)

    def set_controls(self, ctrl):
        saved = {
            "fan": bool(ctrl.get("fan", False)),
            "charging": bool(ctrl.get("charging", True)),
            "updated_by": str(ctrl.get("updated_by") or "api"),
            "timestamp": round(float(ctrl.get("timestamp") or time.time()), 3),
        }
        with self._lock:
            self._controls = saved
        return dict(saved)

    def set_mode(self, mode):
        if mode not in VALID_MODES:
            raise ValueError(f"Che do khong hop le: {mode}")
        with self._lock:
            self._mode = mode
            if mode == "pre_fault":
                self._pre_fault_step = 0
            if mode == "fault_api":
                self._external_reading = None
                self._external_received_at = 0.0

    def push_external(self, temp, hum, gas, now=None):
        ts = time.time() if now is None else now
        reading = {
            "temperature": round(temp, 2),
            "humidity": round(hum, 2),
            "gas": round(gas, 2),
            "scenario": "external",
            "source": "external",
            "timestamp": round(ts, 3),
        }
        with self._lock:
            self._external_reading = dict(reading)
            self._external_received_at = ts
            self._last_reading = dict(reading)
        return dict(reading)

    def _external_active_locked(self, now):
        return (
            self._external_reading is not None
            and (now - self._external_received_at) <= self._external_ttl
        )

    def _next_normal_locked(self, now):
        targets = ((31.5, 0.35, 30.0, 33.0), (58.5, 1.0, 55.0, 62.0), (210.0, 9.0, 180.0, 240.0))
        for idx, (center, jitter, low, high) in enumerate(targets):
            val = self._normal_state[idx]
            val += 0.18 * (center - val) + self._rng.uniform(-jitter, jitter)
            self._normal_state[idx] = _clamp(val, low, high)
        t, h, g = self._normal_state
        return {
            "temperature": round(t, 2),
            "humidity": round(h, 2),
            "gas": round(g, 2),
            "scenario": "normal",
            "source": "simulator",
            "timestamp": round(now, 3),
        }

    def _next_pre_fault_locked(self, now, advance_step=True):
        step = self._pre_fault_step
        if advance_step:
            self._pre_fault_step += 1
        if step <= 20:
            progress = step / 20.0
            gas = 260.0 + progress * 205.0 + self._rng.uniform(-2.0, 2.0)
            temp = 34.0 + progress * 13.5 + self._rng.uniform(-0.25, 0.25)
            hum = 58.5 + progress * 5.0 + self._rng.uniform(-0.6, 0.6)
        else:
            gas = 463.0 + self._rng.uniform(-5.0, 5.0)
            temp = 47.4 + self._rng.uniform(-0.5, 0.5)
            hum = 63.5 + self._rng.uniform(-0.8, 0.8)
        return {
            "temperature": round(temp, 2),
            "humidity": round(_clamp(hum, 0.0, 100.0), 2),
            "gas": round(max(0.0, gas), 2),
            "scenario": "pre_fault",
            "source": "simulator",
            "timestamp": round(now, 3),
        }

    def _next_spike_locked(self, now):
        return {
            "temperature": round(self._rng.uniform(48.0, 52.0), 2),
            "humidity": round(self._rng.uniform(79.0, 85.0), 2),
            "gas": round(self._rng.uniform(490.0, 610.0), 2),
            "scenario": "spike",
            "source": "simulator",
            "timestamp": round(now, 3),
        }

    def _compute_dt_locked(self, now):
        if self._last_sim_ts is None:
            dt = 2.0
        else:
            elapsed = now - self._last_sim_ts
            dt = 2.0 if elapsed < 0.25 else _clamp(elapsed, 0.5, 6.0)
        self._last_sim_ts = now
        return dt

    # Mo hinh quan tinh bac 1 cho phan hoi khi bat quat hut hoac ngat sac
    def _apply_closed_loop_locked(self, raw, dt):
        fan = self._controls["fan"]
        charging = self._controls["charging"]
        raw_t = float(raw["temperature"])
        raw_h = float(raw["humidity"])
        raw_g = float(raw["gas"])

        if not fan and charging:
            if self._inertia_weight <= 0.01:
                self._inertia_weight = 0.0
                self._sim_temp, self._sim_hum, self._sim_gas = raw_t, raw_h, raw_g
                return raw
            decay = math.exp(-dt / 6.0)
            alpha = 1.0 - decay
            self._inertia_weight *= decay
            self._sim_temp += alpha * (raw_t - self._sim_temp)
            self._sim_hum += alpha * (raw_h - self._sim_hum)
            self._sim_gas += alpha * (raw_g - self._sim_gas)
            if self._inertia_weight <= 0.01:
                self._inertia_weight = 0.0
        else:
            self._inertia_weight = 1.0
            if fan and not charging:
                eq_t, eq_h, eq_g = 28.5, 56.5, 185.0
                tau_t, tau_h, tau_g = 8.0, 10.0, 11.0
            elif fan and charging:
                if self._mode == "spike":
                    eq_t, eq_h, eq_g = 34.0, 58.0, 245.0
                    tau_t, tau_h, tau_g = 12.0, 14.0, 15.0
                else:
                    eq_t, eq_h, eq_g = 29.0, 56.5, 190.0
                    tau_t, tau_h, tau_g = 10.0, 12.0, 9.0
            else:
                eq_t = min(raw_t, 32.0)
                eq_h = min(raw_h, 60.0)
                eq_g = min(raw_g, 290.0)
                tau_t, tau_h, tau_g = 16.0, 20.0, 32.0

            self._sim_temp += (1.0 - math.exp(-dt / tau_t)) * (eq_t - self._sim_temp) + self._rng.uniform(-0.08, 0.08)
            self._sim_hum += (1.0 - math.exp(-dt / tau_h)) * (eq_h - self._sim_hum) + self._rng.uniform(-0.2, 0.2)
            self._sim_gas += (1.0 - math.exp(-dt / tau_g)) * (eq_g - self._sim_gas) + self._rng.uniform(-1.5, 1.5)

        t_out = _clamp(self._sim_temp, 24.0, 120.0)
        h_out = _clamp(self._sim_hum, 35.0, 95.0)
        g_out = max(140.0, self._sim_gas)
        self._sim_temp, self._sim_hum, self._sim_gas = t_out, h_out, g_out
        return {
            "temperature": round(t_out, 2),
            "humidity": round(h_out, 2),
            "gas": round(g_out, 2),
            "scenario": raw["scenario"],
            "source": raw["source"],
            "timestamp": raw["timestamp"],
        }

    def read_sensors(self, now=None):
        ts = time.time() if now is None else now
        with self._lock:
            if self._mode == "fault_api":
                return (
                    int(HTTPStatus.SERVICE_UNAVAILABLE),
                    {
                        "error": "API đang mô phỏng sự cố (503)",
                        "scenario": "fault_api",
                        "timestamp": round(ts, 3),
                    },
                )
            if self._external_active_locked(ts):
                reading = dict(self._external_reading)
                self._last_reading = dict(reading)
                return int(HTTPStatus.OK), reading
            if self._external_reading is not None:
                self._external_reading = None
                self._external_received_at = 0.0

            dt = self._compute_dt_locked(ts)
            if self._mode == "pre_fault":
                raw = self._next_pre_fault_locked(ts, advance_step=self._controls["charging"])
            elif self._mode == "spike":
                raw = self._next_spike_locked(ts)
            else:
                raw = self._next_normal_locked(ts)
            reading = self._apply_closed_loop_locked(raw, dt)
            self._last_reading = dict(reading)
            return int(HTTPStatus.OK), reading

    def get_status(self, now=None):
        ts = time.time() if now is None else now
        with self._lock:
            source = "external" if self._external_active_locked(ts) else "simulator"
            http_status = 503 if self._mode == "fault_api" else 200
            return {
                "mode": self._mode,
                "mode_label": MODE_LABELS.get(self._mode, self._mode),
                "active_source": source,
                "sensors_http_status": http_status,
                "last_reading": dict(self._last_reading) if self._mode != "fault_api" else None,
                "controls": dict(self._controls),
                "feedback_status": describe_feedback(self._controls),
                "firebase_enabled": self._firebase_enabled,
                "firebase_synced": self._firebase_synced,
                "firebase_status": self._firebase_status,
                "timestamp": round(ts, 3),
            }


def _make_handler(state, fb_enabled):
    class SimHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            if os.getenv("EV_API_VERBOSE", "0") == "1":
                super().log_message(format, *args)

        def _send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _send_html(self, status, html):
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self):
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return b""
            length = int(raw_len)
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("Du lieu vuot qua gioi han")
            return self.rfile.read(length)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self.send_response(302)
                self.send_header("Location", "/sim")
                self.end_headers()
            elif path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif path == "/sim":
                self._send_html(200, SIM_PAGE_HTML)
            elif path == "/sim/status":
                self._send_json(200, state.get_status())
            elif path == "/sensors":
                status, payload = state.read_sensors()
                self._send_json(status, payload)
            elif path == "/controls":
                self._send_json(200, state.get_controls())
            elif path == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "Khong tim thay duong dan"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                raw_body = self._read_body()
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            if path == "/sensors":
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                    t, h, g = validate_sensor_json(data)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                reading = state.push_external(t, h, g)
                self._send_json(200, {"status": "ok", "source": "external", "reading": reading})
            elif path == "/controls":
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                    parsed = firebase_db.parse_controls(data)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                parsed["updated_by"] = parsed["updated_by"] if parsed["updated_by"] != "unknown" else "api"
                parsed["timestamp"] = time.time()
                saved = state.set_controls(parsed)
                if fb_enabled:
                    try:
                        firebase_db.send_controls(saved["fan"], saved["charging"], saved["updated_by"])
                        state.set_firebase_info(True, True, "Đã đồng bộ")
                    except Exception as exc:
                        state.set_firebase_info(True, False, f"Lỗi ({type(exc).__name__})")
                self._send_json(200, {"status": "ok", "controls": saved})
            elif path == "/sim/mode":
                content_type = self.headers.get("Content-Type", "").lower()
                try:
                    text = raw_body.decode("utf-8")
                    if "application/x-www-form-urlencoded" in content_type:
                        mode = parse_qs(text).get("mode", [""])[0].strip()
                    else:
                        data = json.loads(text)
                        mode = str(data.get("mode", "")).strip()
                    state.set_mode(mode)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"status": "ok", "mode": mode})
            else:
                self._send_json(404, {"error": "Khong tim thay duong dan"})

    return SimHandler


# Dong bo cam bien len Firebase va doc lai trang thai nut nhan moi 2 giay
def _firebase_sync_loop(state, stop_event, interval=FIREBASE_SYNC_SECONDS):
    state.set_firebase_info(True, False, "Đang đồng bộ...")
    while not stop_event.is_set():
        ok = True
        msg = "Đã đồng bộ"
        try:
            code, payload = state.read_sensors()
            if code == 200:
                firebase_db.send_sensor_data(payload)
            else:
                msg = "Tạm ngắt (HTTP 503)"
        except Exception as exc:
            ok = False
            msg = f"Lỗi đẩy ({type(exc).__name__})"

        try:
            ctrl = firebase_db.get_controls()
            state.set_controls(ctrl)
        except Exception as exc:
            ok = False
            msg = f"Lỗi đọc lệnh ({type(exc).__name__})"

        state.set_firebase_info(True, ok, msg)
        stop_event.wait(interval)


def _port_is_ready(host, port):
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/sim/status", timeout=0.4) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


# Khoi chay server mo phong tren daemon thread de dong cua so PyQt5 la tu thoat
def start_server(port=DEFAULT_PORT, host=DEFAULT_HOST, use_firebase=True, seed=None):
    if port > 0 and _port_is_ready(host, port):
        return None

    fb_enabled = bool(use_firebase) and firebase_db.is_firebase_enabled()
    state = SimulatorState(seed=seed)
    if fb_enabled:
        state.set_firebase_info(True, False, "Đang đồng bộ...")

    server = ThreadingHTTPServer((host, port), _make_handler(state, fb_enabled))
    server.daemon_threads = True
    server.allow_reuse_address = True
    server.sim_state = state

    threading.Thread(target=server.serve_forever, daemon=True).start()
    stop_event = threading.Event()
    if fb_enabled:
        threading.Thread(
            target=_firebase_sync_loop,
            args=(state, stop_event),
            daemon=True,
        ).start()
    return server, stop_event


def stop_server(server_info):
    if not server_info:
        return
    server, stop_event = server_info
    stop_event.set()
    try:
        server.shutdown()
    except Exception:
        pass
    try:
        server.server_close()
    except Exception:
        pass


if __name__ == "__main__":
    info = start_server(port=int(os.getenv("EV_API_PORT", str(DEFAULT_PORT))))
    print(f"Mo trang mo phong tai: http://{DEFAULT_HOST}:{DEFAULT_PORT}/sim")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop_server(info)
