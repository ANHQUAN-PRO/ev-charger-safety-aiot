"""Bộ kiểm thử tự động cho hệ thống giám sát an toàn tủ sạc xe điện (AIoT)."""

from __future__ import annotations

import csv
import io
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ev_monitor.sensor_api import create_server  # noqa: E402
from ev_monitor.launcher import request_graceful_shutdown  # noqa: E402
from ev_monitor.monitor_engine import (  # noqa: E402
    DEFAULT_META_PATH,
    DEFAULT_MODEL_PATH,
    AppConfig,
    GasLSTMForecaster,
    LiveMaeTracker,
    SensorStatus,
    SessionCsvLogger,
    classify_gas_status,
    classify_scalar_status,
    load_config,
    overall_status_level,
    parse_sensor_payload,
)
from ev_monitor.dashboard import MonitorView, RenderSnapshot, get_sensor_icon  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_default_student_label_and_env_override(self) -> None:
        old_val = os.environ.pop("STUDENT_LABEL", None)
        try:
            self.assertEqual(load_config().student_label, "Võ Anh Quân - 24119180")
            os.environ["STUDENT_LABEL"] = "Sinh vien khac - 00000000"
            self.assertEqual(load_config().student_label, "Sinh vien khac - 00000000")
        finally:
            if old_val is None:
                os.environ.pop("STUDENT_LABEL", None)
            else:
                os.environ["STUDENT_LABEL"] = old_val


class TestValidation(unittest.TestCase):
    def test_accepts_english_and_vietnamese_keys(self) -> None:
        r1 = parse_sensor_payload({"temperature": 31.5, "humidity": 58, "gas": 220})
        r2 = parse_sensor_payload({"Nhiet do": 32.0, "Do am": 60.5, "Gas": 240.2})
        self.assertAlmostEqual(r1.temperature, 31.5)
        self.assertAlmostEqual(r1.humidity, 58.0)
        self.assertAlmostEqual(r1.gas, 220.0)
        self.assertAlmostEqual(r2.gas, 240.2)

    def test_rejects_missing_gas_and_invalid_values(self) -> None:
        invalid_payloads = [
            "not-a-dict",
            {"temperature": 30, "humidity": 50},  # thiếu gas
            {"temperature": True, "humidity": 50, "gas": 200},
            {"temperature": 30, "humidity": False, "gas": 200},
            {"temperature": 30, "humidity": 50, "gas": True},
            {"temperature": 30, "humidity": 100.1, "gas": 200},
            {"temperature": 30, "humidity": -0.1, "gas": 200},
            {"temperature": 30, "humidity": 50, "gas": -1},
            {"temperature": math.nan, "humidity": 50, "gas": 200},
            {"temperature": 30, "humidity": 50, "gas": math.inf},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_sensor_payload(payload)


class TestLSTMForecaster(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_MODEL_PATH.exists() or not DEFAULT_META_PATH.exists():
            raise unittest.SkipTest("Chưa có gas_lstm_forecast.pt/gas_lstm_metadata.json; hãy chạy train_gas_lstm.py trước")
        cls.forecaster = GasLSTMForecaster()

    def test_requires_full_window_and_returns_six_finite_non_negative_values(self) -> None:
        self.assertIsNone(self.forecaster.predict([210.0] * (self.forecaster.meta.window - 1)))

        steady = [210.0] * self.forecaster.meta.window
        pred_steady = self.forecaster.predict(steady)
        self.assertIsNotNone(pred_steady)
        assert pred_steady is not None
        self.assertEqual(len(pred_steady), self.forecaster.meta.horizon)
        self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in pred_steady))

        ramp = [260.0 + i * 11.0 for i in range(self.forecaster.meta.window)]
        pred_ramp = self.forecaster.predict(ramp)
        assert pred_ramp is not None
        self.assertEqual(len(pred_ramp), 6)
        self.assertGreater(max(pred_ramp), max(pred_steady) + 120.0)


class TestStatusAndLiveMae(unittest.TestCase):
    def test_three_level_gas_status_and_error(self) -> None:
        normal = classify_gas_status(220.0, [225.0, 230.0, 235.0, 240.0, 245.0, 250.0])
        self.assertEqual(normal.level, "normal")
        self.assertEqual(normal.label, "Bình thường")

        early = classify_gas_status(370.0, [378.0, 389.0, 398.0, 406.0, 415.0, 424.0])
        self.assertEqual(early.level, "early_warning")
        self.assertEqual(early.label, "Cảnh báo sớm")
        self.assertEqual(early.eta_seconds, 8)
        self.assertIn("~8 s", early.detail)

        warn = classify_gas_status(400.0, [410.0] * 6)
        self.assertEqual(warn.level, "warning")
        self.assertEqual(warn.label, "Cảnh báo")

        err = classify_gas_status(None, None, is_error=True)
        self.assertEqual(err.level, "error")
        self.assertEqual(err.label, "Mất dữ liệu")

        temp_ok = classify_scalar_status(44.9, 45.0)
        hum_warn = classify_scalar_status(80.0, 80.0)
        self.assertEqual(temp_ok.level, "normal")
        self.assertEqual(hum_warn.level, "warning")
        self.assertEqual(overall_status_level(temp_ok, early), "early_warning")
        self.assertEqual(overall_status_level(temp_ok, early, hum_warn), "warning")

    def test_live_mae_tracker_and_reset(self) -> None:
        tracker = LiveMaeTracker(maxlen=5)
        self.assertIsNone(tracker.update(200.0, [210.0, 212.0]))
        self.assertAlmostEqual(tracker.update(204.0, [220.0, 222.0]) or 0.0, 6.0)
        self.assertAlmostEqual(tracker.update(218.0, None) or 0.0, 4.0)
        tracker.reset()
        self.assertAlmostEqual(tracker.update(300.0, [305.0]) or 0.0, 4.0)


class TestApiServerLive(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0, external_ttl=0.8, seed=7)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def test_all_four_modes_and_sim_page(self) -> None:
        page = requests.get(f"{self.base_url}/sim", timeout=2)
        self.assertEqual(page.status_code, 200)
        self.assertIn("Mô phỏng tủ sạc xe điện", page.text)
        self.assertIn("Tạo dữ liệu cảm biến giả lập", page.text)
        self.assertIn("Cách thử nhanh", page.text)
        for snippet in (
            "nhiệt độ, độ ẩm và khí thoát giữ ở mức an toàn.",
            "cảnh báo sớm của mô hình LSTM trước ngưỡng 400 ppm.",
            "tăng vọt vượt ngưỡng để kiểm tra cảnh báo đỏ.",
            "tạm dừng trả dữ liệu (HTTP 503)",
        ):
            self.assertIn(snippet, page.text)
        self.assertIn("no-store", page.headers.get("Cache-Control", ""))
        self.assertIn("no-cache", page.headers.get("Cache-Control", ""))
        favicon = requests.get(f"{self.base_url}/favicon.ico", timeout=2)
        self.assertEqual(favicon.status_code, 204)

        # normal
        r = requests.get(f"{self.base_url}/sensors", timeout=2)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["scenario"], "normal")
        self.assertEqual(data["source"], "simulator")
        self.assertTrue(180.0 <= data["gas"] <= 240.0)
        parse_sensor_payload(data)

        # pre_fault ramp
        m = requests.post(f"{self.base_url}/sim/mode", json={"mode": "pre_fault"}, timeout=2)
        self.assertEqual(m.status_code, 200)
        samples = [requests.get(f"{self.base_url}/sensors", timeout=2).json()["gas"] for _ in range(18)]
        self.assertLess(samples[0], 280.0)
        self.assertGreater(samples[-1], 400.0)
        self.assertGreater(samples[-1], samples[0] + 140.0)

        # spike
        requests.post(f"{self.base_url}/sim/mode", json={"mode": "spike"}, timeout=2)
        spike = requests.get(f"{self.base_url}/sensors", timeout=2).json()
        self.assertGreaterEqual(spike["gas"], 490.0)
        self.assertGreaterEqual(spike["temperature"], 48.0)

        # fault_api returns 503 on /sensors while /sim/status stays 200
        requests.post(f"{self.base_url}/sim/mode", json={"mode": "fault_api"}, timeout=2)
        fault = requests.get(f"{self.base_url}/sensors", timeout=2)
        self.assertEqual(fault.status_code, 503)
        status = requests.get(f"{self.base_url}/sim/status", timeout=2)
        self.assertEqual(status.status_code, 200)
        self.assertIn("no-store", status.headers.get("Cache-Control", ""))
        self.assertIn("no-cache", status.headers.get("Cache-Control", ""))
        self.assertEqual(status.json()["sensors_http_status"], 503)

    def test_post_sensors_override_validation_and_ttl_fallback(self) -> None:
        bad = requests.post(
            f"{self.base_url}/sensors",
            json={"temperature": 30, "humidity": 120, "gas": 200},
            timeout=2,
        )
        self.assertEqual(bad.status_code, 400)

        ok = requests.post(
            f"{self.base_url}/sensors",
            json={"temperature": 36.2, "humidity": 61.5, "gas": 333.0},
            timeout=2,
        )
        self.assertEqual(ok.status_code, 200)
        ext = requests.get(f"{self.base_url}/sensors", timeout=2).json()
        self.assertEqual(ext["source"], "external")
        self.assertAlmostEqual(ext["gas"], 333.0)

        time.sleep(0.95)
        back = requests.get(f"{self.base_url}/sensors", timeout=2).json()
        self.assertEqual(back["source"], "simulator")

    def test_post_sim_shutdown_and_launcher_file_clean(self) -> None:
        resp = requests.post(f"{self.base_url}/sim/shutdown", timeout=2)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json().get("status"), "shutting_down")
        self.thread.join(timeout=2.0)
        self.assertFalse(self.thread.is_alive())

        # Kiểm tra helper tắt êm với server mới trên cổng 0
        server2 = create_server(host="127.0.0.1", port=0, seed=9)
        port2 = server2.server_address[1]
        thread2 = threading.Thread(target=server2.serve_forever, daemon=True)
        thread2.start()
        try:
            stopped = request_graceful_shutdown(f"http://127.0.0.1:{port2}", wait_seconds=2.0)
            self.assertTrue(stopped)
            thread2.join(timeout=2.0)
            self.assertFalse(thread2.is_alive())
        finally:
            server2.server_close()

        bat_bytes = (ROOT_DIR / "start_monitor.bat").read_bytes()
        self.assertFalse(bat_bytes.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b"\r\n", bat_bytes)
        self.assertNotIn(b"\n", bat_bytes.replace(b"\r\n", b""))
        bat_lower = bat_bytes.decode("utf-8").lower()
        self.assertNotIn("taskkill", bat_lower)
        self.assertNotIn("netstat", bat_lower)
        self.assertIn("launcher.py", bat_lower)


class TestCsvLoggerAndViewRender(unittest.TestCase):
    def test_csv_logger_writes_expected_utf8_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = SessionCsvLogger(logs_dir=Path(tmp))
            try:
                logger.write(1700000000.0, 31.2, 58.4, 210.5, None, "normal")
                logger.write(1700000002.0, 38.0, 61.0, 385.0, (392.0, 401.0, 412.0), "early_warning")
            finally:
                logger.close()

            with logger.path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))

        self.assertEqual(
            rows[0],
            ["timestamp", "temperature", "humidity", "gas", "lstm_next_1", "lstm_max_6", "status_level"],
        )
        self.assertEqual(rows[1][4], "")
        self.assertEqual(rows[1][6], "normal")
        self.assertEqual(rows[2][4], "392.00")
        self.assertEqual(rows[2][5], "412.00")
        self.assertEqual(rows[2][6], "early_warning")

    def test_high_dpi_render_and_icon_cache(self) -> None:
        self.assertIs(get_sensor_icon(0, "normal"), get_sensor_icon(0, "normal"))
        self.assertIsNot(get_sensor_icon(2, "normal"), get_sensor_icon(2, "early_warning"))
        self.assertIsNot(get_sensor_icon(2, "early_warning"), get_sensor_icon(2, "warning"))

        cfg = AppConfig(
            api_url="http://127.0.0.1:8000/sensors",
            firebase_url="",
            firebase_id_token="",
            student_label="Võ Anh Quân - 24119180",
        )
        base_ts = 1700000000.0
        rows = tuple((base_ts + i * 2.0, 34.0 + i * 0.2, 60.0, 290.0 + i * 6.0) for i in range(20))
        snap = RenderSnapshot(
            rows=rows,
            forecast=(388.0, 396.0, 405.0, 414.0, 422.0, 430.0),
            forecast_mae=9.5,
            statuses=(
                SensorStatus("normal", "Bình thường"),
                SensorStatus("normal", "Bình thường"),
                SensorStatus("early_warning", "Cảnh báo sớm", "Dự báo vượt ngưỡng ~6 s", 6),
            ),
            ml_state="LSTM · +12 s",
            live_mae=6.1,
            csv_name="session_test.csv",
            error=False,
            connected=True,
            source_label=cfg.source_label,
            student_label=cfg.student_label,
        )
        for width_px, height_px in ((1920, 1080), (920, 580)):
            with self.subTest(size=(width_px, height_px)):
                view = MonitorView(cfg, dpi=120.0)
                view.resize_pixels(width_px, height_px)
                buf = io.BytesIO()
                view.draw(snap)
                rendered_texts = [t.get_text() for t in view.fig.texts]
                self.assertFalse(any("CSV ·" in txt for txt in rendered_texts))
                self.assertTrue(any("Võ Anh Quân - 24119180" in txt for txt in rendered_texts))
                view.fig.savefig(buf, format="png", dpi=120)
                self.assertGreater(buf.tell(), 15000)

    def test_view_renders_early_warning_and_error_states_headless(self) -> None:
        cfg = AppConfig(
            api_url="http://127.0.0.1:8000/sensors",
            firebase_url="",
            firebase_id_token="",
            student_label="Nguyen Van A - 123456",
        )
        view = MonitorView(cfg)
        base_ts = 1700000000.0
        rows = tuple((base_ts + i * 2.0, 34.0 + i * 0.2, 60.0, 290.0 + i * 6.0) for i in range(16))

        early_snap = RenderSnapshot(
            rows=rows,
            forecast=(388.0, 396.0, 405.0, 414.0, 422.0, 430.0),
            forecast_mae=6.5,
            statuses=(
                SensorStatus("normal", "Bình thường"),
                SensorStatus("normal", "Bình thường"),
                SensorStatus("early_warning", "Cảnh báo sớm", "Dự báo vượt ngưỡng ~6 s", 6),
            ),
            ml_state="ML / LSTM · Đang dự báo (+12 s)",
            live_mae=5.2,
            csv_name="session_test.csv",
            error=False,
            connected=True,
            source_label=cfg.source_label,
            student_label=cfg.student_label,
        )
        buf = io.BytesIO()
        view.draw(early_snap)
        view.fig.savefig(buf, format="png", dpi=100)
        self.assertGreater(buf.tell(), 10000)

        err_snap = RenderSnapshot(
            rows=rows,
            forecast=None,
            forecast_mae=6.5,
            statuses=(
                SensorStatus("error", "Mất dữ liệu"),
                SensorStatus("error", "Mất dữ liệu"),
                SensorStatus("error", "Mất dữ liệu"),
            ),
            ml_state="ML / LSTM · Chờ dữ liệu (giữ lịch sử cũ)",
            live_mae=5.2,
            csv_name="session_test.csv",
            error=True,
            connected=False,
            source_label=cfg.source_label,
            student_label=cfg.student_label,
        )
        buf_err = io.BytesIO()
        view.draw(err_snap)
        view.fig.savefig(buf_err, format="png", dpi=100)
        self.assertGreater(buf_err.tell(), 10000)


if __name__ == "__main__":
    unittest.main()
