"""Bộ kiểm thử tự động cho hệ thống giám sát an toàn tủ sạc xe điện (PyQt5 + Firebase + LSTM)."""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import requests

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ev_monitor.dashboard import (  # noqa: E402
    DEVICES_ASSETS_DIR,
    DEVICE_ICON_FILES,
    EvChargerWindow,
    RenderSnapshot,
    create_app,
    format_student_header_lines,
    get_sensor_icon,
    load_device_pixmap,
)
from ev_monitor.firebase_client import (  # noqa: E402
    ControlState,
    FirebaseClient,
    load_dotenv,
    normalize_firebase_base_url,
    parse_control_payload,
)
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
from ev_monitor.sensor_api import create_server  # noqa: E402


class TestConfigAndFirebase(unittest.TestCase):
    def test_default_student_label_and_env_override(self) -> None:
        old_student = os.environ.pop("STUDENT_LABEL", None)
        old_fb = os.environ.pop("FIREBASE_URL", None)
        try:
            cfg = load_config(use_dotenv=False)
            self.assertEqual(cfg.student_label, "Võ Anh Quân - 24119180")
            self.assertFalse(cfg.use_firebase)

            os.environ["STUDENT_LABEL"] = "Sinh vien khac - 00000000"
            self.assertEqual(load_config(use_dotenv=False).student_label, "Sinh vien khac - 00000000")
        finally:
            if old_student is None:
                os.environ.pop("STUDENT_LABEL", None)
            else:
                os.environ["STUDENT_LABEL"] = old_student
            if old_fb is None:
                os.environ.pop("FIREBASE_URL", None)
            else:
                os.environ["FIREBASE_URL"] = old_fb

    def test_dotenv_loader_and_firebase_url_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("# comment\nTEST_EV_SAMPLE='hello'\n", encoding="utf-8")
            os.environ.pop("TEST_EV_SAMPLE", None)
            try:
                self.assertTrue(load_dotenv(env_file))
                self.assertEqual(os.environ.get("TEST_EV_SAMPLE"), "hello")
            finally:
                os.environ.pop("TEST_EV_SAMPLE", None)

        self.assertEqual(
            normalize_firebase_base_url("https://demo-rtdb.firebasedatabase.app/ev_charger/sensors.json"),
            "https://demo-rtdb.firebasedatabase.app",
        )
        with self.assertRaises(ValueError):
            normalize_firebase_base_url("not-a-url")

    def test_firebase_client_mock_rest_roundtrip(self) -> None:
        session = MagicMock()
        put_resp = MagicMock()
        put_resp.raise_for_status.return_value = None
        get_ctrl_resp = MagicMock()
        get_ctrl_resp.raise_for_status.return_value = None
        get_ctrl_resp.json.return_value = {
            "fan": True,
            "charger_cutoff": False,
            "updated_by": "dashboard",
            "timestamp": 1700000001.0,
        }
        session.put.return_value = put_resp
        session.get.return_value = get_ctrl_resp

        client = FirebaseClient("https://demo-rtdb.firebasedatabase.app", id_token="tok", session=session)
        client.put_sensors({"temperature": 31.2, "humidity": 58.0, "gas": 210.0})
        saved = client.put_controls(ControlState(fan=True, charger_cutoff=False, updated_by="dashboard"))
        self.assertTrue(saved.fan)
        loaded = client.get_controls()
        self.assertTrue(loaded.fan)
        self.assertFalse(loaded.charger_cutoff)
        self.assertEqual(parse_control_payload(None), ControlState())
        with self.assertRaises(ValueError):
            parse_control_payload({"fan": "yes", "charger_cutoff": False})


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
            {"temperature": 30, "humidity": 50},
            {"temperature": True, "humidity": 50, "gas": 200},
            {"temperature": 30, "humidity": False, "gas": 200},
            {"temperature": 30, "humidity": 50, "gas": True},
            {"temperature": 30, "humidity": 100.1, "gas": 200},
            {"temperature": 30, "humidity": -0.1, "gas": 200},
            {"temperature": 30, "humidity": 50, "gas": -1},
            {"temperature": float("nan"), "humidity": 50, "gas": 200},
            {"temperature": 30, "humidity": 50, "gas": float("inf")},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_sensor_payload(payload)


class TestLSTMForecaster(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_MODEL_PATH.exists() or not DEFAULT_META_PATH.exists():
            raise unittest.SkipTest("Chưa có gas_lstm_forecast.pt/gas_lstm_metadata.json")
        cls.forecaster = GasLSTMForecaster()

    def test_requires_full_window_and_returns_six_finite_non_negative_values(self) -> None:
        self.assertIsNone(self.forecaster.predict([210.0] * (self.forecaster.meta.window - 1)))

        steady = [210.0] * self.forecaster.meta.window
        pred_steady = self.forecaster.predict(steady)
        assert pred_steady is not None
        self.assertEqual(len(pred_steady), self.forecaster.meta.horizon)
        self.assertTrue(all(v >= 0.0 for v in pred_steady))

        ramp = [260.0 + i * 11.0 for i in range(self.forecaster.meta.window)]
        pred_ramp = self.forecaster.predict(ramp)
        assert pred_ramp is not None
        self.assertEqual(len(pred_ramp), 6)
        self.assertGreater(max(pred_ramp), max(pred_steady) + 120.0)


class TestStatusAndLiveMae(unittest.TestCase):
    def test_three_level_gas_status_and_error(self) -> None:
        normal = classify_gas_status(220.0, [225.0, 230.0, 235.0, 240.0, 245.0, 250.0])
        self.assertEqual(normal.level, "normal")

        early = classify_gas_status(370.0, [378.0, 389.0, 398.0, 406.0, 415.0, 424.0])
        self.assertEqual(early.level, "early_warning")
        self.assertEqual(early.eta_seconds, 8)
        self.assertIn("~8 s", early.detail)

        warn = classify_gas_status(400.0, [410.0] * 6)
        self.assertEqual(warn.level, "warning")

        err = classify_gas_status(None, None, is_error=True)
        self.assertEqual(err.level, "error")

        temp_ok = classify_scalar_status(44.9, 45.0)
        hum_warn = classify_scalar_status(80.0, 80.0)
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

    def test_all_four_modes_controls_and_sim_page(self) -> None:
        page = requests.get(f"{self.base_url}/sim", timeout=2)
        self.assertEqual(page.status_code, 200)
        self.assertIn("Mô phỏng tủ sạc xe điện", page.text)
        self.assertIn("Cách thử nhanh", page.text)
        self.assertIn("Quạt hút:", page.text)
        self.assertIn("no-store", page.headers.get("Cache-Control", ""))
        self.assertEqual(requests.get(f"{self.base_url}/favicon.ico", timeout=2).status_code, 204)

        # Controls GET/POST
        c0 = requests.get(f"{self.base_url}/controls", timeout=2).json()
        self.assertFalse(c0["fan"])
        self.assertFalse(c0["charger_cutoff"])
        c_bad = requests.post(f"{self.base_url}/controls", json={"fan": "invalid"}, timeout=2)
        self.assertEqual(c_bad.status_code, 400)
        c1 = requests.post(
            f"{self.base_url}/controls",
            json={"fan": True, "charger_cutoff": True, "updated_by": "test"},
            timeout=2,
        )
        self.assertEqual(c1.status_code, 200)
        status_ctrl = requests.get(f"{self.base_url}/sim/status", timeout=2).json()["controls"]
        self.assertTrue(status_ctrl["fan"])
        self.assertTrue(status_ctrl["charger_cutoff"])

        # 4 sensor modes
        r = requests.get(f"{self.base_url}/sensors", timeout=2)
        self.assertEqual(r.status_code, 200)
        parse_sensor_payload(r.json())

        requests.post(f"{self.base_url}/sim/mode", json={"mode": "pre_fault"}, timeout=2)
        samples = [requests.get(f"{self.base_url}/sensors", timeout=2).json()["gas"] for _ in range(18)]
        self.assertGreater(samples[-1], 400.0)

        requests.post(f"{self.base_url}/sim/mode", json={"mode": "spike"}, timeout=2)
        spike = requests.get(f"{self.base_url}/sensors", timeout=2).json()
        self.assertGreaterEqual(spike["gas"], 490.0)

        requests.post(f"{self.base_url}/sim/mode", json={"mode": "fault_api"}, timeout=2)
        self.assertEqual(requests.get(f"{self.base_url}/sensors", timeout=2).status_code, 503)

    def test_post_sensors_override_and_ttl_fallback(self) -> None:
        self.assertEqual(
            requests.post(
                f"{self.base_url}/sensors",
                json={"temperature": 30, "humidity": 120, "gas": 200},
                timeout=2,
            ).status_code,
            400,
        )
        self.assertEqual(
            requests.post(
                f"{self.base_url}/sensors",
                json={"temperature": 36.2, "humidity": 61.5, "gas": 333.0},
                timeout=2,
            ).status_code,
            200,
        )
        ext = requests.get(f"{self.base_url}/sensors", timeout=2).json()
        self.assertEqual(ext["source"], "external")
        time.sleep(0.95)
        self.assertEqual(requests.get(f"{self.base_url}/sensors", timeout=2).json()["source"], "simulator")

    def test_post_sim_shutdown_and_launcher_clean(self) -> None:
        resp = requests.post(f"{self.base_url}/sim/shutdown", timeout=2)
        self.assertEqual(resp.status_code, 200)
        self.thread.join(timeout=2.0)
        self.assertFalse(self.thread.is_alive())

        server2 = create_server(host="127.0.0.1", port=0, seed=9)
        thread2 = threading.Thread(target=server2.serve_forever, daemon=True)
        thread2.start()
        try:
            self.assertTrue(request_graceful_shutdown(f"http://127.0.0.1:{server2.server_address[1]}", 2.0))
            thread2.join(timeout=2.0)
        finally:
            server2.server_close()

        bat_bytes = (ROOT_DIR / "start_monitor.bat").read_bytes()
        self.assertFalse(bat_bytes.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b"\r\n", bat_bytes)
        bat_lower = bat_bytes.decode("utf-8").lower()
        self.assertNotIn("taskkill", bat_lower)
        self.assertNotIn("netstat", bat_lower)
        self.assertIn("launcher.py", bat_lower)


class TestCsvAndPyQt5Offscreen(unittest.TestCase):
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
        self.assertEqual(rows[2][5], "412.00")

    def test_pyqt5_window_render_controls_and_footer(self) -> None:
        self.assertIs(get_sensor_icon(0, "normal"), get_sensor_icon(0, "normal"))
        self.assertIsNot(get_sensor_icon(2, "normal"), get_sensor_icon(2, "early_warning"))
        self.assertEqual(format_student_header_lines("Võ Anh Quân - 24119180"), ("VÕ ANH QUÂN", "MSSV: 24119180"))
        self.assertEqual(format_student_header_lines("Nguyen Van A - MSSV: 123456"), ("NGUYEN VAN A", "MSSV: 123456"))
        self.assertEqual(format_student_header_lines("Single Name"), ("SINGLE NAME", ""))

        from PIL import Image as PilImage

        app = create_app()
        for (dev_key, dev_on), fname in DEVICE_ICON_FILES.items():
            fpath = DEVICES_ASSETS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Thiếu asset {fpath}")
            with PilImage.open(fpath) as im:
                self.assertEqual(im.size, (256, 256))
                self.assertEqual(im.mode, "RGBA")
            pix_dev = load_device_pixmap(dev_key, dev_on, 52)
            self.assertIsNotNone(pix_dev)
            self.assertFalse(pix_dev.isNull())

        for dev_key in ("fan", "charger_cutoff"):
            self.assertIsNot(
                load_device_pixmap(dev_key, False, 52),
                load_device_pixmap(dev_key, True, 52),
            )
        cfg = AppConfig(
            api_url="http://127.0.0.1:8000/sensors",
            firebase_url="",
            firebase_id_token="",
            student_label="Võ Anh Quân - 24119180",
            data_source="local",
        )
        win = EvChargerWindow(config=cfg, start_workers=False)
        win.resize(1440, 860)
        ts0 = 1798311000.0
        rows = tuple((ts0 + i * 2.0, 34.0 + i * 0.2, 60.0, 290.0 + i * 4.5) for i in range(18))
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
            live_mae=5.4,
            error=False,
            connected=True,
            source_label="Firebase Realtime DB",
            footer_source_label="Firebase",
            student_label=cfg.student_label,
            controls=ControlState(fan=True, charger_cutoff=False, updated_by="test"),
        )
        win.apply_snapshot(snap)
        app.processEvents()

        self.assertIsNotNone(win._logo_lbl.pixmap())
        self.assertFalse(win._logo_lbl.pixmap().isNull())
        self.assertEqual(win._student_name_lbl.text(), "VÕ ANH QUÂN")
        self.assertEqual(win._student_id_lbl.text(), "MSSV: 24119180")
        self.assertFalse(hasattr(win, "_footer_student"))
        self.assertNotIn("CSV ·", win._footer_ml.text())
        self.assertIn("LSTM", win._footer_ml.text())
        self.assertIn("MAE 5.4 ppm", win._footer_ml.text())
        self.assertTrue(win._controls.fan)
        fan_pix_on = win.control_panel.icon_labels["fan"].pixmap()
        cut_pix_off = win.control_panel.icon_labels["charger_cutoff"].pixmap()
        self.assertIsNotNone(fan_pix_on)
        self.assertIsNotNone(cut_pix_off)
        self.assertFalse(fan_pix_on.isNull())
        self.assertFalse(cut_pix_off.isNull())
        self.assertEqual(fan_pix_on.cacheKey(), load_device_pixmap("fan", True, 52).cacheKey())
        self.assertEqual(cut_pix_off.cacheKey(), load_device_pixmap("charger_cutoff", False, 52).cacheKey())
        win.control_panel.set_controls(ControlState(fan=False, charger_cutoff=True, updated_by="test"))
        self.assertEqual(
            win.control_panel.icon_labels["fan"].pixmap().cacheKey(),
            load_device_pixmap("fan", False, 52).cacheKey(),
        )
        self.assertEqual(
            win.control_panel.icon_labels["charger_cutoff"].pixmap().cacheKey(),
            load_device_pixmap("charger_cutoff", True, 52).cacheKey(),
        )
        win.control_panel.set_controls(ControlState(fan=True, charger_cutoff=False, updated_by="test"))
        pix = win.grab()
        self.assertGreater(pix.width(), 1000)

        win.resize(960, 760)
        app.processEvents()
        pix_narrow = win.grab()
        self.assertEqual(win.width(), 960)
        self.assertGreaterEqual(pix_narrow.width(), 960)
        win.close()


if __name__ == "__main__":
    unittest.main()
