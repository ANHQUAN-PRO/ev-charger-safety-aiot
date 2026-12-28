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
from unittest.mock import MagicMock, patch

import requests

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ev_monitor.dashboard import (  # noqa: E402
    DEFAULT_UI_PATH,
    DEVICES_ASSETS_DIR,
    DEVICE_ICON_FILES,
    SENSORS_ASSETS_DIR,
    SENSOR_ICON_FILES,
    EvChargerWindow,
    RenderSnapshot,
    create_app,
    format_student_header_lines,
    load_device_pixmap,
    load_sensor_pixmap,
)
from ev_monitor.firebase_client import (  # noqa: E402
    ControlState,
    FirebaseClient,
    load_dotenv,
    normalize_firebase_base_url,
    parse_control_payload,
)
from ev_monitor.launcher import (  # noqa: E402
    META_PATH,
    MODEL_PATH,
    ensure_model_ready,
    request_graceful_shutdown,
)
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
from ev_monitor.sensor_api import SimulatorState, create_server  # noqa: E402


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
            "charging": False,
            "updated_by": "dashboard",
            "timestamp": 1700000001.0,
        }
        session.put.return_value = put_resp
        session.get.return_value = get_ctrl_resp

        client = FirebaseClient("https://demo-rtdb.firebasedatabase.app", id_token="tok", session=session)
        client.put_sensors({"temperature": 31.2, "humidity": 58.0, "gas": 210.0})
        saved = client.put_controls(ControlState(fan=True, charging=False, updated_by="dashboard"))
        self.assertTrue(saved.fan)
        self.assertFalse(saved.charging)
        loaded = client.get_controls()
        self.assertTrue(loaded.fan)
        self.assertFalse(loaded.charging)
        self.assertEqual(parse_control_payload(None), ControlState())
        self.assertEqual(ControlState().fan, False)
        self.assertEqual(ControlState().charging, True)
        # Backward compatibility: legacy charger_cutoff -> charging = not charger_cutoff
        legacy_cut = parse_control_payload({"fan": True, "charger_cutoff": True})
        self.assertTrue(legacy_cut.fan)
        self.assertFalse(legacy_cut.charging)
        legacy_ok = parse_control_payload({"fan": False, "charger_cutoff": False})
        self.assertTrue(legacy_ok.charging)
        with self.assertRaises(ValueError):
            parse_control_payload({"fan": "yes", "charging": True})
        with self.assertRaises(ValueError):
            parse_control_payload({"fan": False, "charging": "no"})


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
        self.assertIn("Sạc điện:", page.text)
        self.assertIn("Phản hồi:", page.text)
        self.assertIn("no-store", page.headers.get("Cache-Control", ""))
        self.assertEqual(requests.get(f"{self.base_url}/favicon.ico", timeout=2).status_code, 204)

        # Controls GET/POST (charging default True + legacy charger_cutoff compat)
        c0 = requests.get(f"{self.base_url}/controls", timeout=2).json()
        self.assertFalse(c0["fan"])
        self.assertTrue(c0["charging"])
        c_bad = requests.post(f"{self.base_url}/controls", json={"fan": "invalid"}, timeout=2)
        self.assertEqual(c_bad.status_code, 400)
        c_legacy = requests.post(
            f"{self.base_url}/controls",
            json={"fan": True, "charger_cutoff": True, "updated_by": "legacy"},
            timeout=2,
        )
        self.assertEqual(c_legacy.status_code, 200)
        st_legacy = requests.get(f"{self.base_url}/sim/status", timeout=2).json()
        self.assertTrue(st_legacy["controls"]["fan"])
        self.assertFalse(st_legacy["controls"]["charging"])
        self.assertEqual(st_legacy["feedback_status"], "Ngắt sạc + Hút khí")

        # Reset to default open-loop before testing the 4 sensor modes
        requests.post(
            f"{self.base_url}/controls",
            json={"fan": False, "charging": True, "updated_by": "test"},
            timeout=2,
        )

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

    def test_closed_loop_feedback_physics(self) -> None:
        # (a) Default (fan=False, charging=True) keeps open-loop spike/pre_fault
        sim = SimulatorState(seed=42)
        sim.set_mode("spike")
        t = 1000.0
        _, s0 = sim.read_sensors(now=t)
        self.assertGreaterEqual(s0["gas"], 490.0)

        # (b) Fan ON in spike pulls gas down sharply
        sim.set_controls(ControlState(fan=True, charging=True, updated_by="test"))
        fan_vals = []
        for _ in range(6):
            t += 2.0
            _, reading = sim.read_sensors(now=t)
            fan_vals.append(reading["gas"])
        self.assertLess(fan_vals[-1], s0["gas"] - 100.0)

        # (c) Combined fan=True + charging=False drops gas below 400 ppm within 4-8 cycles
        sim2 = SimulatorState(seed=42)
        sim2.set_mode("spike")
        t2 = 2000.0
        _, sp = sim2.read_sensors(now=t2)
        sim2.set_controls(ControlState(fan=True, charging=False, updated_by="test"))
        combo_vals = []
        for _ in range(8):
            t2 += 2.0
            _, reading = sim2.read_sensors(now=t2)
            combo_vals.append(reading)
            self.assertGreaterEqual(reading["temperature"], 24.0)
            self.assertGreaterEqual(reading["humidity"], 35.0)
            self.assertLessEqual(reading["humidity"], 95.0)
            self.assertGreaterEqual(reading["gas"], 140.0)
        self.assertLess(combo_vals[-1]["gas"], 400.0)
        self.assertLess(combo_vals[5]["gas"], fan_vals[5])

        # (c2) charging=False halts pre_fault ramp and cools slowly
        sim3 = SimulatorState(seed=11)
        sim3.set_mode("pre_fault")
        t3 = 3000.0
        for _ in range(16):
            t3 += 2.0
            _, pre_last = sim3.read_sensors(now=t3)
        sim3.set_controls(ControlState(fan=False, charging=False, updated_by="test"))
        t3 += 2.0
        _, cut_first = sim3.read_sensors(now=t3)
        for _ in range(6):
            t3 += 2.0
            _, cut_last = sim3.read_sensors(now=t3)
        self.assertLess(cut_last["gas"], pre_last["gas"])
        self.assertLess(cut_last["temperature"], pre_last["temperature"])
        self.assertLess(cut_last["gas"], cut_first["gas"])

        # Smooth recovery when returning to default (fan=False, charging=True)
        sim3.set_controls(ControlState(fan=False, charging=True, updated_by="test"))
        t3 += 2.0
        _, rec1 = sim3.read_sensors(now=t3)
        self.assertLess(abs(rec1["gas"] - cut_last["gas"]), 70.0)

        # (d) External POST /sensors is never distorted by active controls
        sim3.set_controls(ControlState(fan=True, charging=False, updated_by="test"))
        sim3.push_external(44.4, 71.2, 455.5, now=t3)
        code_ext, ext = sim3.read_sensors(now=t3 + 0.5)
        self.assertEqual(code_ext, 200)
        self.assertAlmostEqual(ext["gas"], 455.5)

        # (e) fault_api always returns HTTP 503
        sim3.set_mode("fault_api")
        code_err, _ = sim3.read_sensors(now=t3 + 1.0)
        self.assertEqual(code_err, 503)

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

    def test_launcher_skips_retraining_when_model_exists(self) -> None:
        self.assertEqual(MODEL_PATH, DEFAULT_MODEL_PATH)
        self.assertEqual(META_PATH, DEFAULT_META_PATH)
        with patch("ev_monitor.launcher.subprocess.run") as mock_run:
            self.assertEqual(ensure_model_ready(), 0)
            mock_run.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp:
            mock_res = MagicMock()
            mock_res.returncode = 0
            with patch("ev_monitor.launcher.subprocess.run", return_value=mock_res) as mock_run:
                self.assertEqual(ensure_model_ready(Path(tmp) / "missing.pt", META_PATH), 0)
                mock_run.assert_called_once()
                self.assertTrue(str(mock_run.call_args.args[0][1]).endswith("train_gas_lstm.py"))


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
        self.assertTrue(DEFAULT_UI_PATH.is_file(), f"Thiếu file UI: {DEFAULT_UI_PATH}")
        import xml.etree.ElementTree as ET
        ET.parse(DEFAULT_UI_PATH)
        self.assertEqual(format_student_header_lines("Võ Anh Quân - 24119180"), ("VÕ ANH QUÂN", "MSSV: 24119180"))
        self.assertEqual(format_student_header_lines("Nguyen Van A - MSSV: 123456"), ("NGUYEN VAN A", "MSSV: 123456"))
        self.assertEqual(format_student_header_lines("Single Name"), ("SINGLE NAME", ""))

        from PIL import Image as PilImage
        from PyQt5.QtWidgets import QWidget

        app = create_app()
        for (dev_key, dev_on), fname in DEVICE_ICON_FILES.items():
            fpath = DEVICES_ASSETS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Thiếu asset {fpath}")
            with PilImage.open(fpath) as im:
                self.assertEqual(im.size, (256, 256))
                self.assertEqual(im.mode, "RGBA")
            pix_dev = load_device_pixmap(dev_key, dev_on, 52, dpr=1.25)
            self.assertIsNotNone(pix_dev)
            self.assertFalse(pix_dev.isNull())
            self.assertAlmostEqual(pix_dev.devicePixelRatio(), 1.25, places=2)

        for sensor_key, fname in SENSOR_ICON_FILES.items():
            fpath = SENSORS_ASSETS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Thiếu sensor asset {fpath}")
            with PilImage.open(fpath) as im:
                self.assertEqual(im.size, (256, 256))
                self.assertEqual(im.mode, "RGBA")
            pix_s = load_sensor_pixmap(sensor_key, 44, dpr=1.25)
            self.assertIsNotNone(pix_s)
            self.assertFalse(pix_s.isNull())
            self.assertAlmostEqual(pix_s.devicePixelRatio(), 1.25, places=2)

        for dev_key in ("fan", "charging"):
            self.assertIsNot(
                load_device_pixmap(dev_key, False, 52, dpr=1.0),
                load_device_pixmap(dev_key, True, 52, dpr=1.0),
            )
        cfg = AppConfig(
            api_url="http://127.0.0.1:8000/sensors",
            firebase_url="",
            firebase_id_token="",
            student_label="Võ Anh Quân - 24119180",
            data_source="local",
        )
        win = EvChargerWindow(config=cfg, start_workers=False)
        required_names = (
            "lbl_logo", "lbl_title", "lbl_student",
            "lbl_temp_img", "lbl_hum_img", "lbl_gas_img",
            "lcd_temp", "lcd_hum", "lcd_gas",
            "lbl_temp_state", "lbl_hum_state", "lbl_gas_state",
            "lbl_fan_img", "lbl_fan_state", "btn_fan_on", "btn_fan_off",
            "lbl_charge_img", "lbl_charge_state", "btn_charge_on", "btn_charge_off",
            "chart_temp", "chart_hum", "chart_gas",
        )
        for name in required_names:
            self.assertIsNotNone(win.findChild(QWidget, name), f"Thiếu objectName: {name}")
        self.assertTrue(win.windowIcon().isNull(), "Không nên gán logo trường lên title bar")
        for lbl_s in (win.lbl_temp_img, win.lbl_hum_img, win.lbl_gas_img):
            self.assertIsNotNone(lbl_s.pixmap())
            self.assertFalse(lbl_s.pixmap().isNull())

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
            ml_state="LSTM (+12s)",
            live_mae=5.4,
            error=False,
            connected=True,
            source_label="Firebase Realtime DB",
            footer_source_label="Firebase",
            student_label=cfg.student_label,
            controls=ControlState(fan=True, charging=True, updated_by="test"),
        )
        win.apply_snapshot(snap)
        app.processEvents()

        self.assertIsNotNone(win.lbl_logo.pixmap())
        self.assertFalse(win.lbl_logo.pixmap().isNull())
        self.assertEqual(win.lbl_student.text(), "VÕ ANH QUÂN\nMSSV: 24119180")
        self.assertAlmostEqual(win.lcds[0].value(), 37.4, places=1)
        self.assertAlmostEqual(win.lcds[1].value(), 60.0, places=1)
        self.assertAlmostEqual(win.lcds[2].value(), 366.0, places=0)
        self.assertNotIn("CSV", win.lbl_status_lstm.text())
        self.assertIn("LSTM", win.lbl_status_lstm.text())
        self.assertIn("MAE: 5.4 ppm", win.lbl_status_lstm.text())
        self.assertIn("Firebase - Đã kết nối", win.lbl_status_conn.text())
        self.assertTrue(win._controls.fan)
        self.assertTrue(win._controls.charging)
        self.assertEqual(win.lbl_fan_state.text(), "ĐANG BẬT")
        self.assertEqual(win.lbl_charge_state.text(), "ĐANG SẠC")

        win.set_controls(ControlState(fan=False, charging=False, updated_by="test"))
        self.assertEqual(win.lbl_fan_state.text(), "TẮT")
        self.assertEqual(win.lbl_charge_state.text(), "ĐÃ NGẮT")
        dpr_now = win._last_dpr
        self.assertEqual(
            win.lbl_fan_img.pixmap().cacheKey(),
            load_device_pixmap("fan", False, 52, dpr=dpr_now).cacheKey(),
        )
        self.assertEqual(
            win.lbl_charge_img.pixmap().cacheKey(),
            load_device_pixmap("charging", False, 52, dpr=dpr_now).cacheKey(),
        )
        win.set_controls(ControlState(fan=True, charging=True, updated_by="test"))
        self.assertEqual(
            win.lbl_fan_img.pixmap().cacheKey(),
            load_device_pixmap("fan", True, 52, dpr=dpr_now).cacheKey(),
        )
        self.assertEqual(
            win.lbl_charge_img.pixmap().cacheKey(),
            load_device_pixmap("charging", True, 52, dpr=dpr_now).cacheKey(),
        )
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
