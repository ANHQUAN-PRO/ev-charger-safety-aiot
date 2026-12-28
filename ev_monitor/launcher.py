"""Trình điều phối chạy demo 1 chạm cho hệ thống giám sát tủ sạc xe điện (AIoT).

Không dùng taskkill.exe hay netstat.exe:
- Nếu cổng 8000 đã có sensor_api.py, gửi POST /sim/shutdown (chỉ loopback 127.0.0.1) để tắt êm.
- Khởi chạy sensor_api.py ẩn cửa sổ (CREATE_NO_WINDOW), chờ /sim/status trả HTTP 200.
- Mở trình duyệt vào /sim rồi chạy dashboard.py.
- Khi đóng Dashboard, tắt êm sensor_api.py vừa tạo trong khối finally.
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "gas_lstm_forecast.pt"
META_PATH = MODELS_DIR / "gas_lstm_metadata.json"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def is_api_running(base_url: str = DEFAULT_BASE_URL, timeout: float = 0.6) -> bool:
    """Kiểm tra nhanh GET /sim/status có trả HTTP 200 hay không."""
    try:
        with urllib.request.urlopen(f"{base_url}/sim/status", timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def request_graceful_shutdown(base_url: str = DEFAULT_BASE_URL, wait_seconds: float = 2.0) -> bool:
    """Gửi POST /sim/shutdown tới server loopback và chờ tới khi cổng đóng."""
    req = urllib.request.Request(f"{base_url}/sim/shutdown", data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status not in (200, 204):
                return False
    except (urllib.error.URLError, TimeoutError, OSError):
        return not is_api_running(base_url, timeout=0.3)

    deadline = time.monotonic() + max(0.2, wait_seconds)
    while time.monotonic() < deadline:
        if not is_api_running(base_url, timeout=0.25):
            return True
        time.sleep(0.1)
    return not is_api_running(base_url, timeout=0.25)


def wait_for_api(base_url: str, proc: subprocess.Popen[bytes], timeout: float = 6.0) -> bool:
    """Chờ API phản hồi HTTP 200 hoặc dừng sớm nếu tiến trình đã thoát."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        if is_api_running(base_url, timeout=0.4):
            return True
        time.sleep(0.2)
    return False


def _stop_api_process(proc: subprocess.Popen[bytes], base_url: str) -> None:
    # Tắt êm qua endpoint nội bộ trước để tiến trình con của .venv nhả cổng 8000 sạch sẽ
    if is_api_running(base_url, timeout=0.4):
        request_graceful_shutdown(base_url, wait_seconds=2.0)

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def ensure_model_ready(model_path: Path = MODEL_PATH, meta_path: Path = META_PATH) -> int:
    """Chỉ huấn luyện lại LSTM khi thiếu tệp mô hình hoặc metadata trong models/."""
    if model_path.is_file() and meta_path.is_file():
        return 0
    print("[INFO] Chưa có mô hình gas_lstm_forecast.pt, đang huấn luyện...")
    train_res = subprocess.run([sys.executable, str(PACKAGE_DIR / "train_gas_lstm.py")], cwd=str(REPO_ROOT))
    if train_res.returncode != 0:
        print("[LOI] Huấn luyện LSTM thất bại.")
    return train_res.returncode


def main() -> int:
    rc = ensure_model_ready()
    if rc != 0:
        return rc

    if is_api_running(DEFAULT_BASE_URL):
        print("[INFO] Đang tắt êm API cũ trên cổng 8000...")
        stopped = request_graceful_shutdown(DEFAULT_BASE_URL, wait_seconds=2.0)
        if not stopped:
            print("[CANH BAO] Không tắt được dịch vụ cũ trên cổng 8000. Vui lòng đóng thủ công rồi thử lại.")
            return 1

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    print("[INFO] Đang khởi chạy API server cục bộ...")
    api_proc = subprocess.Popen(
        [sys.executable, str(PACKAGE_DIR / "sensor_api.py")],
        cwd=str(REPO_ROOT),
        creationflags=creationflags,
    )

    try:
        if wait_for_api(DEFAULT_BASE_URL, api_proc, timeout=6.0):
            print(f"[INFO] Đang mở trang điều khiển: {DEFAULT_BASE_URL}/sim")
            webbrowser.open(f"{DEFAULT_BASE_URL}/sim")
        else:
            if api_proc.poll() is not None:
                print(f"[LOI] API server dừng sớm (mã {api_proc.returncode}).")
                return api_proc.returncode or 1
            print("[CANH BAO] API chưa phản hồi sau 6 giây, vẫn tiếp tục mở Dashboard...")

        print("[INFO] Đang mở Dashboard giám sát tủ sạc xe điện...")
        dash_res = subprocess.run([sys.executable, str(PACKAGE_DIR / "dashboard.py")], cwd=str(REPO_ROOT))
        return dash_res.returncode
    finally:
        print("[INFO] Đang tắt êm API server...")
        _stop_api_process(api_proc, DEFAULT_BASE_URL)


if __name__ == "__main__":
    raise SystemExit(main())
