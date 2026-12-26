"""Lõi nghiệp vụ dùng chung cho dashboard tủ sạc xe điện và bộ kiểm thử.

Tách riêng cấu hình, kiểm tra dữ liệu đầu vào, suy luận LSTM, phân loại cảnh báo
3 cấp, tính Live MAE và ghi nhật ký CSV để dễ kiểm thử độc lập với giao diện.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests
import torch

DEFAULT_API_URL = "http://127.0.0.1:8000/sensors"
DEFAULT_STUDENT_LABEL = "Võ Anh Quân - 24119180"
PERIOD_MS = 2000
STEP_SECONDS = PERIOD_MS / 1000.0
POINTS = 60
WINDOW = 12
HORIZON = 6

# (key, nhãn hiển thị, đơn vị, ngưỡng minh họa học tập)
SENSORS: tuple[tuple[str, str, str, float], ...] = (
    ("temperature", "Nhiệt độ khoang sạc", "°C", 45.0),
    ("humidity", "Độ ẩm khoang sạc", "%", 80.0),
    ("gas", "Khí thoát / Khói pin", "ppm", 400.0),
)

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
MODELS_DIR = REPO_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "gas_lstm_forecast.pt"
DEFAULT_META_PATH = MODELS_DIR / "gas_lstm_metadata.json"
DEFAULT_LOGS_DIR = REPO_ROOT / "logs"

CSV_HEADERS: tuple[str, ...] = (
    "timestamp",
    "temperature",
    "humidity",
    "gas",
    "lstm_next_1",
    "lstm_max_6",
    "status_level",
)

_LEVEL_RANK = {
    "waiting": 0,
    "normal": 1,
    "early_warning": 2,
    "warning": 3,
    "error": 4,
}


@dataclass(frozen=True)
class AppConfig:
    api_url: str
    firebase_url: str
    firebase_id_token: str
    student_label: str

    @property
    def source_url(self) -> str:
        return self.firebase_url or self.api_url

    @property
    def source_label(self) -> str:
        return "Firebase Realtime DB" if self.firebase_url else "API cảm biến"


def load_config() -> AppConfig:
    """Đọc cấu hình từ biến môi trường; không ghi cứng mật khẩu hay token."""
    api_url = os.getenv("EV_API_URL", DEFAULT_API_URL).strip() or DEFAULT_API_URL
    firebase_url = os.getenv("FIREBASE_URL", "").strip()
    firebase_token = os.getenv("FIREBASE_ID_TOKEN", "").strip()
    student_label = os.getenv("STUDENT_LABEL", DEFAULT_STUDENT_LABEL).strip() or DEFAULT_STUDENT_LABEL
    return AppConfig(
        api_url=api_url,
        firebase_url=firebase_url,
        firebase_id_token=firebase_token,
        student_label=student_label,
    )


@dataclass(frozen=True)
class SensorReading:
    temperature: float
    humidity: float
    gas: float
    scenario: str = "api"
    source: str = "api"
    timestamp: float = 0.0


def parse_sensor_payload(data: Any) -> SensorReading:
    """Xác thực JSON cảm biến (khóa tiếng Anh hoặc tiếng Việt) một cách nghiêm ngặt."""
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu cảm biến phải là đối tượng JSON")

    raw_temp = data.get("temperature", data.get("Nhiet do"))
    raw_hum = data.get("humidity", data.get("Do am"))
    raw_gas = data.get("gas", data.get("Gas"))
    values = (raw_temp, raw_hum, raw_gas)
    names = ("temperature", "humidity", "gas")

    for name, val in zip(names, values):
        if val is None:
            raise ValueError(f"Thiếu trường '{name}'")
        if isinstance(val, bool):
            raise ValueError(f"Trường '{name}' không được là boolean")

    try:
        temp, hum, gas = (float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("Giá trị cảm biến phải là số thực") from exc

    if not all(math.isfinite(v) for v in (temp, hum, gas)):
        raise ValueError("Giá trị cảm biến phải hữu hạn (không NaN/Inf)")
    if not 0.0 <= hum <= 100.0:
        raise ValueError("Độ ẩm phải nằm trong khoảng [0, 100]")
    if gas < 0.0:
        raise ValueError("Nồng độ khí không được âm")

    raw_ts = data.get("timestamp", 0.0)
    ts = float(raw_ts) if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) else 0.0
    return SensorReading(
        temperature=temp,
        humidity=hum,
        gas=gas,
        scenario=str(data.get("scenario", "api")),
        source=str(data.get("source", "api")),
        timestamp=ts,
    )


def fetch_sensor_data(config: AppConfig, timeout: tuple[float, float] = (1.0, 1.5)) -> SensorReading:
    """Lấy một mẫu cảm biến từ API cục bộ hoặc Firebase Realtime Database."""
    url = config.source_url
    params: dict[str, str] = {}
    if config.firebase_url:
        url = url.rstrip("/")
        if not url.endswith(".json"):
            url += ".json"
        if config.firebase_id_token:
            params["auth"] = config.firebase_id_token

    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return parse_sensor_payload(response.json())


@dataclass(frozen=True)
class ModelMetadata:
    model_type: str
    window: int
    horizon: int
    step_seconds: float
    offset: float
    scale: float
    test_mae_ppm: float
    test_rmse_ppm: float
    trained_at: str


class GasLSTMForecaster:
    """Bao bọc mô hình CPU gas_lstm_forecast.pt (torch.export hoặc TorchScript) cùng thông số chuẩn hóa."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        meta_path: Path = DEFAULT_META_PATH,
    ) -> None:
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        scale = float(raw_meta["scale"])
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("SCALE trong gas_lstm_metadata.json phải dương và hữu hạn")
        self.meta = ModelMetadata(
            model_type=str(raw_meta.get("model_type", "GasLSTM")),
            window=int(raw_meta["window"]),
            horizon=int(raw_meta["horizon"]),
            step_seconds=float(raw_meta.get("step_seconds", STEP_SECONDS)),
            offset=float(raw_meta["offset"]),
            scale=scale,
            test_mae_ppm=float(raw_meta.get("test_mae_ppm", 0.0)),
            test_rmse_ppm=float(raw_meta.get("test_rmse_ppm", 0.0)),
            trained_at=str(raw_meta.get("trained_at", "")),
        )
        try:
            # Đọc qua BytesIO để an toàn với đường dẫn Unicode trên Windows
            self._model = torch.export.load(io.BytesIO(model_path.read_bytes())).module()
        except Exception:
            if hasattr(torch.jit, "load"):
                self._model = torch.jit.load(str(model_path), map_location="cpu").eval()
            else:
                raise

    def predict(self, history: Sequence[float]) -> tuple[float, ...] | None:
        """Dự báo HORIZON bước kế tiếp (ppm). Trả None nếu chưa đủ WINDOW mẫu."""
        if len(history) < self.meta.window:
            return None
        seq = list(history)[-self.meta.window :]
        if any(not math.isfinite(v) or v < 0.0 for v in seq):
            raise ValueError("Chuỗi đầu vào LSTM chứa giá trị không hợp lệ")

        norm = ((np.asarray(seq, dtype=np.float32) - self.meta.offset) / self.meta.scale).reshape(
            1, self.meta.window, 1
        )
        with torch.inference_mode():
            pred_norm = self._model(torch.from_numpy(norm)).squeeze(0).cpu().numpy()

        if pred_norm.shape != (self.meta.horizon,):
            raise ValueError(f"Đầu ra LSTM sai kích thước: {pred_norm.shape}")

        results: list[float] = []
        for y in pred_norm:
            ppm = float(y) * self.meta.scale + self.meta.offset
            if not math.isfinite(ppm):
                raise ValueError("Đầu ra dự báo LSTM không hữu hạn")
            results.append(max(0.0, ppm))
        return tuple(results)


@dataclass(frozen=True)
class SensorStatus:
    level: str  # waiting | normal | early_warning | warning | error
    label: str
    detail: str = ""
    eta_seconds: int | None = None


def classify_scalar_status(value: float | None, limit: float, is_error: bool = False) -> SensorStatus:
    """Phân loại trạng thái cho nhiệt độ và độ ẩm."""
    if is_error:
        return SensorStatus(level="error", label="Mất dữ liệu")
    if value is None or not math.isfinite(value):
        return SensorStatus(level="waiting", label="Đang chờ")
    if value >= limit:
        return SensorStatus(level="warning", label="Cảnh báo")
    return SensorStatus(level="normal", label="Bình thường")


def classify_gas_status(
    value: float | None,
    forecast: Sequence[float] | None,
    limit: float = 400.0,
    step_seconds: float = STEP_SECONDS,
    is_error: bool = False,
) -> SensorStatus:
    """Phân loại 3 cấp cho khí thoát / khói pin dựa trên số đo và đuôi dự báo LSTM."""
    if is_error:
        return SensorStatus(level="error", label="Mất dữ liệu")
    if value is None or not math.isfinite(value):
        return SensorStatus(level="waiting", label="Đang chờ")
    if value >= limit:
        return SensorStatus(level="warning", label="Cảnh báo")
    if forecast:
        for idx, pred in enumerate(forecast, start=1):
            if math.isfinite(pred) and pred >= limit:
                eta = int(round(idx * step_seconds))
                return SensorStatus(
                    level="early_warning",
                    label="Cảnh báo sớm",
                    detail=f"Dự báo vượt ngưỡng ~{eta} s",
                    eta_seconds=eta,
                )
    return SensorStatus(level="normal", label="Bình thường")


def overall_status_level(*statuses: SensorStatus) -> str:
    """Lấy mức nghiêm trọng cao nhất trong 3 đại lượng."""
    if not statuses:
        return "waiting"
    return max(statuses, key=lambda st: _LEVEL_RANK.get(st.level, 0)).level


class LiveMaeTracker:
    """Đối chiếu dự báo bước +1 ở nhịp trước với số đo thực mới về để tính Live MAE."""

    def __init__(self, maxlen: int = 60) -> None:
        self._pending_pred: float | None = None
        self._abs_errors: deque[float] = deque(maxlen=maxlen)

    def reset(self) -> None:
        self._pending_pred = None

    def update(self, actual_gas: float, next_forecast: Sequence[float] | None) -> float | None:
        if self._pending_pred is not None and math.isfinite(actual_gas):
            self._abs_errors.append(abs(self._pending_pred - actual_gas))
        self._pending_pred = (
            float(next_forecast[0])
            if next_forecast and math.isfinite(next_forecast[0])
            else None
        )
        return self.value

    @property
    def value(self) -> float | None:
        if not self._abs_errors:
            return None
        return float(sum(self._abs_errors) / len(self._abs_errors))


class SessionCsvLogger:
    """Ghi nhật ký phiên giám sát ra logs/session_YYYYMMDD_HHMMSS.csv (UTF-8)."""

    def __init__(self, logs_dir: Path = DEFAULT_LOGS_DIR, started_at: datetime | None = None) -> None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = (started_at or datetime.now()).strftime("%Y%m%d_%H%M%S")
        self.path = logs_dir / f"session_{stamp}.csv"
        self._file = self.path.open("w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_HEADERS)
        self._file.flush()

    def write(
        self,
        timestamp: float,
        temperature: float,
        humidity: float,
        gas: float,
        forecast: Sequence[float] | None,
        status_level: str,
    ) -> None:
        next_1 = f"{forecast[0]:.2f}" if forecast else ""
        max_6 = f"{max(forecast):.2f}" if forecast else ""
        iso_time = datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")
        self._writer.writerow(
            (
                iso_time,
                f"{temperature:.2f}",
                f"{humidity:.2f}",
                f"{gas:.2f}",
                next_1,
                max_6,
                status_level,
            )
        )
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
