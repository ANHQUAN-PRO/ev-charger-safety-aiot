"""Kết nối Firebase Realtime Database REST API cho hệ thống tủ sạc xe điện.

Tự nạp tệp .env cục bộ bằng thư viện chuẩn (không cần python-dotenv).
Không ghi cứng URL database, mật khẩu hay token vào mã nguồn.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

SENSORS_NODE = "/ev_charger/sensors.json"
CONTROLS_NODE = "/ev_charger/controls.json"
DEFAULT_TIMEOUT: tuple[float, float] = (2.0, 3.0)


def load_dotenv(env_path: Path, override: bool = False) -> bool:
    """Đọc tệp .env dạng KEY=VALUE đơn giản và đặt vào os.environ."""
    if not env_path.is_file():
        return False
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if override or key not in os.environ:
            os.environ[key] = val
    return True


def normalize_firebase_base_url(raw_url: str) -> str:
    """Chuẩn hóa URL gốc Firebase Realtime Database (bỏ hậu tố .json/node nếu có)."""
    url = raw_url.strip().rstrip("/")
    if not url:
        return ""
    for suffix in (SENSORS_NODE, CONTROLS_NODE, ".json"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError("FIREBASE_URL phải bắt đầu bằng https:// hoặc http://")
    return url


@dataclass(frozen=True)
class ControlState:
    fan: bool = False
    charging: bool = True
    updated_by: str = "system"
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fan": bool(self.fan),
            "charging": bool(self.charging),
            "updated_by": str(self.updated_by),
            "timestamp": round(float(self.timestamp), 3),
        }


def parse_control_payload(data: Any) -> ControlState:
    """Chuyển JSON từ nút /ev_charger/controls.json (hoặc /controls) sang ControlState.

    Hỗ trợ tương thích ngược khóa cũ 'charger_cutoff' -> charging = not charger_cutoff.
    """
    if data is None:
        return ControlState()
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu điều khiển phải là đối tượng JSON")

    fan_raw = data.get("fan", False)
    if not isinstance(fan_raw, bool):
        raise ValueError("Trường 'fan' phải là boolean")

    if "charging" in data:
        charging_raw = data["charging"]
        if not isinstance(charging_raw, bool):
            raise ValueError("Trường 'charging' phải là boolean")
        charging_val = charging_raw
    elif "charger_cutoff" in data:
        cutoff_raw = data["charger_cutoff"]
        if not isinstance(cutoff_raw, bool):
            raise ValueError("Trường 'charger_cutoff' phải là boolean")
        charging_val = not cutoff_raw
    else:
        charging_val = True

    raw_ts = data.get("timestamp", 0.0)
    ts = (
        float(raw_ts)
        if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool)
        else 0.0
    )
    return ControlState(
        fan=fan_raw,
        charging=charging_val,
        updated_by=str(data.get("updated_by", "unknown")),
        timestamp=ts,
    )


class FirebaseClient:
    """Client REST gọn nhẹ cho 2 nút /ev_charger/sensors.json và /ev_charger/controls.json."""

    def __init__(
        self,
        base_url: str,
        id_token: str = "",
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
        session: requests.Session | None = None,
    ) -> None:
        normalized = normalize_firebase_base_url(base_url)
        if not normalized:
            raise ValueError("FIREBASE_URL không được để trống")
        self._base_url = normalized
        self._id_token = id_token.strip()
        self._timeout = timeout
        self._session = session or requests.Session()

    def _params(self) -> dict[str, str]:
        return {"auth": self._id_token} if self._id_token else {}

    def _endpoint(self, node_path: str) -> str:
        return f"{self._base_url}{node_path}"

    def put_sensors(self, payload: dict[str, Any]) -> None:
        resp = self._session.put(
            self._endpoint(SENSORS_NODE),
            params=self._params(),
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()

    def get_sensors(self) -> Any:
        resp = self._session.get(
            self._endpoint(SENSORS_NODE),
            params=self._params(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def put_controls(self, state: ControlState) -> ControlState:
        stamped = ControlState(
            fan=bool(state.fan),
            charging=bool(state.charging),
            updated_by=state.updated_by or "dashboard",
            timestamp=state.timestamp if state.timestamp > 0 else time.time(),
        )
        resp = self._session.put(
            self._endpoint(CONTROLS_NODE),
            params=self._params(),
            json=stamped.to_dict(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return stamped

    def get_controls(self) -> ControlState:
        resp = self._session.get(
            self._endpoint(CONTROLS_NODE),
            params=self._params(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return parse_control_payload(resp.json())
