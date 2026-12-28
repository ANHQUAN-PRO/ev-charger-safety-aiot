import os
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
SENSORS_NODE = "/ev_charger/sensors.json"
CONTROLS_NODE = "/ev_charger/controls.json"
DEFAULT_TIMEOUT = (2.0, 3.0)


# Doc file .env dang KEY=VALUE va nap vao bien moi truong
def load_env(env_path=None):
    path = Path(env_path) if env_path else (BASE_DIR / ".env")
    if not path.is_file():
        return False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val
    return True


def _clean_url(raw_url):
    url = str(raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    for suffix in (SENSORS_NODE, CONTROLS_NODE, ".json"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError("URL Firebase phai bat dau bang https:// hoac http://")
    return url


# Lay cau hinh Firebase tu .env (ho tro ca FIREBASE_URL va FIREBASE_DB_URL)
def get_firebase_config(env_path=None):
    load_env(env_path)
    raw_url = os.getenv("FIREBASE_URL") or os.getenv("FIREBASE_DB_URL") or ""
    base_url = _clean_url(raw_url)
    token = os.getenv("FIREBASE_ID_TOKEN", "").strip()
    source = os.getenv("DATA_SOURCE", "auto").strip().lower()
    if source not in ("auto", "firebase", "local"):
        source = "auto"
    return base_url, token, source


def is_firebase_enabled(env_path=None):
    base_url, _, source = get_firebase_config(env_path)
    if source == "local":
        return False
    return bool(base_url)


# Chuyen JSON dieu khien ve dict chuan, tuong thich khoa cu charger_cutoff
def parse_controls(data):
    if data is None:
        return {"fan": False, "charging": True, "updated_by": "system", "timestamp": 0.0}
    if not isinstance(data, dict):
        raise ValueError("Du lieu dieu khien phai la JSON object")

    fan = data.get("fan", False)
    if not isinstance(fan, bool):
        raise ValueError("Truong fan phai la boolean")

    if "charging" in data:
        charging = data["charging"]
        if not isinstance(charging, bool):
            raise ValueError("Truong charging phai la boolean")
    elif "charger_cutoff" in data:
        cutoff = data["charger_cutoff"]
        if not isinstance(cutoff, bool):
            raise ValueError("Truong charger_cutoff phai la boolean")
        charging = not cutoff
    else:
        charging = True

    raw_ts = data.get("timestamp", 0.0)
    ts = float(raw_ts) if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) else 0.0
    return {
        "fan": fan,
        "charging": charging,
        "updated_by": str(data.get("updated_by", "unknown")),
        "timestamp": ts,
    }


def _resolve_auth(base_url, token):
    if base_url is None or token is None:
        cfg_url, cfg_token, _ = get_firebase_config()
        if base_url is None:
            base_url = cfg_url
        if token is None:
            token = cfg_token
    clean_base = _clean_url(base_url)
    if not clean_base:
        raise ValueError("Chua cau hinh URL Firebase")
    params = {"auth": token.strip()} if token.strip() else {}
    return clean_base, params


# Gui du lieu cam bien len /ev_charger/sensors.json
def send_sensor_data(payload, base_url=None, token=None, timeout=DEFAULT_TIMEOUT):
    url, params = _resolve_auth(base_url, token)
    resp = requests.put(url + SENSORS_NODE, params=params, json=payload, timeout=timeout)
    resp.raise_for_status()


# Doc du lieu cam bien tu /ev_charger/sensors.json
def get_sensor_data(base_url=None, token=None, timeout=DEFAULT_TIMEOUT):
    url, params = _resolve_auth(base_url, token)
    resp = requests.get(url + SENSORS_NODE, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# Doc trang thai dieu khien quat va sac tu /ev_charger/controls.json
def get_controls(base_url=None, token=None, timeout=DEFAULT_TIMEOUT):
    url, params = _resolve_auth(base_url, token)
    resp = requests.get(url + CONTROLS_NODE, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_controls(resp.json())


# Ghi trang thai dieu khien quat va sac len /ev_charger/controls.json
def send_controls(fan, charging, updated_by="dashboard", base_url=None, token=None, timeout=DEFAULT_TIMEOUT):
    url, params = _resolve_auth(base_url, token)
    payload = {
        "fan": bool(fan),
        "charging": bool(charging),
        "updated_by": str(updated_by or "dashboard"),
        "timestamp": round(time.time(), 3),
    }
    resp = requests.put(url + CONTROLS_NODE, params=params, json=payload, timeout=timeout)
    resp.raise_for_status()
    return payload
