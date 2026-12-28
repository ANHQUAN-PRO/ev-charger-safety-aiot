import json
import math
import os
import random
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
import requests

MODES = ("normal", "pre_fault", "spike", "fault_api")
SIM_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mô phỏng tủ sạc xe điện</title>
<style>*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;padding:14px;background:#f3f5f8;font-family:"Segoe UI",sans-serif;color:#162a3e}
.c{width:100%;max-width:480px;background:#fff;border:1px solid #dfe6ee;border-radius:12px;padding:18px;box-shadow:0 4px 14px #0001}
.h{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}h1{margin:0;font-size:17px}
#b{padding:3px 9px;border-radius:99px;font-size:12px;font-weight:600;background:#e7f6f0;color:#0a7f5a}#b.e{background:#fdecef;color:#c43445}
.bs{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-bottom:10px}button{border:1px solid #dfe6ee;background:#f8fafc;border-radius:7px;padding:8px 4px;font-weight:600;cursor:pointer}
button.a{color:#fff;background:#0a7f5a;border-color:#0a7f5a}button.a[data-m=pre_fault]{background:#b45309;border-color:#b45309}button.a[data-m=spike],button.a[data-m=fault_api]{background:#c43445;border-color:#c43445}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:7px}.x{background:#f8fafc;border:1px solid #dfe6ee;border-radius:7px;padding:9px;text-align:center}.x b{display:block;font-size:20px}.x span{font-size:12px;color:#5c7085}
.k{margin-top:10px;padding:8px;border-radius:7px;background:#f8fafc;border:1px solid #dfe6ee;font-size:12px;color:#475569;line-height:1.6}.e{color:#c43445}.ok{color:#0a7f5a;font-weight:600}.on{color:#0284c7;font-weight:600}</style></head>
<body><main class="c"><div class="h"><h1>Mô phỏng tủ sạc xe điện</h1><span id="b">API 200</span></div>
<div class="bs"><button data-m="normal">Bình thường</button><button data-m="pre_fault">Tiền sự cố</button><button data-m="spike">Đột biến</button><button data-m="fault_api">Ngắt API</button></div>
<div class="g"><div class="x"><span>Nhiệt độ (°C)</span><b id="vt">—</b></div><div class="x"><span>Độ ẩm (%)</span><b id="vh">—</b></div><div class="x"><span>Khí thoát (ppm)</span><b id="vg">—</b></div></div>
<div class="k"><div id="fb">Chế độ cục bộ</div><div id="ct">Quạt hút: TẮT | Sạc điện: ĐANG SẠC</div><div id="pr">Phản hồi: Không</div></div></main>
<script>function draw(s){let m=s.mode||"normal",c=s.sensors_http_status||200,dn=m==="fault_api"||c>=400,r=s.last_reading;
b.textContent="API "+c;b.className=dn?"e":"";document.querySelectorAll("button").forEach(x=>x.classList.toggle("a",x.dataset.m===m));
[["vt",r&&!dn?r.temperature.toFixed(1):"—"],["vh",r&&!dn?r.humidity.toFixed(1):"—"],["vg",r&&!dn?Math.round(r.gas):"—"]].forEach(([i,v])=>{let e=document.getElementById(i);e.textContent=v;e.className=dn?"e":""});
fb.textContent=s.firebase_enabled?(s.firebase_synced?"Firebase: Đã đồng bộ":"Firebase: "+s.firebase_status):"Chế độ cục bộ";fb.className=s.firebase_enabled?(s.firebase_synced?"ok":"e"):"";
let k=s.controls||{},f=!!k.fan,ch=k.charging!==false;ct.textContent="Quạt hút: "+(f?"BẬT":"TẮT")+" | Sạc điện: "+(ch?"ĐANG SẠC":"ĐÃ NGẮT");ct.className=!ch?"e":(f?"on":"ok");pr.textContent="Phản hồi: "+s.feedback_status}
async function poll(){try{let r=await fetch("/sim/status",{cache:"no-store"});if(r.ok)draw(await r.json())}catch(e){}}
document.querySelectorAll("button").forEach(x=>x.onclick=async()=>{await fetch("/sim/mode",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:x.dataset.m})});poll()});poll();setInterval(poll,2000);</script></body></html>"""

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))

def _fb_desc(c):
    f, ch = bool(c.get("fan")), bool(c.get("charging", True))
    if f and not ch:
        return "Ngắt sạc + Hút khí"
    if f:
        return "Đang hút khí xả nền"
    return "Đã ngắt sạc (hạ chậm)" if not ch else "Không"

# Quan ly kich ban mo phong va phan hoi quan tinh bac 1
class SimulatorState:
    def __init__(self, seed=None):
        self.lock = threading.Lock()
        self.rng = random.Random(seed)
        self.mode, self.step, self.weight, self.last_ts = "normal", 0, 0.0, None
        self.base, self.sim = [31.2, 58.5, 208.0], [31.2, 58.5, 208.0]
        self.ext, self.ext_ts = None, 0.0
        self.ctrl = {"fan": False, "charging": True, "updated_by": "system", "timestamp": 0.0}
        self.fb = (False, False, "Chế độ cục bộ")
        self.last = {"temperature": 31.2, "humidity": 58.5, "gas": 208.0, "scenario": "normal", "source": "simulator", "timestamp": time.time()}

    def set_mode(self, m):
        if m not in MODES:
            raise ValueError("Che do khong hop le")
        with self.lock:
            self.mode = m
            if m == "pre_fault":
                self.step = 0
            if m == "fault_api":
                self.ext = None

    def set_controls(self, c):
        with self.lock:
            self.ctrl = {
                "fan": bool(c.get("fan")),
                "charging": bool(c.get("charging", True)),
                "updated_by": str(c.get("updated_by", "api")),
                "timestamp": round(time.time(), 3),
            }
            return dict(self.ctrl)

    def push_ext(self, t, h, g):
        now = time.time()
        r = {"temperature": round(t, 2), "humidity": round(h, 2), "gas": round(g, 2), "scenario": "external", "source": "external", "timestamp": round(now, 3)}
        with self.lock:
            self.ext, self.ext_ts, self.last = dict(r), now, dict(r)
        return r

    def _raw(self):
        if self.mode == "pre_fault":
            p = min(1.0, self.step / 20.0)
            if self.ctrl["charging"]:
                self.step += 1
            return (
                34.0 + p * 13.5 + self.rng.uniform(-0.3, 0.3),
                _clamp(58.5 + p * 5.0 + self.rng.uniform(-0.6, 0.6), 0, 100),
                260.0 + p * 205.0 + self.rng.uniform(-2.5, 2.5),
            )
        if self.mode == "spike":
            return self.rng.uniform(48, 52), self.rng.uniform(79, 85), self.rng.uniform(490, 610)
        for i, (c, j, lo, hi) in enumerate(((31.5, 0.35, 30, 33), (58.5, 1.0, 55, 62), (210.0, 9.0, 180, 240))):
            self.base[i] = _clamp(self.base[i] + 0.18 * (c - self.base[i]) + self.rng.uniform(-j, j), lo, hi)
        return tuple(self.base)

    def _feedback(self, raw, dt):
        f, ch = self.ctrl["fan"], self.ctrl["charging"]
        if not f and ch:
            if self.weight <= 0.01:
                self.weight, self.sim = 0.0, list(raw)
                return raw
            d = math.exp(-dt / 6.0)
            self.weight *= d
            self.sim = [self.sim[i] + (1 - d) * (raw[i] - self.sim[i]) for i in range(3)]
        else:
            self.weight = 1.0
            if f and not ch:
                eq, tau = (28.5, 56.5, 185.0), (8.0, 10.0, 11.0)
            elif f:
                eq, tau = ((34.0, 58.0, 245.0), (12.0, 14.0, 15.0)) if self.mode == "spike" else ((29.0, 56.5, 190.0), (10.0, 12.0, 9.0))
            else:
                eq, tau = (min(raw[0], 32.0), min(raw[1], 60.0), min(raw[2], 290.0)), (16.0, 20.0, 32.0)
            jit = (0.08, 0.2, 1.5)
            self.sim = [self.sim[i] + (1 - math.exp(-dt / tau[i])) * (eq[i] - self.sim[i]) + self.rng.uniform(-jit[i], jit[i]) for i in range(3)]
        self.sim = [_clamp(self.sim[0], 24, 120), _clamp(self.sim[1], 35, 95), max(140.0, self.sim[2])]
        return tuple(self.sim)

    def read(self):
        now = time.time()
        with self.lock:
            if self.mode == "fault_api":
                return 503, {"error": "API tam ngat (503)", "scenario": "fault_api", "timestamp": round(now, 3)}
            if self.ext and now - self.ext_ts <= 10.0:
                self.last = dict(self.ext)
                return 200, dict(self.ext)
            self.ext = None
            dt = 2.0 if (not self.last_ts or now - self.last_ts < 0.25) else _clamp(now - self.last_ts, 0.5, 6.0)
            self.last_ts = now
            t, h, g = self._feedback(self._raw(), dt)
            self.last = {"temperature": round(t, 2), "humidity": round(h, 2), "gas": round(g, 2), "scenario": self.mode, "source": "simulator", "timestamp": round(now, 3)}
            return 200, dict(self.last)

    def status(self):
        with self.lock:
            return {
                "mode": self.mode,
                "sensors_http_status": 503 if self.mode == "fault_api" else 200,
                "last_reading": None if self.mode == "fault_api" else dict(self.last),
                "controls": dict(self.ctrl),
                "feedback_status": _fb_desc(self.ctrl),
                "firebase_enabled": self.fb[0],
                "firebase_synced": self.fb[1],
                "firebase_status": self.fb[2],
            }

def _make_handler(state, fb_url, fb_auth):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, data, ctype="application/json; charset=utf-8"):
            b = (data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/":
                self.send_response(302)
                self.send_header("Location", "/sim")
                self.end_headers()
            elif p == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif p == "/sim":
                self._send(200, SIM_HTML, "text/html; charset=utf-8")
            elif p == "/sim/status":
                self._send(200, state.status())
            elif p == "/sensors":
                c, d = state.read()
                self._send(c, d)
            elif p == "/controls":
                with state.lock:
                    self._send(200, dict(state.ctrl))
            elif p == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "Not found"})

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length", "0"))
                d = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if p == "/sim/mode":
                    state.set_mode(str(d.get("mode", "")).strip())
                    self._send(200, {"status": "ok"})
                elif p == "/sensors":
                    t, h, g = float(d["temperature"]), float(d["humidity"]), float(d["gas"])
                    if not all(math.isfinite(x) for x in (t, h, g)) or not (0 <= h <= 100) or g < 0:
                        raise ValueError("Invalid")
                    self._send(200, {"status": "ok", "reading": state.push_ext(t, h, g)})
                elif p == "/controls":
                    saved = state.set_controls(d)
                    if fb_url:
                        try:
                            requests.put(f"{fb_url}/ev_charger/controls.json", params=fb_auth, json=saved, timeout=2.5).raise_for_status()
                        except Exception:
                            pass
                    self._send(200, {"status": "ok", "controls": saved})
                else:
                    self._send(404, {"error": "Not found"})
            except Exception as e:
                self._send(400, {"error": str(e)})
    return Handler

# Dong bo cam bien va trang thai nut bam voi Firebase moi 2 giay
def _fb_loop(state, fb_url, fb_auth, stop):
    while not stop.is_set():
        ok, msg = True, "Đã đồng bộ"
        try:
            c, d = state.read()
            if c == 200:
                requests.put(f"{fb_url}/ev_charger/sensors.json", params=fb_auth, json=d, timeout=3).raise_for_status()
            else:
                msg = "Tạm ngắt (HTTP 503)"
        except Exception as e:
            ok, msg = False, f"Lỗi ({type(e).__name__})"
        try:
            r = requests.get(f"{fb_url}/ev_charger/controls.json", params=fb_auth, timeout=3)
            r.raise_for_status()
            if isinstance(r.json(), dict):
                state.set_controls(r.json())
        except Exception:
            ok = False
        with state.lock:
            state.fb = (True, ok, msg)
        stop.wait(2.0)

def start_server(port=8000, fb_url="", fb_token="", host="127.0.0.1", seed=None):
    if port > 0:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/sim/status", timeout=0.4) as r:
                if r.status == 200:
                    return None
        except Exception:
            pass
    fb_auth = {"auth": fb_token} if fb_token else {}
    state = SimulatorState(seed=seed)
    if fb_url:
        state.fb = (True, False, "Đang đồng bộ...")
    srv = ThreadingHTTPServer((host, port), _make_handler(state, fb_url, fb_auth))
    srv.daemon_threads = True
    srv.allow_reuse_address = True
    srv.sim_state = state
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    stop = threading.Event()
    if fb_url:
        threading.Thread(target=_fb_loop, args=(state, fb_url, fb_auth, stop), daemon=True).start()
    return srv, stop

def stop_server(info):
    if not info:
        return
    srv, stop = info
    stop.set()
    try:
        srv.shutdown()
        srv.server_close()
    except Exception:
        pass

if __name__ == "__main__":
    info = start_server(int(os.getenv("EV_API_PORT", "8000")))
    print("Mo trang mo phong tai: http://127.0.0.1:8000/sim")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_server(info)
