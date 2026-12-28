import io
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED, WINDOW, HORIZON, STEP_S = 42, 12, 6, 2.0
MODELS = Path(__file__).resolve().parent / "models"

def make_episode(rng, kind):
    n, t = 150, np.arange(150, dtype=np.float64)
    if kind == "normal":
        s = rng.uniform(195, 225) + rng.uniform(8, 18) * np.sin(2 * math.pi * t / rng.uniform(45, 80)) + rng.normal(0, 3.5, n)
    elif kind == "cycle":
        s = rng.uniform(200, 250) + rng.uniform(35, 85) * (0.5 + 0.5 * np.sin(2 * math.pi * t / rng.uniform(50, 75) + rng.uniform(0, math.pi))) + rng.normal(0, 3.5, n)
    else:
        pf = kind == "pre_fault"
        lo = rng.uniform(210, 265) if pf else rng.uniform(205, 255)
        hi = rng.uniform(445, 495) if pf else rng.uniform(500, 620)
        st = int(rng.integers(22, 42) if pf else rng.integers(30, 55))
        rs = int(rng.integers(18, 34) if pf else rng.integers(5, 10))
        hd = int(rng.integers(24, 42) if pf else rng.integers(18, 32))
        s = np.full(n, lo, dtype=np.float64)
        s[st:st + rs] = np.linspace(lo, hi, rs)
        end = min(n, st + rs + hd)
        s[st + rs:end] = hi
        if end < n:
            s[end:] = lo + (hi - lo) * np.exp(-np.arange(n - end) / rng.uniform(10, 20))
        s += rng.normal(0, 3.2, n)
    return np.clip(s, 80.0, 700.0).astype(np.float32)

def make_windows(eps, off, sc):
    xs, ys = [], []
    for ep in eps:
        nm = (ep - off) / sc
        for i in range(len(nm) - WINDOW - HORIZON + 1):
            xs.append(nm[i:i + WINDOW].reshape(WINDOW, 1))
            ys.append(nm[i + WINDOW:i + WINDOW + HORIZON])
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)

# Mang LSTM du bao 6 buoc (+12 s) tu 12 buoc qua khu
class GasLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 48, batch_first=True)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, HORIZON))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])

def train_model():
    t0 = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    rng = np.random.default_rng(SEED)
    eps = [make_episode(rng, k) for _ in range(10) for k in ("normal", "pre_fault", "cycle", "spike")]
    tr, va, te = eps[:28], eps[28:34], eps[34:]
    cat = np.concatenate(tr)
    off, sc = float(cat.mean()), float(cat.std())
    x_tr, y_tr = make_windows(tr, off, sc)
    x_va, y_va = make_windows(va, off, sc)
    x_te, y_te = make_windows(te, off, sc)
    ld = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), 64, shuffle=True)
    vx, vy, tx = torch.from_numpy(x_va), torch.from_numpy(y_va), torch.from_numpy(x_te)

    m, fn = GasLSTM(), nn.SmoothL1Loss()
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    best, state = float("inf"), None
    for ep in range(1, 41):
        m.train()
        for bx, by in ld:
            opt.zero_grad()
            loss = fn(m(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.inference_mode():
            vl = float(fn(m(vx), vy).item())
        sch.step(vl)
        if vl < best:
            best = vl
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if ep in (1, 10, 20, 30, 40):
            print(f"Epoch {ep:02d}/40 | val={vl:.5f}")

    m.load_state_dict(state)
    m.eval()
    with torch.inference_mode():
        err = np.maximum(0.0, m(tx).numpy() * sc + off) - np.maximum(0.0, y_te * sc + off)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    MODELS.mkdir(exist_ok=True)
    buf = io.BytesIO()
    torch.export.save(torch.export.export(m, (torch.zeros((1, WINDOW, 1)),)), buf)
    (MODELS / "gas_lstm_forecast.pt").write_bytes(buf.getvalue())
    meta = {
        "model_type": f"GasLSTM (PyTorch {torch.__version__} torch.export CPU)",
        "window": WINDOW, "horizon": HORIZON, "step_seconds": STEP_S,
        "offset": round(off, 6), "scale": round(sc, 6),
        "test_mae_ppm": round(mae, 3), "test_rmse_ppm": round(rmse, 3),
        "step_mae_ppm": [round(float(np.mean(np.abs(err[:, s]))), 3) for s in range(HORIZON)],
        "best_val_loss": round(best, 6), "train_samples": len(x_tr), "val_samples": len(x_va),
        "test_samples": len(x_te), "seed": SEED, "train_seconds": round(time.perf_counter() - t0, 2),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    (MODELS / "gas_lstm_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Xong! MAE={mae:.3f} ppm | RMSE={rmse:.3f} ppm")

if __name__ == "__main__":
    train_model()
