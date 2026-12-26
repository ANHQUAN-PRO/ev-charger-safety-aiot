"""Huấn luyện mô hình LSTM dự báo đa bước nồng độ khí thoát / khói pin (ppm).

Sinh dữ liệu chuỗi thời gian mô phỏng theo quy luật vật lý (nền ổn định, chu kỳ sạc,
đoạn leo dốc tiền sự cố, rò rỉ đột biến và hồi phục). Chia train/val/test theo đúng
thứ tự thời gian trước khi trượt cửa sổ để không rò rỉ tương lai.

Xuất:
- models/gas_lstm_forecast.pt (PyTorch torch.export CPU; thay thế TorchScript
  vì PyTorch 2.16+ đã gỡ API công khai torch.jit.script / torch.jit.load)
- models/gas_lstm_metadata.json
"""

from __future__ import annotations

import io
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
WINDOW = 12
HORIZON = 6
STEP_SECONDS = 2.0
EPISODES_TOTAL = 40
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 2e-3

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "gas_lstm_forecast.pt"
META_PATH = MODELS_DIR / "gas_lstm_metadata.json"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _generate_episode(rng: np.random.Generator, kind: str) -> np.ndarray:
    """Sinh một chuỗi 150 bước (5 phút) phản ánh hành vi thoát khí pin xe điện."""
    length = 150
    t = np.arange(length, dtype=np.float64)
    if kind == "normal":
        base = rng.uniform(195.0, 225.0)
        wave = rng.uniform(8.0, 18.0) * np.sin(2.0 * math.pi * t / rng.uniform(45.0, 80.0))
        series = base + wave + rng.normal(0.0, 3.5, size=length)
    elif kind == "pre_fault":
        start_val = rng.uniform(210.0, 265.0)
        peak_val = rng.uniform(445.0, 495.0)
        ramp_start = int(rng.integers(22, 42))
        ramp_len = int(rng.integers(18, 34))
        hold_len = int(rng.integers(24, 42))
        series = np.full(length, start_val, dtype=np.float64)
        ramp_end = ramp_start + ramp_len
        hold_end = min(length, ramp_end + hold_len)
        series[ramp_start:ramp_end] = np.linspace(start_val, peak_val, ramp_len)
        series[ramp_end:hold_end] = peak_val
        if hold_end < length:
            rec = np.arange(length - hold_end, dtype=np.float64)
            series[hold_end:] = start_val + (peak_val - start_val) * np.exp(-rec / rng.uniform(12.0, 20.0))
        series += 6.0 * np.sin(2.0 * math.pi * t / 50.0) + rng.normal(0.0, 3.0, size=length)
    elif kind == "cycle":
        base = rng.uniform(200.0, 250.0)
        amp = rng.uniform(35.0, 85.0)
        period = rng.uniform(50.0, 75.0)
        phase = rng.uniform(0.0, math.pi)
        series = base + amp * (0.5 + 0.5 * np.sin(2.0 * math.pi * t / period + phase))
        series += rng.normal(0.0, 3.5, size=length)
    else:  # spike
        start_val = rng.uniform(205.0, 255.0)
        peak_val = rng.uniform(500.0, 620.0)
        spike_at = int(rng.integers(30, 55))
        rise_len = int(rng.integers(5, 10))
        hold_len = int(rng.integers(18, 32))
        series = np.full(length, start_val, dtype=np.float64)
        rise_end = spike_at + rise_len
        hold_end = min(length, rise_end + hold_len)
        series[spike_at:rise_end] = np.linspace(start_val, peak_val, rise_len)
        series[rise_end:hold_end] = peak_val + rng.normal(0.0, 8.0, size=hold_end - rise_end)
        if hold_end < length:
            rec = np.arange(length - hold_end, dtype=np.float64)
            series[hold_end:] = start_val + (peak_val - start_val) * np.exp(-rec / rng.uniform(10.0, 18.0))
        series += rng.normal(0.0, 3.2, size=length)

    return np.clip(series, 80.0, 700.0).astype(np.float32)


def build_split_episodes(seed: int = SEED) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Tạo chuỗi theo khối thời gian; mỗi phân vùng train/val/test đều có đủ 4 dạng kịch bản."""
    rng = np.random.default_rng(seed)
    block_pattern = ("normal", "pre_fault", "cycle", "spike")
    episodes: list[np.ndarray] = []
    # 10 khối x 4 kịch bản = 40 tập (7 khối đầu train, 1.5 val, 1.5 test theo thứ tự thời gian)
    for _ in range(EPISODES_TOTAL // len(block_pattern)):
        for kind in block_pattern:
            episodes.append(_generate_episode(rng, kind))

    train_end = 28
    val_end = 34
    return episodes[:train_end], episodes[train_end:val_end], episodes[val_end:]


def make_windows(episodes: list[np.ndarray], offset: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Trượt cửa sổ (WINDOW -> HORIZON) bên trong từng episode để không nối ngang biên."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for ep in episodes:
        norm = (ep - offset) / scale
        limit = len(norm) - WINDOW - HORIZON + 1
        for i in range(limit):
            xs.append(norm[i : i + WINDOW].reshape(WINDOW, 1))
            ys.append(norm[i + WINDOW : i + WINDOW + HORIZON])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class GasLSTM(nn.Module):
    """Mạng LSTM dự báo đa bước nồng độ khí thoát / khói pin (1, 12, 1) -> (1, 6)."""

    def __init__(self, hidden_size: int = 48, horizon: int = HORIZON) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def train_model() -> dict[str, object]:
    started = time.perf_counter()
    set_seed(SEED)
    torch.set_num_threads(max(1, min(4, os_cpu_count())))

    train_eps, val_eps, test_eps = build_split_episodes(SEED)
    train_concat = np.concatenate(train_eps)
    offset = float(train_concat.mean())
    scale = float(train_concat.std())

    x_train, y_train = make_windows(train_eps, offset, scale)
    x_val, y_val = make_windows(val_eps, offset, scale)
    x_test, y_test = make_windows(test_eps, offset, scale)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_x_t = torch.from_numpy(x_val)
    val_y_t = torch.from_numpy(y_val)
    test_x_t = torch.from_numpy(x_test)

    model = GasLSTM(hidden_size=48, horizon=HORIZON)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item()) * len(bx)

        model.eval()
        with torch.inference_mode():
            val_loss = float(criterion(model(val_x_t), val_y_t).item())
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
            train_loss = running / len(x_train)
            print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f}")

    if best_state is None:
        raise RuntimeError("Không lưu được trọng số tốt nhất trong quá trình huấn luyện")
    model.load_state_dict(best_state)
    model.eval()

    with torch.inference_mode():
        pred_norm = model(test_x_t).numpy()
    pred_ppm = np.maximum(0.0, pred_norm * scale + offset)
    true_ppm = np.maximum(0.0, y_test * scale + offset)

    errors = pred_ppm - true_ppm
    test_mae = float(np.mean(np.abs(errors)))
    test_rmse = float(np.sqrt(np.mean(np.square(errors))))
    step_mae = [round(float(np.mean(np.abs(errors[:, s]))), 3) for s in range(HORIZON)]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    example_input = torch.zeros((1, WINDOW, 1), dtype=torch.float32)
    exported = torch.export.export(model, (example_input,))
    # Dùng BytesIO để tránh lỗi đường dẫn Unicode (ví dụ "Năm 3") trong C++ PyTorchFileWriter
    buf = io.BytesIO()
    torch.export.save(exported, buf)
    MODEL_PATH.write_bytes(buf.getvalue())

    # Kiểm chứng mô hình torch.export tải lại khớp với đầu ra gốc
    reloaded = torch.export.load(io.BytesIO(MODEL_PATH.read_bytes())).module()
    sample = test_x_t[:1]
    with torch.inference_mode():
        orig_out = model(sample).numpy()
        exp_out = reloaded(sample).numpy()
    max_diff = float(np.max(np.abs(orig_out - exp_out)))
    if not math.isfinite(max_diff) or max_diff > 1e-4:
        raise RuntimeError(f"Sai lệch mô hình torch.export quá lớn: {max_diff}")

    elapsed = time.perf_counter() - started
    meta: dict[str, object] = {
        "model_type": f"GasLSTM (PyTorch {torch.__version__} torch.export CPU)",
        "window": WINDOW,
        "horizon": HORIZON,
        "step_seconds": STEP_SECONDS,
        "offset": round(offset, 6),
        "scale": round(scale, 6),
        "test_mae_ppm": round(test_mae, 3),
        "test_rmse_ppm": round(test_rmse, 3),
        "step_mae_ppm": step_mae,
        "best_val_loss": round(best_val_loss, 6),
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "seed": SEED,
        "train_seconds": round(elapsed, 2),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Huấn luyện trên dữ liệu chuỗi thời gian mô phỏng học tập AIoT "
            "(tủ sạc xe điện). Chỉ dùng minh họa, không thay thế cảm biến hay "
            "hệ thống cảnh báo cháy nổ công nghiệp."
        ),
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nHoàn tất huấn luyện LSTM:")
    print(f"  Thời gian: {elapsed:.2f} s")
    print(f"  OFFSET={offset:.4f} | SCALE={scale:.4f}")
    print(f"  Test MAE:  {test_mae:.3f} ppm")
    print(f"  Test RMSE: {test_rmse:.3f} ppm")
    print(f"  MAE từng bước (+2..+12s): {step_mae}")
    print(f"  Đã lưu: {MODEL_PATH}")
    print(f"  Đã lưu: {META_PATH}")
    return meta


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 2


if __name__ == "__main__":
    train_model()
