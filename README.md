# Hệ thống giám sát an toàn tủ sạc xe điện (AIoT)

Đồ án mô phỏng học tập bằng Python gồm máy chủ API cục bộ, mô hình LSTM dự báo đa bước nồng độ khí thoát / khói pin và giao diện dashboard Tkinter + Matplotlib sắc nét trên Windows High-DPI.

> **Lưu ý phạm vi:** Đây là hệ thống mô phỏng phục vụ học tập môn học AIoT. Các ngưỡng cảnh báo (`45 °C`, `80 %`, `400 ppm`) chỉ mang tính minh họa, không thay thế cảm biến hay thiết bị cảnh báo cháy nổ công nghiệp.

## Giao diện minh họa

### Trạng thái bình thường
![Dashboard bình thường](assets/dashboard_normal.png)

### Cảnh báo sớm từ dự báo LSTM (+12 s)
![Dashboard cảnh báo sớm](assets/dashboard_early_warning.png)

### Trang điều khiển kịch bản `/sim`
![Trang điều khiển kịch bản](assets/simulator_panel.png)

## Tính năng chính

- **Giám sát 3 đại lượng theo thời gian thực (chu kỳ 2 s):** nhiệt độ khoang sạc (`°C`), độ ẩm khoang sạc (`%`) và khí thoát / khói pin (`ppm`), hiển thị cùng đường ngưỡng tham chiếu trên từng đồ thị.
- **Dự báo đa bước bằng mô hình LSTM thật (PyTorch CPU):** nhận cửa sổ `12` mẫu (`24 s`), dự báo trước `6` bước (`+12 s`), vẽ đuôi nét đứt màu tím kèm dải sai số mờ `± Test MAE`.
- **Cảnh báo 3 cấp:**
  - Xanh (`Bình thường`): giá trị hiện tại và dự báo đều dưới ngưỡng.
  - Vàng (`Cảnh báo sớm`): nồng độ khí hiện tại `< 400 ppm` nhưng giá trị dự báo trong `6` bước tới `>= 400 ppm` (kèm ước tính thời gian vượt ngưỡng `~X s`).
  - Đỏ (`Cảnh báo` hoặc `Mất dữ liệu`): vượt ngưỡng trực tiếp hoặc API trả lỗi/mất kết nối (giữ nguyên lịch sử đồ thị cũ, không bịa số).
- **API mô phỏng cục bộ (`ev_monitor/sensor_api.py`):** viết hoàn toàn bằng thư viện chuẩn Python, hỗ trợ 4 kịch bản tại `http://127.0.0.1:8000/sim` (`normal`, `pre_fault`, `spike`, `fault_api` trả HTTP `503`) và nhận dữ liệu ngoài qua `POST /sensors` (tự quay về mô phỏng nếu quá 10 giây không có gói mới).
- **Ghi nhật ký CSV tự động:** lưu UTF-8 vào `logs/session_YYYYMMDD_HHMMSS.csv` chạy ngầm (không làm rối thanh chân trang).
- **Tối ưu Windows 11 High-DPI:** bật Per-Monitor DPI Awareness, đồng bộ 1:1 theo pixel thực của Tk Canvas, mặc định mở phóng to toàn màn hình (`zoomed`) và co giãn mượt về `920×580`.
- **Tự động điều phối 1 chạm:** `start_monitor.bat` gọi `ev_monitor/launcher.py` để tắt êm server cũ qua `POST /sim/shutdown`, chạy nền ẩn cửa sổ, mở trình duyệt `/sim`, mở Dashboard và tự dọn tiến trình sạch khi đóng cửa sổ.

## Endpoint API

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/sensors` | Trả JSON `temperature`, `humidity`, `gas`, `scenario`, `source`, `timestamp` (trả HTTP `503` khi bật `fault_api`). |
| `POST` | `/sensors` | Nhận dữ liệu đẩy từ nguồn ngoài (giới hạn 16 KB, từ chối `bool`/`NaN`/`Inf`, tự quay lại kịch bản sau 10 s). |
| `GET` | `/sim` | Trang web điều khiển 4 kịch bản mô phỏng. |
| `GET` | `/sim/status` | Trạng thái mô phỏng hiện tại (luôn trả HTTP `200`). |
| `POST` | `/sim/mode` | Đổi chế độ mô phỏng (`normal`, `pre_fault`, `spike`, `fault_api`). |
| `POST` | `/sim/shutdown` | Tắt êm server cục bộ (chỉ chấp nhận từ loopback `127.0.0.1` / `::1`). |
| `GET` | `/health` | Kiểm tra nhanh trạng thái máy chủ. |

Ví dụ payload JSON cho `POST /sensors` (dùng khi kết nối phần cứng như ESP32 hoặc script ngoài):

```json
{
  "temperature": 32.5,
  "humidity": 60.0,
  "gas": 250.0
}
```

## Mô hình LSTM & kết quả đánh giá

Dữ liệu từ `models/gas_lstm_metadata.json` (huấn luyện trên 40 chuỗi thời gian mô phỏng theo quy luật vật lý, chia train/val/test đúng thứ tự thời gian trước khi trượt cửa sổ để tránh rò rỉ tương lai):

| Thông số | Giá trị |
|---|---|
| Kiến trúc | `GasLSTM` (`LSTM(1, 48)` → `Linear(48, 32)` → `ReLU` → `Linear(32, 6)`) |
| Định dạng xuất | `models/gas_lstm_forecast.pt` (`PyTorch 2.16.0+cpu torch.export`) |
| `WINDOW` | `12` mẫu (`24 s`) |
| `HORIZON` | `6` bước (`+12 s`) |
| `OFFSET` / `SCALE` | `279.755646` / `94.072388` |
| Mẫu train / val / test | `3724` / `798` / `798` |
| Seed / Thời gian train | `42` / `9.4 s` (CPU) |
| **Test MAE** | **`9.528 ppm`** |
| **Test RMSE** | **`22.084 ppm`** |

Sai số tuyệt đối trung bình theo từng bước dự báo (`step_mae_ppm`):

| Bước | +2 s | +4 s | +6 s | +8 s | +10 s | +12 s |
|---|---:|---:|---:|---:|---:|---:|
| MAE (ppm) | `5.253` | `6.528` | `7.926` | `10.044` | `12.427` | `14.991` |

## Cài đặt và sử dụng trên Windows

### 1. Tạo môi trường ảo và cài thư viện

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Chạy nhanh 1 chạm

Bấm đúp tệp **`start_monitor.bat`** tại thư mục gốc repository. Script sẽ tự khởi chạy API nền, mở `http://127.0.0.1:8000/sim` trên trình duyệt, mở Dashboard giám sát và tắt êm API khi bạn đóng Dashboard.

### 3. Chạy từng thành phần (tùy chọn)

```powershell
# Cửa sổ 1: API & trang mô phỏng /sim
.\.venv\Scripts\python.exe -m ev_monitor.sensor_api

# Cửa sổ 2: Dashboard Tkinter
.\.venv\Scripts\python.exe -m ev_monitor.dashboard
```

Có thể ghi đè cấu hình bằng biến môi trường theo mẫu `.env.example` (`EV_API_URL`, `FIREBASE_URL`, `FIREBASE_ID_TOKEN`, `STUDENT_LABEL`). Không ghi token thật vào mã nguồn hay log.

### 4. Huấn luyện lại mô hình LSTM

```powershell
.\.venv\Scripts\python.exe -m ev_monitor.train_gas_lstm
```

### 5. Chạy bộ kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Cấu trúc thư mục

```text
ev-charger-safety-aiot/
├── ev_monitor/
│   ├── __init__.py
│   ├── monitor_engine.py        # Cấu hình, validation, nạp/suy luận LSTM, cảnh báo 3 cấp, Live MAE, CSV logger
│   ├── sensor_api.py            # API HTTP cục bộ, trang /sim tối giản, /sim/shutdown
│   ├── dashboard.py             # Giao diện Tkinter + Matplotlib High-DPI
│   ├── launcher.py              # Trình điều phối sensor_api + /sim + dashboard
│   └── train_gas_lstm.py        # Huấn luyện GasLSTM trên PyTorch CPU -> torch.export
├── models/
│   ├── gas_lstm_forecast.pt     # Trọng số/đồ thị mô hình LSTM đã huấn luyện
│   └── gas_lstm_metadata.json   # Thông số chuẩn hóa và MAE/RMSE thực tế
├── tests/
│   └── test_ev_monitor.py       # Bộ kiểm thử tự động (unittest)
├── assets/
│   ├── dashboard_normal.png
│   ├── dashboard_early_warning.png
│   └── simulator_panel.png
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── start_monitor.bat
```

## Tác giả & Giấy phép

- **Tác giả:** Võ Anh Quân - 24119180
- **Giấy phép:** MIT ([LICENSE](LICENSE))
