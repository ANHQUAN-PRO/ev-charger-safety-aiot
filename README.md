# Hệ thống giám sát an toàn tủ sạc xe điện (AIoT)

Đồ án mô phỏng học tập bằng Python gồm giao diện desktop **PyQt5**, đồng bộ 2 chiều qua **Firebase Realtime Database**, máy chủ API cục bộ kèm trang điều khiển kịch bản `/sim`, và mô hình **LSTM** dự báo đa bước nồng độ khí thoát / khói pin.

> **Lưu ý phạm vi:** Đây là hệ thống mô phỏng phục vụ học tập môn học IoT/AIoT. Các ngưỡng cảnh báo (`45 °C`, `80 %`, `400 ppm`) chỉ mang tính minh họa, không thay thế cảm biến hay thiết bị cảnh báo cháy nổ công nghiệp.

## Giao diện minh họa

### Cảnh báo sớm LSTM (+12 s) và điều khiển thiết bị qua Firebase
![Dashboard cảnh báo sớm](assets/dashboard_early_warning.png)

### Trạng thái vận hành bình thường
![Dashboard bình thường](assets/dashboard_normal.png)

### Trang điều khiển kịch bản `/sim` đồng bộ Firebase
![Trang điều khiển kịch bản](assets/simulator_panel.png)

### Kết quả kiểm thử tự động & đánh giá mô hình
![Kết quả kiểm thử](assets/test_verification.png)

## Tính năng chính

- **Giao diện PyQt5 thiết kế bằng Qt Designer (`ui/dashboard.ui`):** sử dụng `QGroupBox`, `QLCDNumber`, `QPushButton`, `QStatusBar` chuẩn và nạp trực tiếp qua `PyQt5.uic.loadUi()`; header trắng 3 cột gồm logo HCM-UTE (render 1:1 theo `devicePixelRatioF()`, ưu tiên SVG nếu có), thông tin trường/khoa/môn học và họ tên/MSSV sinh viên; nhúng 3 đồ thị Matplotlib qua `FigureCanvasQTAgg` tự cân lề theo kích thước cửa sổ, mặc định mở phóng to toàn màn hình (`showMaximized()`), tách luồng mạng nền để không đơ giao diện.
- **Đồng bộ 2 chiều Firebase Realtime Database & phản hồi vòng kín:**
  - `/ev_charger/sensors.json`: máy chủ `ev_monitor/sensor_api.py` đẩy số đo mới mỗi 2 giây (trừ khi bật kịch bản `fault_api`).
  - `/ev_charger/controls.json`: 2 ô điều khiển `Quạt hút khí` (`fan`) và `Sạc điện` (`charging`, tương thích ngược `charger_cutoff`) kèm 4 icon trạng thái PNG `ON`/`OFF` riêng trong `assets/devices/`.
  - **Phản hồi vật lý vòng kín:** khi bật `Quạt hút khí` hoặc ngắt `Sạc điện`, mô hình quán tính bậc 1 kéo nhiệt độ, độ ẩm và khí thoát giảm mượt dần (ngắt sạc giúp kìm đà tăng, kết hợp quạt kéo khí từ vùng đột biến xuống dưới `400 ppm` sau khoảng `4–8` chu kỳ) để đuôi dự báo LSTM `+12 s` phản ánh rõ xu hướng hạ.
- **Dự báo đa bước bằng mô hình LSTM thật (PyTorch CPU):** nhận cửa sổ `12` mẫu (`24 s`), dự báo trước `6` bước (`+12 s`), vẽ đuôi nét đứt màu tím kèm dải sai số `± Test MAE`.
- **Cảnh báo 3 cấp:**
  - Xanh (`Bình thường`): giá trị hiện tại và dự báo đều dưới ngưỡng.
  - Vàng (`Cảnh báo sớm`): nồng độ khí hiện tại `< 400 ppm` nhưng giá trị dự báo trong `6` bước tới `>= 400 ppm` (kèm ước tính thời gian vượt ngưỡng `~X s`).
  - Đỏ (`Cảnh báo` hoặc `Mất dữ liệu`): vượt ngưỡng trực tiếp hoặc mất kết nối (giữ nguyên lịch sử đồ thị cũ, không bịa số).
- **Ghi nhật ký CSV tự động:** lưu UTF-8 vào `logs/session_YYYYMMDD_HHMMSS.csv` chạy ngầm.
- **Tự động điều phối 1 chạm:** `start_monitor.bat` gọi `ev_monitor/launcher.py` để tắt êm server cũ qua `POST /sim/shutdown`, chạy nền ẩn cửa sổ, mở trình duyệt `/sim`, mở Dashboard PyQt5 và tự dọn tiến trình sạch khi đóng cửa sổ.

## Endpoint API cục bộ

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| `GET` | `/sensors` | Trả JSON `temperature`, `humidity`, `gas`, `scenario`, `source`, `timestamp` (HTTP `503` khi bật `fault_api`). |
| `POST` | `/sensors` | Nhận dữ liệu đẩy từ nguồn ngoài (ESP32 hoặc script kiểm thử; tự quay lại kịch bản sau 10 s). |
| `GET` / `POST` | `/controls` | Đọc hoặc cập nhật trạng thái 2 thiết bị `fan`, `charging` (`bool`; hỗ trợ đọc khóa cũ `charger_cutoff`). |
| `GET` | `/sim` | Trang web điều khiển 4 kịch bản mô phỏng và xem trạng thái đồng bộ Firebase. |
| `GET` | `/sim/status` | Trạng thái mô phỏng, kết nối Firebase và thiết bị điều khiển (luôn trả HTTP `200`). |
| `POST` | `/sim/mode` | Đổi chế độ mô phỏng (`normal`, `pre_fault`, `spike`, `fault_api`). |
| `POST` | `/sim/shutdown` | Tắt êm server cục bộ (chỉ chấp nhận từ loopback `127.0.0.1` / `::1`). |
| `GET` | `/health` | Kiểm tra nhanh trạng thái máy chủ. |

Ví dụ payload JSON cho `POST /sensors`:

```json
{
  "temperature": 32.5,
  "humidity": 60.0,
  "gas": 250.0
}
```

Ví dụ payload JSON cho nút `/ev_charger/controls.json` (`POST /controls`):

```json
{
  "fan": true,
  "charging": true,
  "updated_by": "dashboard"
}
```

## Mô hình LSTM & kết quả đánh giá

Thông số trích từ `models/gas_lstm_metadata.json` (huấn luyện trên 40 chuỗi thời gian mô phỏng theo quy luật vật lý, chia train/val/test đúng thứ tự thời gian trước khi trượt cửa sổ để tránh rò rỉ tương lai):

| Thông số | Giá trị |
|---|---|
| Kiến trúc | `GasLSTM` (`LSTM(1, 48)` → `Linear(48, 32)` → `ReLU` → `Linear(32, 6)`) |
| Định dạng xuất | `models/gas_lstm_forecast.pt` (`PyTorch 2.16.0+cpu torch.export`) |
| `WINDOW` / `HORIZON` | `12` mẫu (`24 s`) / `6` bước (`+12 s`) |
| `OFFSET` / `SCALE` | `279.755646` / `94.072388` |
| Mẫu train / val / test | `3724` / `798` / `798` |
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

### 2. Cấu hình Firebase (tùy chọn)

Sao chép `.env.example` thành `.env` (tệp `.env` đã được bỏ qua trong `.gitignore`, không đưa lên GitHub) và điền `FIREBASE_URL`:

```ini
DATA_SOURCE=auto
FIREBASE_URL=https://YOUR-PROJECT-default-rtdb.asia-southeast1.firebasedatabase.app
FIREBASE_ID_TOKEN=
```

Nếu để trống `FIREBASE_URL` hoặc đặt `DATA_SOURCE=local`, hệ thống tự chạy hoàn toàn cục bộ qua API `127.0.0.1:8000`.

### 3. Chạy nhanh 1 chạm

Bấm đúp tệp **`start_monitor.bat`** tại thư mục gốc repository. Script sẽ khởi chạy `ev_monitor/sensor_api.py` chạy nền, mở trang `http://127.0.0.1:8000/sim`, mở Dashboard PyQt5 và tự tắt êm server khi đóng cửa sổ.

### 4. Chạy kiểm thử tự động

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 5. Huấn luyện lại mô hình LSTM

```powershell
.\.venv\Scripts\python.exe -m ev_monitor.train_gas_lstm
```

## Cấu trúc thư mục

```text
ev-charger-safety-aiot/
├── ev_monitor/
│   ├── __init__.py
│   ├── firebase_client.py       # Kết nối Firebase Realtime DB REST API & nạp .env
│   ├── monitor_engine.py        # Cấu hình, validation, nạp/suy luận LSTM, cảnh báo 3 cấp, CSV logger
│   ├── sensor_api.py            # API HTTP cục bộ, /controls, /sim đồng bộ Firebase, /sim/shutdown
│   ├── dashboard.py             # Nạp trực tiếp ui/dashboard.ui + nhúng 3 đồ thị Matplotlib High-DPI
│   ├── launcher.py              # Trình điều phối sensor_api + /sim + dashboard
│   └── train_gas_lstm.py        # Huấn luyện GasLSTM trên PyTorch CPU -> torch.export
├── ui/
│   ├── dashboard.ui             # Giao diện Qt Designer (QGroupBox, QLCDNumber, QStatusBar)
│   └── resources.qrc            # Khai báo tài nguyên ảnh tương đối (logo HCM-UTE & icon thiết bị)
├── models/
│   ├── gas_lstm_forecast.pt
│   └── gas_lstm_metadata.json
├── tests/
│   └── test_ev_monitor.py
├── assets/
│   ├── sensors/
│   │   ├── temp_icon.png
│   │   ├── hum_icon.png
│   │   └── gas_icon.png
│   ├── devices/
│   │   ├── fan_off.png
│   │   ├── fan_on.png
│   │   ├── charger_on.png
│   │   └── charger_off.png
│   ├── logo_hcmute.png
│   ├── dashboard_normal.png
│   ├── dashboard_early_warning.png
│   ├── simulator_panel.png
│   └── test_verification.png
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
