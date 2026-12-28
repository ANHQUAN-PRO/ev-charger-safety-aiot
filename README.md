# Hệ thống giám sát an toàn tủ sạc xe điện (AIoT)

Đồ án môn học **Cơ sở và Ứng dụng IoT - Khoa Điện - Điện tử, HCMUTE**  
**SV thực hiện:** Võ Anh Quân - MSSV: 24119180

Hệ thống mô phỏng phục vụ học tập với ngưỡng minh họa (`45 °C`, `80 %`, `400 ppm`), không thay thế thiết bị cảnh báo cháy nổ công nghiệp.

## Chức năng chính

- Giao diện PyQt5 nạp từ `ui/dashboard.ui` (`QGroupBox`, `QLCDNumber`, `QStatusBar`) kèm 3 đồ thị Matplotlib thời gian thực.
- Mô phỏng nhiệt độ, độ ẩm, khí thoát qua trang `/sim` với phản hồi vòng kín khi bật quạt hút khí hoặc ngắt sạc điện.
- Đồng bộ 2 chiều qua Firebase Realtime Database chu kỳ 2 giây (tự chuyển về API cục bộ nếu chưa cấu hình Firebase).
- Dự báo khí thoát `+12 s` (6 bước) bằng mô hình LSTM nạp sẵn từ `models/gas_lstm_forecast.pt` để cảnh báo sớm.
- Tự động ghi lịch sử đo ra tệp CSV trong `logs/`.

## Cấu trúc thư mục

```text
ev-charger-safety-aiot/
├── main.py              # Giao diện PyQt5, nạp LSTM, khởi chạy API và ghi CSV
├── sensor_api.py        # Server mô phỏng /sensors, /sim và phản hồi quạt/sạc
├── firebase_db.py       # Đọc .env và đồng bộ Firebase Realtime Database
├── train_lstm.py        # Script huấn luyện lại mô hình LSTM khi cần
├── ui/                  # Giao diện Qt Designer (dashboard.ui, resources.qrc)
├── models/              # Mô hình LSTM và metadata
├── assets/              # Logo, icon và ảnh minh họa
├── .env.example         # Mẫu biến môi trường
├── .gitignore
├── requirements.txt
└── README.md
```

## Cách cài đặt và chạy

1. Tạo `.venv` và cài thư viện:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

2. Sao chép `.env.example` thành `.env`, điền `FIREBASE_DB_URL` nếu dùng Firebase (để trống sẽ chạy API cục bộ).

3. Chạy `python main.py` hoặc mở `main.py` trên VS Code và bấm **Run Python File**.

## Hình ảnh giao diện

![Trạng thái bình thường](assets/dashboard_normal.png)

![Cảnh báo sớm LSTM](assets/dashboard_early_warning.png)
