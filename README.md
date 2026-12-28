# Giám sát an toàn tủ sạc xe điện (AIoT)

Cơ sở và Ứng dụng IoT (HCMUTE) — **Võ Anh Quân (24119180)**. Hệ thống mô phỏng học tập (ngưỡng `45 °C`, `80 %`, `400 ppm`).

## Chức năng
- Giao diện PyQt5 nạp từ `ui/dashboard.ui` (`QLCDNumber`, `QGroupBox`, 3 đồ thị Matplotlib).
- Mô phỏng 3 cảm biến tại `/sim` với phản hồi vòng kín khi bật quạt hút / ngắt sạc.
- Đồng bộ 2 chiều Firebase Realtime Database chu kỳ 2 s (tự chạy cục bộ nếu thiếu `.env`).
- Dự báo khí thoát `+12 s` bằng mô hình LSTM nạp sẵn và tự ghi log CSV vào `logs/`.

## Cấu trúc
```text
main.py  sensor_api.py  train_lstm.py
ui/  models/  assets/  requirements.txt  README.md
```

## Cài đặt & chạy
1. `py -3.12 -m venv .venv` rồi cài `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` và `torch` CPU.
2. Tạo `.env` với 1 dòng `FIREBASE_DB_URL=...` (để trống nếu chạy cục bộ).
3. Chạy `python main.py` trên VS Code.

## Giao diện
![Bình thường](assets/dashboard_normal.png)
![Cảnh báo sớm](assets/dashboard_early_warning.png)
