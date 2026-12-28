# Giám sát an toàn tủ sạc xe điện (AIoT)

- **Môn học:** Cơ sở và Ứng dụng IoTs (`MMH: ITFA436064`)
- **Đơn vị:** Bộ môn Kỹ thuật Máy tính – Viễn thông, HCMUTE
- **Sinh viên:** Võ Anh Quân — MSSV: `24119180`

Mô phỏng học tập với các ngưỡng minh họa (`45 °C`, `80 %`, `400 ppm`), không thay thế thiết bị công nghiệp.

## Chức năng chính
- Giao diện PyQt5 nạp từ `ui/dashboard.ui` (`QGroupBox`, `QLCDNumber`, 3 biểu đồ Matplotlib).
- Mô phỏng 3 cảm biến kèm trang điều khiển kịch bản `http://127.0.0.1:8000/sim`.
- Đồng bộ 2 chiều qua Firebase Realtime Database chu kỳ `2 s` (tự chạy cục bộ nếu thiếu `.env`).
- Phản hồi vòng kín khi bật quạt hút khí hoặc ngắt sạc điện.
- Dự báo khí thoát `+12 s` bằng mô hình LSTM nạp sẵn và ghi log CSV vào `logs/`.

## Cấu trúc thư mục
```text
ev-charger-safety-aiot/
├── main.py          # Giao diện PyQt5, nạp LSTM, Firebase, CSV
├── sensor_api.py    # API /sensors, /sim và phản hồi quạt/sạc
├── train_lstm.py    # Huấn luyện lại LSTM khi cần
├── ui/              # dashboard.ui, resources.qrc
├── models/          # gas_lstm_forecast.pt, gas_lstm_metadata.json
├── assets/          # Logo, icon và 5 ảnh trạng thái
├── .gitignore
├── requirements.txt
└── README.md
```

## Cài đặt và cách chạy
1. Tải code và mở bằng VS Code:
   ```powershell
   git clone https://github.com/ANHQUAN-PRO/ev-charger-safety-aiot.git
   cd ev-charger-safety-aiot
   code .
   ```
2. Tạo `.venv` và cài thư viện:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
3. Tạo tệp `.env` ở thư mục gốc (để trống nếu chạy cục bộ):
   ```ini
   FIREBASE_DB_URL=https://<ten-du-an>.firebasedatabase.app
   ```
4. **Cách mở và chạy:**
   - Mở `main.py` bấm **Run Python File** (hoặc `.\.venv\Scripts\python.exe main.py`) để bật cả Dashboard PyQt5 và trang `/sim`.
   - Mở `ui/dashboard.ui` bằng **Qt Designer** để xem/sửa giao diện.
   - Mô hình LSTM đã huấn luyện sẵn trong `models/`; chỉ chạy `python train_lstm.py` khi cần train lại.

## Các trạng thái hoạt động
1. **Bình thường** — 3 thông số an toàn, quạt `TẮT`, đang sạc, đuôi `LSTM (+12 s)` ổn định.
   ![Bình thường](assets/state_01_normal.png)
2. **Tiền sự cố** — khí `< 400 ppm` nhưng dự báo `LSTM (+12 s)` vượt ngưỡng, bật **Cảnh báo sớm**.
   ![Tiền sự cố](assets/state_02_early_warning.png)
3. **Đột biến** — thông số vượt ngưỡng, 3 ô LCD chuyển đỏ **Cảnh báo**.
   ![Đột biến](assets/state_03_fault.png)
4. **Phản hồi điều khiển** — bật quạt `ON` và ngắt sạc `OFF`, đồ thị và đuôi LSTM uốn giảm xuống.
   ![Phản hồi điều khiển](assets/state_04_feedback.png)
5. **Ngắt API** — `/sim` hiện `API 503`, Dashboard báo **Mất dữ liệu** / mất kết nối, giữ nguyên đồ thị cũ.
   ![Ngắt API](assets/state_05_disconnect.png)
