# Kịch bản demo báo cáo 05/12/2026

Đã kiểm tra ngày 04/12: 47/47 test pass, app chạy được với video mẫu (khoảng 10 FPS khi chạy kèm server, pose ~46 ms/frame) và báo ALERT đúng.

## Tối 04/12 — chuẩn bị (khoảng 15 phút)

- [ ] Sạc đầy laptop và điện thoại. Cắm sạc khi demo, vì CPU chậm hơn khi chạy pin.
- [ ] Bấm đúp `Chay_he_thong.bat` → đăng nhập `admin` / `admin123` → thấy Dashboard.
- [ ] Mở sẵn video dự phòng `reports/demo/demo_bao_cao_05_12.mp4` để kiểm tra phát được.
- [ ] (Nếu demo bằng camera thật) Cài DroidCam, thử kết nối qua **Wi-Fi phát từ điện thoại hoặc laptop**, không dùng Wi-Fi phòng báo cáo. Tick "Tự kết nối lại".
- [ ] Đóng các app nặng khác (trình duyệt nhiều tab, Zoom…).
- [ ] Mở sẵn tab **Đánh giá** và `reports/REPORT.md` §1, §9.

## Trình tự demo (khoảng 5–7 phút)

1. **Giới thiệu luồng xử lý** (30 s): Camera → YOLO26n-pose (17 khớp) → tracker → cửa sổ 2 s → GRU → máy trạng thái (θ = 0,7, k = 1, cooldown 10 s) → cảnh báo.
2. **Video mẫu — clip ngã** (1 phút): *Kết nối camera* → 🎞 *Video mẫu* → `fall-05` hoặc `fall-17`. Chỉ vào skeleton, giá trị p(fall) tăng dần, trạng thái chuyển sang ALERT, có âm thanh.
3. **Video mẫu — clip sinh hoạt** (1 phút): `adl-09` (p tối đa 0,09) hoặc `adl-34` (p tối đa 0,35). Hệ thống **không** báo.
4. **Lịch sử sự kiện** (30 s): thumbnail đã làm mờ mặt; bấm *Xác nhận* hoặc *Báo động giả* rồi ghi chú.
5. **Camera thật — tùy chọn** (1–2 phút): DroidCam, đặt điện thoại cao khoảng 2 m nhìn chéo xuống, quay ngang. Ngã mô phỏng **trên đệm**, ngã từ từ.
6. **Tab Đánh giá** (1 phút): bảng so sánh mô hình, các tiêu chí đã đạt và chưa đạt.

Chỉ dùng clip **tập test** của UR Fall khi demo, vì clip train/val (ví dụ `fall-01`) mô hình đã thấy hoặc đã dùng để chọn ngưỡng.

### Clip test — kết quả thật của mô hình triển khai (pipeline realtime, 04/12)

| Clip | Loại | Kết quả | Dùng để demo? |
|---|---|---|---|
| fall-05, fall-17 | ngã | báo đúng | **Có**. Clip dài 5 s và 3 s, dễ quan sát |
| fall-24, 26, 28 | ngã | báo đúng | Được, nhưng clip chỉ dài 2 s |
| adl-09 | sinh hoạt | không báo (p tối đa 0,09) | **Có** |
| adl-34 | sinh hoạt | không báo (p tối đa 0,35) | **Có** |
| adl-02, 03, 14, 39 | sinh hoạt (ngồi xổm, cúi) | **báo nhầm** | Không, trừ khi muốn minh họa hạn chế |

> Lưu ý: pipeline realtime báo nhầm 4/6 clip ADL test, còn đánh giá offline là 3/6. Chênh lệch nằm ở `adl-39` (p tối đa 0,75, sát ngưỡng). REPORT §7.2 đã ghi và giải thích điểm này: realtime chạy pose trực tiếp trên frame, còn offline dùng pose trích sẵn.

## Khi có sự cố

| Sự cố | Cách xử lý |
|---|---|
| Camera hoặc Wi-Fi lỗi | Chuyển sang 🎞 Video mẫu. Nếu vẫn lỗi thì chiếu `reports/demo/demo_bao_cao_05_12.mp4` |
| App không mở được | Chiếu video dự phòng, sau đó trình bày tab Đánh giá bằng ảnh trong `reports/figures/` |
| Báo nhầm khi demo camera thật | Nói thẳng đây là hạn chế đã biết (cúi, ngồi xổm dễ bị nhầm, xem §6), và đó là lý do cần dữ liệu từ môi trường triển khai |

## Câu hỏi dễ gặp — trả lời ngắn

- **Bộ dữ liệu chính?** FallVision (5 603 clip) dùng để huấn luyện và so sánh. UR Fall (70 chuỗi) dùng để test ngoài miền, đo độ trễ và hiệu chỉnh ngưỡng.
- **Vì sao chọn GRU?** F1 0,82, cao nhất. Precision 0,91, ít báo nhầm nhất (218 so với 407 của RF). Hơn RF/MLP có ý nghĩa thống kê, tuy chỉ chênh khoảng 0,02.
- **Recall chưa đạt 90%?** Chủ yếu vì clip FallVision ngắn hơn cửa sổ 2 s. Trên các clip đủ dài, recall test đạt 0,96 (dev 0,79). Camera thật quay liên tục nên không bị giới hạn này.
- **Báo nhầm nhiều?** Khoảng cách miền: FallVision chủ yếu có cảnh đứng/ngồi yên, còn UR Fall có cúi, quỳ, nằm. Hướng xử lý là quay video tại môi trường triển khai và thống nhất bộ trích pose (YOLOv7 so với YOLO26).
- **Tốc độ?** Tối đa 22 FPS trên CPU khi đo riêng, khi chạy app kèm server khoảng 10 FPS. Đạt yêu cầu ≥ 10 FPS. Độ trễ cảnh báo trung vị 0,03 s sau lúc chạm sàn.
- **Quyền riêng tư?** Thumbnail được làm mờ mặt, mọi dữ liệu chỉ lưu trên máy, có phân quyền admin và viewer.
