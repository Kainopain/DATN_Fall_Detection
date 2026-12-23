# Kịch bản quay thử nghiệm

Mục đích của buổi quay:
- có **video demo** gồm cảnh ngã và cảnh không ngã (bàn giao cuối, mục 19);
- kiểm thử hệ thống **trong môi trường thật**: Recall, số clip bị báo nhầm, **báo động giả/giờ** (mục 3.2).

Các clip này **chỉ để kiểm thử và demo**, không dùng để huấn luyện hay chỉnh ngưỡng. Nhờ vậy kết quả trên chúng vẫn khách quan.

## 1. An toàn và đồng ý (bắt buộc)

- Chỉ ngã **lên nệm dày** (≥ 10 cm) hoặc đệm tập. Dọn sạch vật cứng và góc nhọn xung quanh.
- Luôn có **người thứ hai** đứng cạnh. Không quay khi người diễn mệt, đau lưng hoặc có bệnh xương khớp.
- Không thử ngã đập đầu, ngã từ trên cao hay ngã xuống sàn cứng (mục 2.4: "không thử nghiệm ngã nguy hiểm").
- Người xuất hiện trong hình phải **đồng ý**. App yêu cầu tick ô xác nhận trước khi ghi.
- Clip chỉ lưu trên máy, trong `data/recordings/`. **Không tải lên mạng.** Xóa được ngay trong tab *Đánh giá*.

## 2. Đặt camera

- Đặt webcam (laptop trên kệ/tủ, hoặc webcam USB) **cao khoảng 1,8–2,2 m, chếch xuống**, sao cho thấy được **toàn thân và cả sàn quanh nệm**.
- Đứng cách camera khoảng 2,5–4 m. Tránh ngược sáng (cửa sổ sau lưng người diễn).
- Kết nối camera như bình thường (📱 Điện thoại → Kiểm tra → Kết nối), chọn chiều xoay cho người **đứng thẳng**.
- Nên quay thêm một lượt khi **đèn mờ** và một lượt ở **góc khác**, ghi vào ô *Ghi chú* (vd. "đèn mờ", "góc 2").

## 3. Cách ghi một clip

1. Trên Dashboard bấm **⏺ Ghi clip**, chọn kịch bản, tick ô *đồng ý* rồi bấm **Bắt đầu ghi**.
2. Làm theo hướng dẫn hiện trong hộp thoại:
   - **Ngã:** đứng yên khoảng 3 giây → ngã lên nệm → **nằm yên ≥ 5 giây** → đứng dậy.
   - **Dễ nhầm:** đứng yên khoảng 3 giây → làm động tác → giữ khoảng 5 giây → trở lại bình thường.
3. Bấm **⏹ Dừng ghi**. Mỗi clip **đúng một** hành động.

Trong lúc ghi, nút ↻ Xoay bị khóa để clip giữ nguyên kích thước.

## 4. Danh sách đề xuất (khoảng 1 buổi, 1–2 người)

| Nhóm | Kịch bản | Số lượt gợi ý |
|---|---|---|
| Ngã | Ngã về phía trước · ngã ngửa · ngã nghiêng · ngã từ ghế · trượt chân · sụp xuống từ từ | 3–5 lượt mỗi kiểu (tổng ≥ 20) |
| Dễ nhầm | Ngồi phịch xuống ghế · nằm xuống giường/nệm · nằm xuống sàn · cúi nhặt đồ · ngồi xổm/buộc giày · tập thể dục · quỳ | 3–5 lượt mỗi kiểu (tổng ≥ 25) |
| Sinh hoạt dài | Đi lại, ngồi, dọn dẹp, dùng điện thoại… **không ngã** | 1–3 clip × 10–30 phút (tổng ≥ 30 phút) |

Đổi hướng ngã so với camera (ngang, về phía camera, ra xa camera) để có đa dạng.
Nếu có 2 người, cho mỗi người diễn một nửa số lượt.

## 5. Đánh giá

```powershell
.venv\Scripts\python.exe scripts\eval_recordings.py
```

Script chạy lại đúng pipeline realtime trên từng clip và ghi kết quả vào:
- `reports/metrics/recordings_eval.csv`: kết quả từng clip;
- `reports/metrics/recordings_eval.json`: tóm tắt, hiển thị trong tab *Đánh giá* của app.

Kết quả gồm:
- số cú ngã bắt được / tổng số cú ngã;
- số clip dễ nhầm bị báo nhầm;
- **báo động giả/giờ** trên các clip không ngã.

Kết quả trực tiếp lúc quay được ghi riêng trong từng tệp `.json` (`alerts_live`) để đối chiếu.

Các clip đã ghi cũng xuất hiện trong mục **🎞 Video mẫu** của trình kết nối, nên phát lại được để quay màn hình demo.

## 6. Ghi trong báo cáo

- Nêu rõ: số người diễn, số clip mỗi nhóm, tổng thời lượng không ngã, vị trí và độ cao camera, ánh sáng.
- Đây là ngã **mô phỏng** bởi người trẻ, trên nệm. Không suy rộng cho ngã thật ở người cao tuổi (mục 2.4).
- Với số clip nhỏ, báo số đếm thực (TP/FN/FP), không chỉ báo tỉ lệ phần trăm.
