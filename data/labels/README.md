# Gán nhãn thời gian té ngã (mục 8 tài liệu định hướng)

Thư mục này chứa nhãn do **người** gán. Mỗi người có thư mục riêng; không sửa file của người khác.

```
data/labels/
├── README.md                 hướng dẫn này
├── _template/                file mẫu (đúng cột mục 8.2)
├── <reviewer>/events.csv     sự kiện ngã: event_id, clip_id, onset_frame, impact_frame, end_frame, reviewer, notes
├── <reviewer>/clips.csv      nhãn mức clip: FALL / NON_FALL / UNCERTAIN + FPS gốc + số frame
├── joint/                    kết quả HAI NGƯỜI CÙNG xem lại các ca lệch
├── resolved_*.csv            (tự sinh từ joint/)
├── to_review.csv             (tự sinh) các ca lệch > 5 frame cần xem lại chung
├── agreement_report.md/json  (tự sinh) tỷ lệ thống nhất — đưa vào báo cáo
└── consensus_*.csv           (tự sinh) nhãn cuối cùng, pipeline dùng khi build_dataset
```

## 8.1 Bộ nhãn hai mức

**Mức clip.**
* `FALL` — có ít nhất một sự kiện ngã đã được xác minh trong clip.
* `NON_FALL` — toàn clip không có sự kiện ngã.
* `UNCERTAIN` — nguồn/nhãn không rõ → **loại khỏi train** trước khi rà soát.

**Mức thời gian** (sinh tự động từ 3 mốc, file `consensus_frames.csv`):
`PRE_FALL` (trước onset) → `FALLING` [onset, impact) → `IMPACT` [impact, end] → `POST_FALL` (sau end);
clip không ngã: `NORMAL`. Không dùng POST_FALL làm bằng chứng đã xảy ra ngã.

## 8.2 Quy tắc gán mốc

| Mốc | Định nghĩa |
|---|---|
| `onset_frame` | Frame **đầu tiên** thấy chuyển động mất cân bằng dẫn tới ngã |
| `impact_frame` | Frame **đầu tiên** chạm nền / vật đỡ rõ ràng |
| `end_frame` | Frame kết thúc chuyển động rơi (người đã nằm/ngồi yên trên nền) |

* Bị khuất camera / không nhìn rõ → ghi `unknown`, **không đoán**.
* Frame đánh số từ **1**. Đổi sang giây: `(frame − 1) / FPS` — FPS gốc lưu trong `clips.csv`.
* Một clip có nhiều lần ngã → mỗi lần một dòng (`<clip>_e1`, `<clip>_e2`, …).
* **Hai người xem cùng video, gán độc lập.** Bất đồng vượt **5 frame** → cùng xem lại; báo cáo tỷ lệ thống nhất.
* Công cụ **không** hiển thị nhãn của tác giả dataset hay dự đoán mô hình — đừng mở chúng khi đang gán.

## Quy trình

```powershell
# 1. Mỗi người gán độc lập (mặc định: các clip UR Fall thuộc tập test; --split all = cả 70 clip)
python scripts/label_tool.py --reviewer an
python scripts/label_tool.py --reviewer binh

# 2. So sánh → to_review.csv + agreement_report.md
python scripts/label_agreement.py

# 3. Hai người CÙNG xem lại các clip trong to_review.csv, ghi kết quả thống nhất:
python scripts/label_tool.py --reviewer joint --clips fall-05 adl-02

# 4. Chạy lại bước 2 (tự lấy joint/ làm kết quả xem lại) → consensus_*.csv đầy đủ
python scripts/label_agreement.py

# 5. Dựng lại dữ liệu và đánh giá theo nhãn đồng thuận (split giữ nguyên, đã khóa)
python scripts/build_dataset.py ; python scripts/build_dataset.py --window 30
python scripts/run_experiments.py ; python scripts/train.py
```

Phím tắt công cụ: `A/D` hoặc `←/→` ±1 frame · `J/L` ±10 · `Space` phát/dừng ·
`O/I/E` đặt onset/impact/end tại frame hiện tại · `Shift+O/I/E` = `unknown` ·
`X` xóa mốc đang đánh · `N` chốt sự kiện và đánh sự kiện tiếp theo · `1/2/3` FALL/NON_FALL/UNCERTAIN ·
`T` ghi chú · `S` lưu & sang clip sau · `B` clip trước · `Q` lưu & thoát.
(Tắt Caps Lock — chữ hoa O/I/E nghĩa là `unknown`.)

## FallVision

FallVision chỉ có nhãn mức clip (mục 5.3) → muốn đo độ trễ theo giây phải tự gán một tập test nhỏ.
Cần tải **video** của các clip đó (bản raw) rồi gán:
`python scripts/label_tool.py --reviewer an --videos "D:/fallvision/f_raw_b_1/*.mp4"`.
`clip_id` = tên file video; pipeline khớp với id manifest `fv_..._<tên file>`. Không suy diễn thời
điểm ngã từ tên thư mục.

## Nhãn AI tham khảo

Thư mục `_ai_reference/` và các reviewer có tiền tố `_` (`_claude_ai`, `_tac_gia_urfall`) là nhãn **AI/tác giả dùng để đối chiếu**, không phải người gán. Chúng không đi vào `consensus_*.csv` nên không được dùng để huấn luyện. Xem `_ai_reference/README.md`.

