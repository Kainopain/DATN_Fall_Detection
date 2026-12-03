# Thí nghiệm augment rớt frame / thiếu sáng — quy tắc chốt TRƯỚC khi chạy (06/11/2026)

**Câu hỏi.** Thêm augment `degrade` (bản Xd: giữ 50–80% frame, và/hoặc confidence ×0,4–0,8 + nhiễu tọa độ)
có làm mô hình triển khai bền hơn khi thiếu sáng / rớt FPS mà không giảm chất lượng ở điều kiện thường không?

**Cấu hình.** Giống hệt mô hình triển khai (`train.py --data mix --calibrate-on urfall`, GRU, T=20, stride 3),
chỉ khác `augment.degrade`:
- A (gốc): degrade = 0
- B (mới): degrade = 0,3 (chọn trước, không quét)

Mỗi cấu hình chạy 2 seed (42, 43). Dữ liệu: `*_T20_s3_d.npz` (X, Xf, Xo trùng bản cũ; thêm Xd).

**Chỉ số quyết định (chỉ dùng dev, KHÔNG dùng test):**
- `dev_oof`: F1 sự kiện OOF trên train+val (điều kiện thường)
- `dev_oof_degraded`: F1 sự kiện OOF trên bản Xd của cùng các clip dev

**Quy tắc.** Chọn B nếu (trung bình 2 seed):
1. F1 `dev_oof_degraded` của B cao hơn A ít nhất 0,02, **và**
2. F1 `dev_oof` của B không thấp hơn A quá 0,01.

Ngược lại giữ A (mô hình hiện tại). Kết quả test (kể cả `test_*_degraded`) chỉ báo cáo sau khi đã áp quy tắc,
không dùng để đổi quyết định. Mô hình triển khai mới (nếu chọn B) là lượt seed 42 của B.

## Kết quả (07/11/2026)

F1 sự kiện. Log: `reports/logs/degrade_*.log`; mô hình: `models/gru_exp/degrade_*`.

| Lượt | dev_oof | dev_oof_degraded | test | test_degraded | test FallVision | test UR Fall (FP) |
|---|---|---|---|---|---|---|
| A s42 | 0.777 | 0.759 | 0.830 | 0.822 | 0.830 | 0.769 (3) |
| A s43 | 0.688 | 0.644 | 0.808 | 0.800 | 0.807 | 0.909 (1) |
| B s42 | 0.558 | 0.536 | 0.582 | 0.559 | 0.582 | 0.571 (0) |
| B s43 | 0.645 | 0.596 | 0.831 | 0.829 | 0.830 | 0.909 (1) |
| **TB A** | **0.733** | **0.702** | 0.819 | 0.811 | | |
| **TB B** | **0.602** | **0.566** | 0.707 | 0.694 | | |

**Áp quy tắc.**
1. dev_oof_degraded: B − A = −0.136, không đạt mức +0.02.
2. dev_oof: B − A = −0.131, vượt mức giảm cho phép 0.01.

→ **Giữ A**, mô hình triển khai không đổi.

**Ghi chú.**
- A s42 tái lập đúng mô hình đang triển khai: test F1 0.830, FallVision P 0.995 / R 0.713.
- Trên test, degrade làm F1 của mô hình hiện tại chỉ giảm khoảng 0.008. Mô hình vốn đã khá bền với kiểu suy giảm này (trên pose đã trích).
- Augment p = 0.3 làm hiệu chỉnh θ trên dev kém ổn định (B s42 bị chọn θ cao, recall chỉ 0.40).
- Phương sai giữa các seed lớn (dev_oof của A: 0.777 so với 0.688). Vì vậy cần báo trung bình ± độ lệch nhiều seed, thay vì một lần chạy.
