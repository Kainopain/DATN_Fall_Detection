# Báo cáo kết quả thực nghiệm — Phát hiện té ngã qua camera

*Lượt chạy cuối: 06/11/2026, chạy bằng `run_all.ps1` từ 11:38 đến 16:31. Cập nhật 04–06/12/2026: trích lại pose FallVision bằng YOLO26 từ video gốc (§3b) và thay mô hình triển khai (§5).*
*Môi trường: Windows 10, CPU (không GPU), Python 3.11.9, PyTorch 2.14.1 CPU, Ultralytics 8.4.202.*

Mọi số liệu được sinh tự động bởi `scripts/` và lưu trong `reports/`. Bản lưu trữ để đối chiếu, không dùng cho kết luận chính:
- `reports/urfall_only/`: bản thử chỉ dùng UR Fall.
- `reports/fallvision_v1/` và `models/gru/fallvision_v1/`: lượt chạy trước khi áp dụng mục 13.1 README.

> **Ghi chú về Python 3.11.** README yêu cầu Python 3.11. Các lượt đầu chạy trên 3.10.11. Lượt cuối chạy lại toàn bộ trên 3.11.9; mọi số liệu dưới đây đều thuộc lượt này.

## 1. Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Dữ liệu | **FallVision** (train chính): 5 603 clip sau làm sạch (2 884 ngã / 2 719 không ngã), nhãn chỉ ở mức clip. Pose ban đầu là keypoint YOLOv7 của tác giả; từ 12/2026 **trích lại bằng YOLO26n từ video gốc, đúng FPS thật** (§3b). **UR Fall**: 70 chuỗi (30 ngã / 40 ADL). Pose trích bằng YOLO26n, có nhãn onset/impact. |
| Đánh giá chính | **FallVision**: GroupKFold 5 fold theo archive, mỗi clip được test đúng 1 lần. **External**: train trên FallVision, test 70 clip UR Fall, không tinh chỉnh. |
| Học sâu so với baseline (F1 sự kiện, FallVision) | **GRU 0,82** [0,81–0,83] · TCN 0,81 · GRU bỏ vận tốc 0,81 · RF 0,80 · MLP 0,79 · luật 0,74. GRU có precision cao nhất (0,91) và ít báo nhầm nhất (218 FP so với 407 của RF). KTC của GRU **không chồng lấn** với RF và MLP. Lặp 3 seed: GRU 0,812 ± 0,008 ≈ TCN 0,811 ± 0,003 > MLP 0,797 > RF 0,791 > luật 0,741 (§3). **Với pose YOLO26 (§3b): GRU 0,870, 3 seed 0,877 ± 0,007, recall 0,75 → 0,84**; mọi mô hình đều tăng 0,05–0,06 F1. |
| Tổng quát hóa sang UR Fall | **Kém**. Mô hình T=20 train trên FallVision báo nhầm 29–36/40 clip ADL UR Fall (F1 0,58–0,63). |
| V2 hard-negative | Gộp FallVision + UR Fall và **hiệu chỉnh θ trên UR Fall** (C2): F1 UR Fall 0,77, báo nhầm giảm từ 29 xuống 5/40 ADL, recall 0,73 (CV theo chuỗi UR Fall). |
| Mô hình triển khai | GRU train trên FallVision (pose YOLO26) + UR Fall, θ = 0,99, k = 1, chọn từ OOF UR Fall. **Test FallVision**: P 0,998 · R 0,92 · F1 0,96. **Test UR Fall**: bắt 5/5 ca ngã, báo nhầm 2/6 ADL (realtime 3/6). Bản cũ (pose YOLOv7): R 0,71 · F1 0,83, báo nhầm 3/6 (realtime 4/6). |
| Tốc độ / ổn định | Pipeline thật đạt tối đa 22 FPS trên CPU (pose 44,5 ms, GRU 2,3 ms; ONNX 0,4 ms). Soak test 30 phút không crash (chạy lại với mô hình mới 06/12: ổn định 10 FPS, 0 báo nhầm). Mọi lỗi nguồn đều chuyển sang SYSTEM_ERROR, không crash. |

**Kết luận trung thực**
1. **Trên FallVision**, GRU tốt nhất cả về F1 lẫn số báo nhầm. Hơn RF/MLP có ý nghĩa thống kê (KTC 95% không chồng lấn), nhưng mức chênh nhỏ (≈ 0,02 F1).
2. **Khoảng cách miền dữ liệu là vấn đề lớn nhất.** Hai bộ khác nhau như sau, và mô hình tốt ở miền này thì kém ở miền kia:
   - FallVision: clip không ngã phần lớn là đứng/ngồi yên, quay bằng điện thoại, keypoint YOLOv7.
   - UR Fall: ADL khó (cúi, quỳ, ngồi xổm, nằm xuống), quay bằng Kinect, pose YOLO26.
3. Thêm hard-negative và hiệu chỉnh ngưỡng theo miền triển khai giúp giảm mạnh báo nhầm.
4. **Dữ liệu đúng thời gian quan trọng hơn bộ trích pose.** Giả định "FallVision 30 FPS" sai với 27% clip, và CSV gốc bỏ các frame không có người, nên 466 clip (phần lớn là clip ngã) bị ngắn hơn cửa sổ 2 s. Trích lại từ video gốc sửa lỗi này và nâng recall CV 0,75 → 0,84. Trên các clip đánh giá được ở cả hai bản, YOLO26 **không** tốt hơn YOLOv7 (F1 GRU 0,893 so với 0,876).
5. Mục tiêu Recall ≥ 90% (CV) và ≤ 1 báo động giả/giờ **chưa đạt** (§9). Hướng khắc phục quan trọng nhất là thu dữ liệu từ chính môi trường triển khai (§11).

## 2. Dữ liệu

**FallVision** (`DATA_SOURCES.md`)
- **Nguồn:** 20 archive keypoint CSV tải thủ công, đã qua kiểm tra CRC. Định dạng thật là long-format, không có ID người. 3 605 tệp có frame chứa ≥ 2 người, được xử lý bằng cách tách khối 17 dòng rồi bám chủ thể theo IoU.
- **Làm sạch:**
  - bỏ 12 tệp rỗng (chỉ có header), 223 bản sao y hệt nội dung (so sha256) và 26 clip ngắn hơn 10 frame;
  - nhật ký ở `reports/metrics/fallvision_convert_log.csv`.
- **Độ dài clip:** clip ngắn, trung vị 2,9 s với clip ngã và 3,8 s với clip không ngã. **672/5 603 clip (12%) ngắn hơn cửa sổ 2 s**, nên không tạo được window nào.
- **Nhóm chống rò rỉ:** theo archive (20 nhóm; mỗi archive chỉ chứa một lớp và một bối cảnh).
- **Split cố định ghép bối cảnh:** val là bối cảnh giường (ngã / không ngã), test là bối cảnh đứng (ngã / không ngã).
- **FPS:** bản keypoint CSV giả định 30 (bài báo ghi ≥ 30 FPS). Đọc từ video gốc (12/2026) cho thấy giả định này **sai với 27% clip**: 1 062 clip ~24 FPS (có clip 15–20 FPS), 413 clip ~60 FPS, 92 clip ~120 FPS (§3b).
- **Nhãn:** chỉ có ở mức clip, nên huấn luyện theo **MIL** (túi = các window của một clip ngã, lấy max-logit).
- **QC chuyển động** (`reports/metrics/qc_flags.csv`): 63 clip FallVision **nhãn ngã nhưng gần như đứng yên** (hông hạ < 0,5 chiều dài thân và thân nghiêng < 30°) được gắn cờ `can_ra_soat` trong manifest. Các clip này vẫn được giữ lại, không tự sửa nhãn.

**UR Fall**
- 70 chuỗi, nhóm theo chuỗi.
- Nhãn tác giả: onset là frame đầu tiên mang nhãn 0, impact là frame đầu tiên mang nhãn 1.

**Kiểm tra chéo nhãn bằng AI** (`data/labels/_ai_reference/`). Đây **không phải** quy trình hai người gán ở mục 8.2.
- Claude (AI) gán lại 11 clip của tập test UR Fall dựa trên bảng ảnh đánh số frame, rồi so với nhãn tác giả (tol = 5 frame).
- Nhãn clip khớp 11/11.
- Lệch trung bình: onset 8,2 frame (AI muộn hơn), impact 10,6 frame (AI sớm hơn).
- Độ lệch luôn cùng chiều, cho thấy hai bên định nghĩa mốc khác nhau. Vì vậy hướng dẫn gán nhãn (mục 8.1) phải cố định định nghĩa onset/impact trước khi báo cáo độ trễ.
- Giới hạn:
  - nhãn AI chưa được người kiểm tra;
  - AI đã thấy nhãn tác giả từ trước, nên không gán mù;
  - nhãn này không dùng để huấn luyện hay đánh giá.
- Hai người gán độc lập vẫn là việc còn mở.

## 3. Ma trận thí nghiệm trên FallVision (CV 5 fold theo archive, seed 42)

**Cách đếm**
- Clip ngã được tính là TP nếu có ≥ 1 cảnh báo. Mỗi cảnh báo trên clip không ngã là một FP.
- Cột "F1 đánh giá được" bỏ 672 clip ngắn hơn cửa sổ, vì các clip này luôn là FN/TN và không phản ánh mô hình.
- Cột External: train trên split FallVision cố định, chọn θ/k trên val FallVision, rồi test trên 70 clip UR Fall.

**Quy trình huấn luyện học sâu (mục 13.1)**
- Checkpoint được chọn theo **F1 sự kiện trên val**: mỗi epoch quét lưới θ × k qua máy trạng thái thật.
- Augment gồm lật ngang, nhiễu tọa độ và **che khuất khớp** (Xo).
- θ/k của từng fold được chọn bằng OOF trên phần train của fold đó, không dùng fold test.

| Thí nghiệm | Tham số | P | R | F1 (KTC 95%) | F1 đánh giá được | AUPRC clip | FP | External UR Fall F1 (TP/FN/FP/TN) |
|---|---|---|---|---|---|---|---|---|
| B0 Luật T=20 | 3 | 0,79 | 0,70 | 0,74 [0,73–0,76] | 0,81 | 0,79 | 529 | 0,58 (26/4/34/7) |
| B1 MLP T=20 | — | 0,87 | 0,73 | 0,79 [0,78–0,81] | 0,86 | 0,84 | 304 | 0,62 (27/3/30/10) |
| B1 RF T=20 | — | 0,84 | **0,76** | 0,80 [0,79–0,81] | 0,87 | 0,86 | 407 | 0,61 (27/3/32/8) |
| **M1 GRU T=20** | 177 857 | **0,91** | 0,75 | **0,82** [0,81–0,83] | **0,89** | **0,88** | **218** | **0,63** (27/3/29/11) |
| M2 TCN T=20 | 176 065 | 0,89 | 0,75 | 0,81 [0,80–0,83] | 0,88 | 0,87 | 260 | 0,58 (27/3/36/4) |
| GRU chỉ tọa độ | 177 217 | 0,84 | 0,70 | 0,76 [0,75–0,78] | 0,83 | 0,83 | 383 | 0,61 (27/3/32/8) |
| GRU bỏ vận tốc | 177 601 | 0,90 | 0,73 | 0,81 [0,80–0,82] | 0,88 | 0,87 | 233 | 0,62 (27/3/30/10) |
| GRU T=30 | 177 857 | 0,90 | 0,44 | 0,59 [0,57–0,61] | 0,87 | 0,73 | 145 | 0,40 (16/14/35/5) |
| MLP / Luật T=30 | — | 0,87 / 0,71 | 0,44 / 0,43 | 0,58 / 0,54 | 0,86 / 0,76 | 0,71 / 0,67 | 195 / 520 | 0,37 / 0,42 |
| GRU T=20, stride 5 | 177 857 | 0,89 | 0,75 | 0,81 [0,80–0,83] | 0,88 | 0,88 | 264 | 0,58 (27/3/36/4) |
| MLP T=20, stride 5 | — | 0,88 | 0,73 | 0,80 [0,79–0,81] | 0,87 | 0,84 | 294 | 0,59 (27/3/35/5) |

Nguồn số liệu: `reports/experiments.csv`.
Hình: `figures/01_event_f1_comparison.png`, `01b_external_urfall_f1.png`, `02_pr_curves_window.png`, `04_training_curves.png`.

**Lặp lại với 3 seed (42, 43, 44)** — `reports/experiments_seeds.csv`

Seed đổi cả khởi tạo mô hình lẫn cách chia 5 fold. Giá trị là trung bình ± độ lệch chuẩn.

| Thí nghiệm | P | R | F1 | F1 đánh giá được | FP | External UR Fall F1 |
|---|---|---|---|---|---|---|
| B0 Luật T=20 | 0,78 ± 0,01 | 0,71 ± 0,01 | 0,741 ± 0,002 | 0,803 | 575 ± 55 | 0,58 ± 0,00 |
| B1 MLP T=20 | 0,87 ± 0,01 | 0,74 ± 0,01 | 0,797 ± 0,007 | 0,866 | 321 ± 22 | 0,58 ± 0,04 |
| B1 RF T=20 | 0,84 ± 0,01 | 0,75 ± 0,01 | 0,791 ± 0,009 | 0,857 | 418 ± 36 | 0,59 ± 0,03 |
| **M1 GRU T=20** | 0,89 ± 0,02 | 0,75 ± 0,01 | **0,812 ± 0,008** | **0,882** | 275 ± 54 | 0,61 ± 0,02 |
| M2 TCN T=20 | 0,89 ± 0,00 | 0,74 ± 0,00 | 0,811 ± 0,003 | 0,881 | 266 ± 7 | 0,61 ± 0,02 |
| GRU bỏ vận tốc | 0,89 ± 0,01 | 0,73 ± 0,01 | 0,807 ± 0,007 | 0,877 | 249 ± 14 | 0,63 ± 0,01 |

- Thứ hạng giữ ổn định qua các seed: học sâu theo thời gian (GRU/TCN) > MLP ≈ RF > luật. Khoảng cách GRU − MLP là 0,015, gấp khoảng 2 lần độ lệch chuẩn.
- **GRU và TCN không phân biệt được** (0,812 so với 0,811). Bỏ vận tốc cũng chỉ giảm khoảng 0,005. Chọn GRU vì đã kiểm thử đầy đủ trong pipeline realtime, không phải vì nó tốt hơn TCN.
- FP của GRU dao động khá mạnh giữa các seed (± 54), do θ được chọn lại theo từng lần chia fold.
- Kết quả 1 seed ở bảng trên (GRU 0,82) hơi lạc quan so với trung bình 3 seed (0,81).

Thời gian suy luận mỗi window (CPU, batch 1): MLP 0,36 ms · GRU 2,6 ms · TCN 2,9 ms · RF 47 ms.

**Nhận định**
1. **Học sâu theo thời gian.**
   - GRU đạt F1 0,82 và precision 0,91, ít báo nhầm nhất (218 so với 304–529 của các baseline).
   - KTC 95% của GRU [0,81–0,83] không chồng lấn với RF [0,79–0,81] và MLP [0,78–0,81]. Đây là lợi thế có ý nghĩa thống kê, nhưng chênh lệch tuyệt đối nhỏ.
   - TCN gần bằng GRU, với số tham số tương đương. Với 3 seed thì hai mô hình ngang nhau (xem bảng trên).
2. **Ablation đặc trưng.**
   - Chỉ dùng tọa độ khớp làm giảm F1 rõ rệt (0,82 → 0,76; số FP tăng 218 → 383). Đặc trưng hình học/động học tường minh (góc thân, độ hạ hông, tỷ lệ bbox) có ích.
   - Bỏ riêng 4 kênh vận tốc chỉ giảm nhẹ (0,81), vì GRU tự học được vận tốc từ chuỗi.
3. **T = 30 kém hẳn T = 20, chủ yếu vì clip ngắn.**
   - 2 030/5 603 clip ngắn hơn 3 s nên không có window nào.
   - Xét riêng các clip đánh giá được, T = 30 chỉ thấp hơn T = 20 khoảng 0,01–0,04.
4. **Stride 5 so với 3:** F1 gần như không đổi (0,81 so với 0,82) nhưng suy luận ít hơn 40%. Đây là lựa chọn hợp lý khi CPU yếu.
5. **Rò rỉ dữ liệu** (UR Fall, GRU, `figures/06_leakage_split.png`): F1 window đạt **0,94** khi chia ngẫu nhiên theo window, so với **0,83** khi chia đúng theo chuỗi (CV 5 fold UR Fall, F1 sự kiện 0,76 [0,62–0,87]). Chia ngẫu nhiên thổi phồng kết quả.
6. **Ngưỡng:** θ chọn trên FallVision thường thấp (0,1–0,4), vì xác suất của mô hình MIL không được hiệu chỉnh. Ngưỡng thấp là một nguyên nhân gây báo nhầm khi chuyển sang UR Fall (§4).

## 3b. Trích lại pose FallVision bằng YOLO26 từ video gốc (04–05/12/2026) — `reports/y26/`

**Lý do.** App và UR Fall dùng YOLO26n, còn FallVision dùng keypoint YOLOv7 của tác giả. Đây là việc còn treo ở §11.

**Cách làm**
- Tải 20 archive video **bản raw** (16,8 GB, MD5 khớp Dataverse). Không tải bản mask vì là cùng cảnh đã xử lý, không phải mẫu độc lập.
- `scripts/extract_pose_fallvision.py`: giải nén từng archive → YOLO26n (CPU, 640) chạy trên lưới **10 FPS theo timestamp thật của video** → cache `data/interim/fallvision_y26/pose/` → xóa thư mục tạm. 5 866/5 866 clip thành công, 97,6 phút (6 tiến trình × 4 luồng). Log: `reports/metrics/fallvision_y26_extract_log.csv`.
- `build_dataset.py --fv-pose y26 --suffix _y26`: chỉ giữ clip có bản tương ứng trong bộ YOLOv7 đã làm sạch (5 602/5 603), **giữ nguyên clip_id, nhóm archive và split** → so sánh 1–1.
- `run_experiments.py --data-suffix _y26`: đúng ma trận T=20 của §3 (CV 5 fold theo archive, seed 42; GRU thêm seed 43, 44).

**Phát hiện về dữ liệu gốc**
- FPS thật: 4 299 clip ~30, **1 062 clip ~24 hoặc thấp hơn, 413 clip ~60, 92 clip ~120**. Với 27% clip, trục thời gian của bản CSV bị sai: clip 60/120 FPS bị kéo chậm 2–4 lần, clip 24 FPS bị nén.
- CSV gốc bỏ các frame không có người, nên clip còn ngắn hơn nữa.
- Hệ quả: số clip không tạo được window nào giảm **672 → 218**. 466 clip được "mở khóa" (412 clip ngã), độ dài trung bình 1,45 s → 2,24 s.

**Kết quả (F1 sự kiện, CV 5 fold, seed 42)** — `reports/y26/experiments.csv`

| Mô hình | F1 YOLOv7 | **F1 YOLO26** (KTC 95%) | P | R | FP | External UR Fall F1 (TP/FN/FP/TN) |
|---|---|---|---|---|---|---|
| B0 Luật | 0,74 | 0,79 [0,78–0,80] | 0,80 | 0,79 | 576 | 0,60 (27/3/33/7) |
| B1 MLP | 0,79 | 0,86 [0,85–0,87] | 0,89 | 0,83 | 305 | 0,64 (27/3/27/13) |
| B1 RF | 0,80 | 0,86 [0,85–0,87] | 0,87 | **0,85** | 369 | 0,57 (27/3/37/3) |
| **M1 GRU** | 0,82 | **0,87** [0,86–0,88] | 0,90 | 0,84 | 278 | 0,60 (27/3/33/7) |
| M2 TCN | 0,81 | **0,87** [0,86–0,88] | 0,91 | 0,84 | 249 | 0,64 (27/3/27/13) |
| GRU chỉ tọa độ | 0,76 | 0,82 [0,81–0,83] | 0,86 | 0,77 | 358 | 0,68 (27/3/22/18) |
| GRU bỏ vận tốc | 0,81 | 0,86 [0,85–0,87] | **0,92** | 0,81 | **216** | 0,60 (27/3/33/7) |

- GRU 3 seed: **0,877 ± 0,007** (P 0,92 · R 0,84 · FP 225 ± 46), so với 0,812 ± 0,008 bản YOLOv7. KTC không chồng lấn.
- Thứ hạng giữ nguyên: GRU ≈ TCN > RF ≈ MLP > luật.
- Hình: `figures/12_yolo26_vs_yolov7.png` (`scripts/make_y26_figure.py`).
- **External UR Fall không cải thiện** (GRU 0,60, báo nhầm 33/40 ADL). Khoảng cách miền vẫn còn; cần hard-negative + hiệu chỉnh θ (§4, §5).

**Phân tích nguyên nhân (trung thực).** So trên **4 918 clip đánh giá được ở cả hai bản**:

| Mô hình | YOLOv7 P / R / F1 | YOLO26 P / R / F1 |
|---|---|---|
| GRU | 0,91 / 0,88 / **0,893** | 0,89 / 0,87 / 0,876 |
| TCN | 0,89 / 0,88 / 0,884 | 0,90 / 0,86 / 0,878 |
| RF | 0,84 / 0,89 / 0,867 | 0,86 / 0,87 / 0,865 |
| MLP | 0,87 / 0,85 / 0,863 | 0,88 / 0,85 / 0,864 |

- Trên cùng tập clip, YOLO26n **ngang hoặc kém nhẹ** YOLOv7. Toàn bộ mức tăng đến từ **466 clip có độ dài/thời gian đúng** (GRU bắt thêm 309 ca ngã trong số này).
- Kết luận: lợi ích chính là **sửa dữ liệu thời gian**, không phải bộ trích pose tốt hơn. Lợi ích phụ: train và chạy thật dùng **cùng một bộ trích pose**.

## 4. V2 hard-negative (mục 6.4) — `reports/hard_negative.csv`, `figures/09_hard_negative.png`

Các biến thể được so trên **cùng 5 fold UR Fall theo chuỗi**: mỗi clip UR Fall được test đúng 1 lần, bởi một mô hình chưa thấy nó. Lưới θ đã mở rộng lên 0,95 / 0,97 / 0,99.

| Biến thể | P | R | F1 UR Fall (KTC 95%) | ADL bị báo nhầm | F1 test FallVision |
|---|---|---|---|---|---|
| A. Chỉ FallVision (θ từ val FallVision) | 0,48 | 0,90 | 0,63 [0,50–0,74] | 29/40 | 0,84 |
| A2. Chỉ FallVision, θ hiệu chỉnh trên UR Fall | 0,66 | 0,90 | 0,76 [0,64–0,86] | 14/40 | — |
| B. Chỉ UR Fall | **0,88** | 0,70 | **0,78** [0,64–0,89] | **3/40** | — |
| C. FallVision + UR Fall (θ từ val gộp) | 0,48 | 0,83 | 0,61 [0,48–0,73] | 27/40 | 0,83 |
| **C2. FallVision + UR Fall, θ hiệu chỉnh trên UR Fall** | 0,81 | 0,73 | 0,77 [0,64–0,88] | 5/40 | 0,73 |

- **C so với A:** chỉ gộp dữ liệu mà không đổi ngưỡng thì gần như không giảm báo nhầm (29 → 27). Lý do là θ chọn trên val gộp bị FallVision áp đảo (~420 clip FallVision so với ~12 clip UR Fall), nên θ chỉ khoảng 0,1–0,2.
- **A2:** hiệu chỉnh θ trên UR Fall (θ ≈ 0,99) giảm báo nhầm 29 → 14 mà vẫn giữ recall 0,90.
- **C2:** gộp dữ liệu + hiệu chỉnh θ giảm báo nhầm **29 → 5**, recall 0,73, F1 ngang mô hình chỉ train UR Fall (B). Đổi lại, F1 trên test FallVision giảm 0,84 → 0,73, vì θ hiệu chỉnh cho UR Fall quá cao với FallVision.
- **Hiệu chỉnh θ theo miền triển khai là bước quan trọng nhất.** Gộp dữ liệu chỉ phát huy tác dụng khi đi kèm bước này.
- Các KTC trên UR Fall rộng (chỉ 70 clip), nên khác biệt giữa A2, B và C2 **không có ý nghĩa thống kê**.

## 5. Mô hình triển khai (`models/gru/latest`)

**Từ 06/12/2026** mô hình triển khai là bản train trên pose YOLO26 (`models/gru/y26`, chép sang `latest`). Bản cũ (pose YOLOv7, 06/11/2026) lưu ở `models/gru/latest_yolov7_20261106`.

**Cấu hình** — cùng quy trình với bản cũ, chỉ đổi dữ liệu FallVision
- Lệnh: `train.py --data mix --calibrate-on urfall --data-suffix _y26`.
- GRU T=20 (177 857 tham số), train trên FallVision train (16 archive) + UR Fall train; số clip train/val/test = 4 467 / 431 / 774.
- Checkpoint chọn theo F1 sự kiện trên val (epoch 6).
- θ, k chọn bằng OOF (GroupKFold) trên **clip UR Fall train+val** (cách C2), chốt trước khi xem test.
- Kết quả chọn: **θ = 0,99, k = 1**, OOF UR Fall P 0,91 / R 0,84 / **F1 0,875** (bản cũ: 0,70 / 0,84 / 0,76 với θ 0,7). θ nằm ở **biên trên của lưới**; xác suất mô hình MIL không được hiệu chỉnh (§3 nhận định 6).
- Điểm vận hành "ưu tiên phát hiện" (precision OOF ≥ 0,6): θ 0,97, k 1.

| Tập | Clip | TP/FN/FP/TN | Precision | Recall | Specificity | F1 (KTC 95%) | Trễ sau impact |
|---|---|---|---|---|---|---|---|
| OOF dev (FallVision + UR Fall) | 4 898 | 1 570/827/85/2 416 | 0,95 | 0,66 | 0,97 | 0,78 [0,76–0,79] | trung vị 0,10 s |
| Val | 431 | 184/158/9/80 | 0,95 | 0,54 | 0,90 | 0,69 [0,65–0,73] | — |
| Test FallVision (bối cảnh đứng) | 763 | 473/39/1/250 | **0,998** | **0,92** | 1,00 | **0,96** [0,95–0,97] | — (không có nhãn thời điểm) |
| Test UR Fall | 11 | 5/0/2/4 | 0,71 | **1,00** | 0,67 | 0,83 [0,50–1,00] | trung vị 0,03 s · P95 0,53 s |

So với bản cũ: test FallVision R 0,71 → 0,92, F1 0,83 → 0,96; test UR Fall báo nhầm 3 → 2 clip; OOF dev F1 bằng nhau (0,78) nhưng FP giảm 232 → 85.

**Lưu ý trung thực**
- Test FallVision chỉ gồm 2 archive bối cảnh đứng. Trên val (bối cảnh giường) F1 **giảm** 0,77 → 0,69. Kết luận chung dựa trên CV ở §3b (0,82 → 0,87), không dựa trên test cố định.
- Quyết định thay mô hình dựa trên quy trình đã chốt (OOF, CV) và kiểm thử realtime/soak (§7.2–7.3), không dựa trên con số test.

- Clip báo nhầm trên test UR Fall (bản mới, offline): adl-03 (ngồi xổm, cúi người), adl-14 (ngồi xổm trong phòng thiếu sáng). adl-02 (ngồi xổm, chống tay) không còn bị báo nhầm.
- Đây đều là tư thế hạ thấp người, giống pha cuối của một cú ngã.

**Hai điểm vận hành** (`scripts/operating_points.py`, chọn được trong giao diện)
- *Cân bằng*: F1 OOF cao nhất.
- *Ưu tiên phát hiện*: recall OOF cao nhất với precision OOF ≥ 0,6.
- Lượt này hai tiêu chí cho **cùng một cấu hình** (θ 0,7, k 1), vì cấu hình F1 cao nhất đã có recall OOF cao nhất (0,84).

**So sánh với mô hình lượt trước** (`models/gru/fallvision_v1`: checkpoint theo AUPRC, không có augment che khuất). Bảng này chỉ để minh bạch; mô hình triển khai **không** được chọn dựa trên nó.

| Mô hình | θ, k | Test FallVision R / P / F1 | Test UR Fall TP/FN/FP/TN |
|---|---|---|---|
| fallvision_v1, preset cân bằng | 0,9 · 2 | 0,42 / 0,995 / 0,59 | 1/4/0/6 |
| fallvision_v1, preset ưu tiên phát hiện | 0,9 · 1 | 0,68 / 0,997 / 0,81 | 5/0/1/5 |
| **latest** (mục 13.1) | 0,7 · 1 | **0,71** / 0,995 / **0,83** | 5/0/3/3 |

- Mô hình mới bắt được nhiều ca ngã FallVision hơn, nhưng báo nhầm thêm 2 clip ADL trên UR Fall test.
- Tập test UR Fall chỉ có 11 clip, nên chênh 1 → 3 FP nằm trong nhiễu thống kê (KTC F1 0,44–0,95).
- Chúng tôi giữ mô hình mới vì nó theo đúng quy trình đã định trước. Nếu đổi mô hình dựa trên kết quả test thì sẽ là "nhìn test".

## 6. Phân tích tình huống thất bại — `reports/error_analysis.csv`, `figures/08_failure_cases.png`

Phân tích 13 ca thất bại của cách C2 trên UR Fall (CV theo chuỗi, mỗi clip test 1 lần; 22 TP).
- Cơ chế được xác định từ dữ liệu: số window, số UNKNOWN, max p, θ/k của fold.
- Mô tả hành vi lấy từ việc rà soát trực tiếp từng frame (`reports/manual_review_notes_c2.csv`).

| Nhóm | Clip | Cơ chế | Quan sát |
|---|---|---|---|
| FN — clip ngắn hơn cửa sổ | fall-16, fall-21, fall-22 | 0 window | Clip 1,8 s bắt đầu ngay trước khi ngã. Đây là giới hạn của đánh giá offline; khi chạy thật, camera có lịch sử liên tục. |
| FN — không đủ k | fall-18 | 1 window (p ≈ 1,0), fold yêu cầu k = 2 | Clip 2,1 s |
| FN — mất pose khi chạm sàn | fall-19, fall-25, fall-27, fall-29 | p tối đa 0,05–0,87 < θ 0,99 | Người nằm sát mép dưới khung, thân/đầu bị cắt, YOLO mất pose ngay tại impact |
| FP — quỳ / cúi sát sàn | adl-30, adl-33 | p 0,97–1,0 | Quỳ hoặc ngồi xổm sát sàn, thân bị cắt ở mép khung |
| FP — thiếu sáng | adl-16, adl-18 | p 0,99–1,0 | Phòng tối: pose nhiễu hoặc mất 43–48% frame |
| FP — nằm xuống chủ động | adl-37 | p 1,0 | Chủ động nằm xuống giường |

**Nhóm nguyên nhân**
- (a) Clip quá ngắn so với cửa sổ 2 s. Gặp ở cả UR Fall và 12% clip FallVision.
- (b) Mất pose khi người nằm sát mép dưới khung.
- (c) Hành vi giống ngã: quỳ, cúi, ngồi xổm, nằm xuống. FallVision gần như không có loại âm tính khó này.
- (d) Thiếu sáng làm pose nhiễu.
- (e) Yêu cầu k lượt xác nhận trong khi clip ngắn.

**Hướng cải thiện**
- Đặt camera cao/xa để người nằm vẫn trong khung.
- Coi "mất track ngay sau chuyển động rơi nhanh" là tín hiệu SUSPECT.
- Bổ sung nhiều hard-negative quỳ/cúi/nằm.
- Trích lại pose FallVision bằng cùng YOLO26.
- Hiệu chỉnh xác suất theo miền (temperature scaling).

## 7. Hiệu năng & ổn định

### 7.1 Tốc độ

`scripts/benchmark.py` chạy **đúng code của app** (pose → tracker → buffer → GRU → engine) trên 6 video UR Fall, không giới hạn tốc độ, đã loại frame khởi động (`reports/metrics/benchmark.json`).

| Chỉ số | Giá trị |
|---|---|
| Pose YOLO26n (CPU, 640) | trung bình 44,5 ms · trung vị 44,2 ms · P95 45,8 ms |
| Classifier GRU: PyTorch / ONNX Runtime | 2,28 ms / 0,40 ms mỗi window (đầu ra lệch nhau 5·10⁻⁷) |
| Tổng mỗi frame | trung bình 45,4 ms (P95 48,7 ms) → tối đa **22,0 FPS** |

### 7.2 Nhất quán offline ↔ realtime

Video demo dùng pipeline realtime (`reports/demo/demo_urfall_test_*.mp4`). Trên 11 clip test UR Fall:
- Bắt **5/5 ca ngã**, giống đánh giá offline.
- Báo nhầm **4/6 ADL**: thêm adl-39 so với 3/6 khi đánh giá offline.
- **Bản mới (pose YOLO26, θ 0,99)**, `scripts/eval_realtime_urfall.py` → `reports/metrics/realtime_urfall_compare.csv`: bắt **5/5**, báo nhầm **3/6** (adl-03, adl-14, adl-39). Offline 2/6; adl-39 vẫn là ca sát ngưỡng. Bản cũ chạy lại cùng script cho đúng 5/5 và 4/6 như trên.
- adl-39 là ca sát ngưỡng: người chủ động quỳ rồi nằm sấp ở mép khung. Khác biệt đến từ việc pipeline realtime chạy pose trực tiếp trên frame (lấy mẫu 10 FPS theo thời gian thực, có tracker), còn đánh giá offline dùng pose đã trích sẵn.
- Video demo được lưu lossless (FFV1), vì nén lại bằng mp4v có thể làm đảo quyết định ở các ca sát ngưỡng.

### 7.3 Soak test

`scripts/soak_test.ps1`, chạy ngày 05/11/2026: app + video lặp liên tục 30 phút.
- 60/60 lần lấy mẫu đều ở trạng thái RUNNING.
- 17 796 frame, FPS 9,8–10,1 (giới hạn mục tiêu 10).
- Độ trễ end-to-end trung bình 60 ms, tối đa 79 ms.
- Bộ nhớ 412,6 → 415,6 MB, không rò rỉ. Không có lỗi.
- Lượt này dùng trọng số cũ (`reports/metrics/soak_test_20261105_yolov7.csv`).

**Chạy lại với mô hình mới** (06/12/2026, θ 0,99, `reports/metrics/soak_test.csv`), cùng video `adl-35` (sinh hoạt, không ngã) lặp liên tục 30 phút:
- 60/60 lần lấy mẫu đều RUNNING; 17 857 frame, FPS 9,9–10,1.
- Độ trễ end-to-end trung bình 51 ms, tối đa 63 ms.
- Bộ nhớ 505–522 MB, ổn định suốt 30 phút, không rò rỉ. Không có lỗi.
- **Không phát sinh cảnh báo nào** trong 30 phút video sinh hoạt (0 báo nhầm). Đây chỉ là một clip lặp lại, chưa thay được việc đo báo động giả/giờ trên video sinh hoạt thật.

### 7.4 Kiểm thử lỗi và điều kiện khó (mục 16.4) — `reports/metrics/robustness*.csv`

`scripts/robustness_test.py` chạy pipeline realtime thật. Mô hình là `latest` **bản cũ (pose YOLOv7, θ 0,7)**, chưa chạy lại với bản mới; hai preset trùng nhau (θ 0,7, k 1) nên cho cùng kết quả.

**Lỗi nguồn hình**

| Tình huống | Trạng thái | Crash |
|---|---|---|
| RTSP không tới được | SYSTEM_ERROR, đẩy qua WebSocket | không |
| Webcam không tồn tại | SYSTEM_ERROR | không |
| Tệp video hỏng codec | SYSTEM_ERROR | không |
| Video kết thúc | ENDED, sự kiện ngã trước đó vẫn được lưu | không |

**Điều kiện khó** (11 clip test UR Fall được biến đổi; ngã bắt được / ADL bị báo nhầm)

| Điều kiện | Ngã bắt được | ADL báo nhầm | Ghi chú |
|---|---|---|---|
| Gốc | 5/5 | 4/6 | |
| Thiếu sáng (gamma + nhiễu) | 3/5 | 4/6 | pose kém trong bóng tối |
| Camera nghiêng 15° | 5/5 | 4/6 | không ảnh hưởng |
| Camera nghiêng 30° | 4/5 | 4/6 | |
| FPS dao động (bỏ ngẫu nhiên 40% frame) | 3/5 | 4/6 | ít mẫu hơn trong cửa sổ |
| Người ra khỏi vùng nhìn (che nửa khung) | 3/5 | 3/6 | |
| Cảnh tĩnh không người (11 đoạn × 8 s) | — | **0/11** | không báo nhầm khi không có người |
| Hai người (chồng hình 50/50) | 3/5 | 4/6 | |

- Không có tình huống nào gây crash. Mọi lỗi nguồn đều được báo là SYSTEM_ERROR, **không bị diễn giải thành ngã**.
- Thiếu sáng, FPS dao động và người bị che làm giảm recall rõ rệt (5/5 → 3/5).
- Báo nhầm trên ADL không giảm theo điều kiện, vì đó là các tư thế sát sàn có thật.

**Thử augment rớt frame / thiếu sáng** (`reports/metrics/degrade_aug_protocol.md`, quy tắc chốt trước khi chạy)

Augment `degrade` mô phỏng hai lỗi ở mức pose:
- giữ ngẫu nhiên 50–80% frame;
- và/hoặc nhân confidence ×0,4–0,8, kèm nhiễu tọa độ khoảng 3% chiều dài thân.

Hai cấu hình A (gốc) và B (degrade p = 0,3), mỗi cấu hình 2 seed. Quyết định **chỉ dựa trên dev (OOF)**.

| | dev F1 | dev F1 (bản degrade) | test F1 | test F1 (bản degrade) |
|---|---|---|---|---|
| A (TB 2 seed) | 0,733 | 0,702 | 0,819 | 0,811 |
| B (TB 2 seed) | 0,602 | 0,566 | 0,707 | 0,694 |

- B kém hơn A ở cả hai tiêu chí dev, nên **giữ mô hình hiện tại**.
- Trên bản degrade của test, mô hình hiện tại chỉ giảm khoảng 0,01 F1.
- Recall giảm ở bảng "Điều kiện khó" phía trên chủ yếu do **YOLO mất pose trên ảnh tối hoặc bị che**, không phải do GRU nhạy với chuỗi thưa. Augment ở mức pose vì vậy không giải quyết được.
- Hướng đúng hơn: camera có hồng ngoại / đủ sáng, hoặc huấn luyện trên pose trích từ video tối thật.

**Bước xác nhận sau ngã và chọn lại điểm vận hành** (`reports/metrics/confirm_gate_protocol.md`, quy tắc chốt trước)

Mục tiêu: tăng recall mà không tăng báo nhầm, **không train lại** mô hình. Cách làm:
- Thêm tùy chọn chờ `confirm_s` giây sau khi đủ k lượt; nếu thấy người đứng thẳng thì hủy cảnh báo.
- Quét θ × k × confirm_s trên xác suất OOF của dev. Phép tái lập OOF cho lại đúng dev F1 0,777.

Kết quả:
- Bước xác nhận giảm FP khoảng 7% trên FallVision (223 → 208) và trên UR Fall (9 → 7), nhưng cũng làm mất khoảng 0,02 recall.
- Không cấu hình nào tăng được recall mà giữ nguyên số báo nhầm, nên **giữ θ 0,7, k 1**. Tính năng vẫn có trong code, mặc định tắt.
- Recall dev cao nhất trên cả lưới chỉ đạt 0,78.

**Phát hiện quan trọng:** recall thấp phần lớn do **clip ngắn hơn cửa sổ 2 s**.

| | Tất cả clip | Clip đủ dài |
|---|---|---|
| Recall dev FallVision | 0,70 | 0,79 |
| Recall test FallVision | 0,71 | 0,96 |

Trong vận hành thật, camera quay liên tục nên không gặp giới hạn này.

**Bộ lọc báo nhầm khi chạy thật (24/12/2026)** (`configs/alerts.yaml`: `lying_confirm_s`, `lying_angle`, `lying_shrink`, `shrink_drop_speed`, `min_drop_speed`, `slow_lying_s`, `new_conf`, `min_move`, `sure_conf`)

Lần chạy webcam thật đầu tiên (phòng ở, gần 8 phút, không có ca ngã) cho **10 báo nhầm**: 8 lần do ngồi bệt/ngồi xổm trên sàn, 2 lần do YOLO nhận quần áo treo là người. Góc thân trong 8 ảnh ngồi là 0–36°.

- **Xác nhận tư thế nằm:** sau khi nghi ngã, chỉ báo khi thân nghiêng ≥ 50° (ban đầu 40°) trong vòng 3 s. Thân còn thẳng thì hủy; mất khung xương hoặc mất dấu người thì vẫn báo.
- **Lọc vật thể:** người mới phải có độ tin cậy ≥ 0,5; vật chưa từng di chuyển và có độ tin cậy trung vị < 0,6 thì không được báo.

| UR Fall, pipeline realtime | Ca ngã được báo | Clip hết khi đang chờ xác nhận | ADL báo nhầm |
|---|---|---|---|
| Train+val, trước | 22/25 | — | 13/34 |
| Train+val, sau | 20/25 | 2 | 12/34 |
| Test, trước | 5/5 | — | 3/6 |
| Test, sau | 4/5 | 1 | 1/6 |
| Train+val, sau khi bổ sung tốc độ + thân ngắn lại | 21/25 | 1 | 10/34 |
| Test, sau khi bổ sung | 4/5 | 1 | 1/6 |
| Train+val, tốc độ theo thời gian thật | 21/25 | 1 | 11/34 |
| Test, tốc độ theo thời gian thật | 4/5 | 1 | 1/6 |
| Train+val, bản cuối (góc nằm 50°) | 21/25 | 1 | 9/34 |
| Test, bản cuối | 4/5 | 1 | 1/6 |

- Mô hình đã train trên một phần train+val, nên hai dòng đầu chỉ dùng để so trước/sau. Tập test chạy một lần cho mỗi phiên bản bộ lọc (bốn lần tổng cộng), không dùng để chọn ngưỡng.
- Các ngưỡng độ tin cậy được chọn một phần từ chính cảnh webcam trên, nên chưa chứng minh được cho phòng khác.
- Các clip chờ xác nhận đều mất khung xương tại lúc ngã. Theo thiết kế, camera quay liên tục sẽ báo sau khoảng 2–3 s, nhưng các clip này quá ngắn để đo.
- **Bổ sung sau lần thử webcam thứ hai** (nằm từ từ bị báo; ngồi rồi ngã ngửa không được báo):
  - *Thân ngắn lại:* ngã về phía hoặc ra xa camera thì thân trong ảnh ngắn lại chứ không nghiêng. Chiều cao thân còn ≤ 50% cũng coi là nằm, với điều kiện vai vừa hạ ≥ 2,0 thân/giây.
  - *Tốc độ hạ vai:* từ 1,25 thân/giây trở lên thì báo ngay. Chậm hơn thì coi là tự nằm xuống, chỉ báo khi nằm quá 30 s. Với cấu hình cuối, tính trên FallVision train+val (2 357 ca ngã): 1 063 ca (45%) được báo ngay, 351 ca (15%) thuộc nhóm chậm nên cảnh báo bị trễ, 168 ca hết clip khi đang chờ, 290 ca bị coi là thân còn thẳng, 485 ca mô hình không nghi ngã.
  - *Trạng thái nghỉ:* người ngồi sàn có p cao liên tục làm máy trạng thái kẹt ở COOLDOWN và bỏ qua cú ngã sau. Giờ thấy thân thẳng lại là theo dõi tiếp.
- **Lần thử webcam thứ ba** (ngồi xổm quay mặt vào camera bị báo): chồm người tới trước cũng làm thân ngắn lại trong ảnh, và tốc độ bị tính cao hơn thực tế khi máy chạy dưới 10 FPS (đo được khoảng 6–7 FPS lúc dùng pin). Đã tính tốc độ theo timestamp thật và thêm điều kiện 2,0 thân/giây ở trên.
- **Lần thử webcam thứ tư** (5 báo nhầm trong khoảng 3 phút): 3 lần là ngồi xổm nhìn từ bên hông, thân nghiêng 37–41°, sát mốc 40°. Nâng mốc lên 50°. Đã thử thêm tiêu chí "vai cao hơn cổ chân bao nhiêu" nhưng không tốt hơn nên không dùng.
- **Đánh đổi:** người ngã rồi kết thúc ở tư thế **ngồi, thân thẳng** sẽ không được báo.
- Các bảng đánh giá offline (§3–§5) không dùng bộ lọc này.

**Phải nằm yên mới báo (25/12/2026)** (`lying_hold_s: 1.5`, `lost_drop_speed: 2.0`; `scripts/eval_hold.py`, `reports/metrics/hold_*.csv`)

Trong 38 cảnh báo lưu từ webcam, mọi p đều ≥ 0,99, nên nâng θ không lọc được. Hai thay đổi:
- Thấy nằm rồi còn phải nằm yên thêm 1,5 s. Chiều cao thân được so với mốc **trước** cú ngã, để vẫn nhận ra người ngã dọc theo hướng camera.
- Mất khung xương thì chỉ báo khi đo được vai vừa hạ ≥ 2,0 thân/giây (trước đây luôn báo).

Phát lại pose đã lưu, giữ frame cuối thêm 5 s (giả định người nằm yên, vì clip hết ngay sau cú ngã):

| Tập | Ngã bắt được, trước → sau | Báo nhầm, trước → sau |
|---|---|---|
| UR Fall train+val (dùng để chọn) | 25/25 → 25/25 | 9/34 → 5/34 |
| FallVision train+val, mẫu 300 + 300 clip (dùng để chọn) | 176/300 → 154/300 | 1/300 → 1/300 |
| UR Fall test | 5/5 → 5/5 | 1/6 → 0/6 |
| FallVision test | 437/535 → 421/535 | 1/274 → 1/274 |

- Chạy cả YOLO trên video UR Fall test: 5/5 và 0/6 khi giữ hình cuối 5 s; chỉ **1/5** nếu không giữ, vì clip hết trước khi đủ 1,5 s.
- Đánh đổi: cảnh báo trễ thêm khoảng 1,5 s, và mất một phần recall trên FallVision. Người ngã rồi đứng dậy ngay sẽ không được báo.
- Mô hình đã train trên một phần train+val, nên các dòng train+val chỉ dùng để so trước/sau.
- **Chưa đo trên webcam thật.** Các bộ dữ liệu này có ít cảnh ngồi xổm lâu, là nguồn báo nhầm chính ở webcam.

**Lọc ngồi xổm chính diện và bắt cú ngã thấp (28/12/2026)** (`squat_knee: 0.4`, `min_drop_speed: 1.25 → 0.8`)

Hai lần thử webcam với bản 25/12 (người dùng tự xác nhận từng cảnh báo, không đếm được số cú ngã bị bỏ sót):

| Lần thử | Cảnh báo | Đúng | Báo nhầm |
|---|---|---|---|
| 25/12, khoảng 10 phút | 7 | 6 | 1 |
| 28/12, khoảng 9 phút | 5 | 2 | 3 |

Cả 4 báo nhầm là ngồi xổm quay mặt vào camera. Người dùng cũng báo có nhiều cú ngã từ tư thế ngồi/đứng không được báo; nhật ký lần 28/12 có 5 lần nghi ngã nhưng không thành cảnh báo.

- **Ngồi xổm chính diện:** thân ngắn lại trong ảnh nên bị coi là nằm. Giờ bỏ qua nếu thân thẳng (≤ 25°), hai vai dang rộng, đầu trên vai và gối thấp hơn vai ≥ 40% chiều cao bộ xương.
- **Cú ngã thấp:** ngã từ tư thế ngồi có quãng rơi ngắn nên vai hạ chậm hơn. Mốc tốc độ giảm từ 1,25 xuống 0,8 thân/giây.

Phát lại pose đã lưu, giữ frame cuối thêm 7 s:

| Tập | Ngã bắt được, trước → sau | Báo nhầm, trước → sau |
|---|---|---|
| UR Fall train+val (dùng để chọn) | 25/25 → 25/25 | 5/34 → 5/34 |
| FallVision train+val, mẫu 300 + 300 (dùng để chọn) | 154/300 → 174/300 | 1/300 → 1/300 |
| UR Fall test | 5/5 → 5/5 | 0/6 → 0/6 |
| FallVision test | 421/535 → 426/535 | 1/274 → 1/274 |

- Bộ lọc xổm được thiết kế từ chính vài ảnh webcam trên, và dữ liệu công khai không có báo nhầm kiểu này, nên **chưa chứng minh được trên webcam**.
- Đánh đổi: ngã ngửa thẳng ra xa camera, chân hướng về camera, có thể trông giống ngồi xổm và bị bỏ sót.
- FallVision test: 58/535 ca mô hình không hề nghi ngã; luật phía sau không cứu được các ca này.
- `privacy.log_pose` lưu tọa độ khớp (không có hình) vào `data/app/pose_log`, tự xóa sau 7 ngày. Phát lại bằng `python scripts/replay_pose_log.py`.

**Lọc ngồi xổm nhìn từ bên hông (28/12/2026, lần thử thứ hai trong ngày)** (`head_up: 0.3`)

Bản có `squat_knee` chạy webcam khoảng 8 phút: 5 cảnh báo, 4 đúng, 1 báo nhầm (ngồi xổm nhìn từ bên hông, thân nghiêng 40–52°, sát mốc 50°). Phát lại nhật ký khung xương cho lại đúng 5 cảnh báo này.

- **Dấu hiệu phân biệt:** người ngồi xổm vẫn ngẩng đầu cao hơn vai rõ rệt; ở cả 4 cảnh báo đúng, đầu ngang hoặc thấp hơn vai.
- **Luật mới:** thân nghiêng ≤ 60° mà đầu cao hơn vai ≥ 30% chiều dài thân thì không coi là nằm.

| Tập | Ngã bắt được, trước → sau | Báo nhầm, trước → sau |
|---|---|---|
| Nhật ký webcam 28/12 (dùng để thiết kế luật) | 4/4 → 4/4 cảnh báo đúng | 1 → 0 |
| UR Fall train+val (dùng để chọn) | 25/25 → 25/25 | 5/34 → 5/34 |
| FallVision train+val, mẫu 300 + 300 (dùng để chọn) | 174/300 → 172/300 | 1/300 → 1/300 |
| UR Fall test | 5/5 → 5/5 | 0/6 → 0/6 |
| FallVision test | 426/535 → 424/535 | 1/274 → 1/274 |

Luật được thiết kế từ đúng một báo nhầm, nên kết quả webcam trên không phải kiểm chứng độc lập; cần một lần thử mới.

**Bắt cú ngã từ thế xổm, ngã ra xa camera (28/12/2026, lần thử thứ ba trong ngày)** (`down_threshold: 0.7`, `down_head`, `down_hip`, `down_speed`)

Bản có `head_up` chạy khoảng 6 phút: 2 cảnh báo, đều đúng; ngồi xổm không còn bị báo. Nhưng ngã từ thế xổm ra xa camera không được báo: thân trong ảnh chỉ nghiêng 30–45° (dưới mốc 50°), quãng rơi ngắn nên có lần p không tới 0,99.

- **Luật mới:** đầu ngang hoặc thấp hơn vai, hông gần sàn (so với cỡ người lúc đứng) và giữ như vậy 1,5 s thì coi là ngã, chỉ cần p ≥ 0,7.

| Tập | Ngã bắt được, trước → sau | Báo nhầm, trước → sau |
|---|---|---|
| UR Fall train+val (dùng để chọn) | 25/25 → 25/25 | 5/34 → 7/34 |
| FallVision train+val, mẫu 300 + 300 (dùng để chọn) | 172/300 → 175/300 | 1/300 → 2/300 |
| UR Fall test | 5/5 → 5/5 | 0/6 → 0/6 |
| FallVision test | 424/535 → 424/535 | 1/274 → 2/274 |

- Phát lại hai nhật ký webcam 28/12: thêm 5 cú ngã trước đó bị bỏ sót, không có báo nhầm mới. Đúng/sai của 5 ca này do xem lại hình khung xương, chưa có người gán nhãn; luật cũng được thiết kế từ chính các nhật ký này.
- Tập test đã chạy hai lần cho luật này: lần đầu 421/535, lộ ra lỗi hủy oan khi người gục đầu rồi mới nằm ngang hẳn; số trong bảng là sau khi sửa.
- Đánh đổi: báo nhầm trên dữ liệu công khai tăng nhẹ. Ngồi gục đầu xuống gối lâu hơn 1,5 s có thể bị báo.
- Trong 10 s sau một cảnh báo, cú ngã tiếp theo của cùng người không tạo cảnh báo mới.

**Lần thử thứ tư ngày 28/12/2026 (bản có `down_threshold`)**

Khoảng 10 phút: 4 cảnh báo, người dùng xác nhận đúng cả 4, không có báo nhầm; ngồi xổm cúi đầu nhìn xuống sàn không bị báo. Xem lại khung xương thấy:

- **1 cú ngã bị bỏ sót (12:36:33):** bị xếp vào loại "tự nằm xuống từ từ" nên phải chờ 30 s. Đã sửa: đang chờ mà thấy đầu gục và vai vừa hạ ≥ 0,3 thân/giây thì chuyển sang xác nhận như một cú ngã.
- **3 đoạn chưa rõ (12:40:53, 12:41:04, 12:41:32):** người ở sát mép dưới khung hình, thân gần thẳng đứng trong ảnh, độ tin cậy của đầu chỉ 0,2–0,5. Không phân biệt được ngồi bệt với ngã ngửa, chân hướng về camera.

Sau khi sửa: UR Fall train+val 25/25 và 7/34 báo nhầm; FallVision train+val (mẫu 300 + 300) 175 → 179/300 và 2/300; UR Fall test 5/5 và 0/6; FallVision test 424/535 và 2/274 (không đổi). Phát lại ba nhật ký webcam không có cảnh báo nào ở các đoạn đã biết là ngồi xổm. Cảnh báo 12:36:45 không còn khi phát lại vì nằm trong 10 s chờ sau cảnh báo mới ở 12:36:34.

**Ngồi sàn rồi ngả lưng nằm bị báo nhầm (01/01/2027)**

Thử webcam 11:54–11:59: 7 cảnh báo, 4 báo nhầm, đều bắt đầu khi người đã ở sát sàn. Thêm hai luật:
- `floor_drop_speed` 3,6 và `floor_hip` 0,5: trước đó đã ngồi bệt (thân thẳng, hông sát cổ chân) thì vai phải hạ ≥ 3,6 thân/giây mới báo ngay; chậm hơn chỉ báo khi nằm quá 30 giây.
- ID cũ mất dấu nhưng chính người đó đang đứng dưới ID mới → không báo.

| Phát lại pose đã lưu (cũ → mới) | Ngã bắt được | Báo nhầm |
|---|---|---|
| Webcam 01/01/2027 (dùng để chỉnh) | 3/3 → 3/3 | 4 → 0 |
| UR Fall, 70 clip | 30/30 → 30/30 | 7/40 → 6/40 |
| FallVision, 150 + 150 clip (dùng để chỉnh) | 85 → 85 | 0 → không chạy lại |
| FallVision, 250 + 250 clip khác | 162 → 160 | 1 → 1 |

Các clip gồm cả phần đã dùng để train nên chỉ để so luật cũ với luật mới, không phải kết quả báo cáo. Mốc 3,6 lấy từ ít dữ liệu của một người. Người ngồi sàn rồi gục xuống chậm sẽ chỉ được báo sau 30 giây.

**Sửa tiếp sau lần thử webcam 12:10–12:17 (01/01/2027)**

3 cảnh báo, cả 3 báo nhầm khi nằm bình thường; lần thử này không có cú ngã nào nên chưa đo được khả năng bắt ngã. Nguyên nhân và cách sửa:
- Tốc độ hạ vai chia cho chiều dài thân trong ảnh; nằm quay đầu về camera thì thân co ngắn nên tốc độ bị thổi phồng (≈ 3 → 5), lại còn được dùng lại sau đó → chia cho chiều dài thân lúc còn ngồi, chỉ tính ~2 giây gần nhất.
- Đã nằm sẵn mà cử động nhẹ bị coi là cú ngã mới → thêm `lying_drop_speed` 2,0.
- Đo lại đúng cách: ngồi rồi nằm bình thường tối đa 2,66, cú ngã từ thế xổm 3,86 (chỉ một mẫu) → `floor_drop_speed` 3,6 → 3,2.

Phát lại: lần thử này 3 → 0 báo nhầm; lần 11:54 vẫn 3/3 ngã, 0 báo nhầm; UR Fall 30/30 ngã, 6/40 báo nhầm; FallVision 400 + 400 clip: 245 ngã (luật gốc 247), 1 báo nhầm (như luật gốc).

**Lần thử webcam 12:19–12:22 (01/01/2027)**

2 cảnh báo, người dùng đánh dấu cả 2 là báo nhầm; lần thử này cũng không có cú ngã nào.
- 12:21:07: đã nằm sẵn, chỉ nhích người. Tốc độ vẫn chia cho chiều dài thân lúc nằm (co ngắn) → luật "đã nằm sẵn" nay dùng cỡ người đo được trước đó: 4,46 → 1,68, dưới mốc 2,0. Phát lại: hết báo; UR Fall, FallVision và các nhật ký webcam trước không đổi.
- 12:22:02: nằm yên đủ 30 giây (`slow_lying_s`), đúng thiết kế lúc đó; sau đó luật này được tắt (xem dưới).

**Tắt luật nằm lâu (`slow_lying_s` 30 → 0, 01/01/2027)**

Theo yêu cầu người dùng: chỉ cú ngã nhanh mới báo, tự nằm xuống nghỉ thì không báo dù nằm bao lâu. Các chỗ phía trên ghi "nằm quá 30 giây thì báo" không còn áp dụng. Phát lại 10 nhật ký webcam: chỉ mất cảnh báo 12:22:02 (báo nhầm); UR Fall và FallVision không đổi.

**Giới hạn:** người ngất hoặc lả từ từ xuống sàn sẽ không được báo. Đặt lại `slow_lying_s: 30` (giây) để bật.

**Chống đẩy bị báo nhầm (webcam 12:29–12:36, 01/01/2027)**

2 cảnh báo: 12:34:55 ngã, đúng; 12:35:11 chống đẩy, báo nhầm (từ đứng hạ nhanh xuống sàn, vai hạ 3,95 thân/giây). Thêm `push_up` 0,3: trong lúc chờ xác nhận, nếu tay chống sàn và vai nhấc lên lại ≥ 30% chiều dài thân thì đếm lại 1,5 giây; sau đó nằm bẹp vẫn báo.

Phát lại: ca chống đẩy hết báo, 12:34:55 vẫn báo, các nhật ký webcam trước không đổi. UR Fall 30/30 ngã, 6/40 báo nhầm; FallVision 245/400 ngã, 1/400 báo nhầm (không đổi), 13 cú ngã báo muộn hơn 0,3–1,8 giây. Mới thử trên một lần chống đẩy, mặt hướng về camera; chưa thử góc ngang hoặc quay chân về camera. Chống đẩy xong nằm sấp nghỉ ngay vẫn có thể bị báo.

**Hai lần thử webcam 31/12/2026 và 01/01/2027 12:53**

| Lần thử | Bản | Ngã báo đúng | Báo nhầm | Bỏ sót |
|---|---|---|---|---|
| 31/12, 5 clip, ~7,5 phút | 28/12 | 3 | 2 (ngồi xổm) | ít nhất 6 (5 ngã từ ghế, 1 quay lưng về camera) |
| 01/01 12:53, ~4 phút | 01/01 (416bca3) | 4 | 2 | không thấy, xem lại mỗi giây một ảnh |

Hai báo nhầm lần 12:53 là cảnh báo #332 (12:55:42) và #337 (12:57:08): người thử xác nhận chỉ nằm xuống. Trong app, hai cảnh báo này đang ở trạng thái "đã xác nhận", không phải "báo động giả". Cùng một người, cùng căn phòng đã dùng để chỉnh luật nên chưa phải kiểm chứng độc lập.

Bản 01/01 phát lại theo cách đo của bản 28/12 (giữ khung cuối 7 giây): UR Fall phát triển 25/25 và 6/34 báo nhầm, kiểm tra 5/5 và 0/6; FallVision phát triển (mẫu 300 + 300) 178/300 và 2/300, kiểm tra 424/535 và 2/274. Độ trễ trên 5 chuỗi ngã UR Fall kiểm tra không đổi.

### 7.5 Tracker (`scripts/eval_tracking.py`, `reports/metrics/tracking_eval*.csv`)

Thử trên 11 clip một người và 6 clip ghép hai người cạnh nhau. "ID thừa" là số track vượt quá số người thật.

| Tracker | 1 người: ID thừa / phủ frame | 2 người: ID thừa / phủ frame |
|---|---|---|
| IoU (mặc định) | **0** / 0,84 | 3 / 0,88 |
| ByteTrack | 3 / 0,81 | 1 / 0,87 |
| BoT-SORT | **0** / 0,83 | **1** / 0,88 |

- IoU đủ tốt cho MVP một người.
- Với cảnh nhiều người nên dùng BoT-SORT: không sinh ID thừa với một người, và ít ID thừa hơn IoU khi có hai người.
- Đổi tracker trong `configs/alerts.yaml` (`tracker.type`).

### 7.6 Đánh giá offline trong giao diện (F07)

Tab "Đánh giá" (`/api/evaluation/run`) chạy lại mô hình đang dùng trên một split bất kỳ:
- hiển thị TP/FN/FP/TN, P/R/F1, đường PR và danh sách ca lỗi;
- **cảnh báo** nếu split được chọn đã dùng để huấn luyện.

## 8. Ứng dụng (mục 14–16)

- **Backend FastAPI:** REST `/api/*`, WebSocket `/ws/alerts`, stream MJPEG có vẽ skeleton.
- **Lưu trữ:** SQLite (`fall_events`, users, sessions, system_log).
- **Bảo mật / quyền riêng tư:**
  - đăng nhập cookie với hai vai trò admin/viewer;
  - ảnh thumbnail được làm mờ mặt;
  - dữ liệu tự xóa sau 7 ngày.
- **Mức hiển thị:**
  - INFO / SUSPECT / ALERT (ghi SUSPECT vào nhật ký, không phát âm thanh);
  - ACKNOWLEDGED khi người quản trị xác nhận;
  - SYSTEM_ERROR khi nguồn lỗi (đây là trạng thái camera, không phải ngã).
- **Máy trạng thái:** cooldown 10 s, đúng 1 sự kiện cho mỗi cú ngã. Khi pose kém thì chuyển sang UNKNOWN: không tăng bộ đếm và không tạo sự kiện.
- **Sơ đồ:** `reports/figures/10_kien_truc_he_thong.png`, `11_may_trang_thai.png` (Mermaid trong `docs/diagrams.md`). Ảnh giao diện ở `reports/figures/ui/`.
- **Ghi clip thử nghiệm:**
  - Nút "⏺ Ghi clip" trên Dashboard; bắt buộc tick ô đồng ý.
  - Mỗi clip gồm 14 kịch bản ngã / dễ nhầm / sinh hoạt, lưu cục bộ ở `data/recordings/` với mp4, timestamp thật và cảnh báo lúc ghi.
  - `scripts/eval_recordings.py` chạy lại pipeline và báo ngã bắt được, clip bị báo nhầm, **FA/giờ**.
  - Hướng dẫn quay an toàn: `docs/kich_ban_quay.md`.
  - Clip tự quay **chỉ dùng kiểm thử/demo**, không dùng để huấn luyện hay chỉnh ngưỡng.
- **Kiểm thử tự động:** 58 test (`tests/`), tất cả đạt.

## 9. Đối chiếu tiêu chí nghiệm thu (mục 3.2)

| Chỉ tiêu | Mục tiêu | Đo được | Trạng thái |
|---|---|---|---|
| Recall fall | ≥ 90% | FallVision CV: GRU **0,84** với pose YOLO26 (trước đó 0,75). Triển khai: **0,92** (test FallVision, trước đó 0,71); OOF dev 0,66; 5/5 ca (test UR Fall) | **Đạt trên test cố định, chưa đạt theo CV** (0,84). Còn 218 clip ngắn hơn cửa sổ. |
| Precision | ≥ 85% | FallVision CV: GRU 0,90. Triển khai: 0,998 (test FallVision); 0,71 (test UR Fall, 11 clip) | Đạt trên FallVision; **chưa đạt** trên UR Fall |
| Báo động giả | ≤ 1/giờ | Test FallVision: 1 FP / 0,25 giờ âm tính ≈ 4/giờ (bản cũ 7,5). OOF dev: ≈ 34/giờ (bản cũ 86) | **Chưa đạt**. Video âm tính là clip ngắn có kịch bản, chưa phải sinh hoạt thật. |
| Thời gian cảnh báo | trung vị ≤ 2 s sau impact | trung vị 0,03 s, P95 0,53 s (UR Fall, có nhãn impact) | **Đạt** |
| Thông lượng | ≥ 10 FPS | tối đa 22 FPS trên CPU | **Đạt** |
| Vận hành | 30 phút không crash | Đạt với cả mô hình cũ và mới (§7.3); lỗi nguồn → SYSTEM_ERROR (§7.4) | **Đạt** |

## 10. Quy trình — các điều chỉnh đã làm (minh bạch)

**Dữ liệu và split**
- Split FallVision ban đầu (ngẫu nhiên theo archive) đặt toàn bộ test-ngã ở bối cảnh giường và test-không-ngã ở bối cảnh đứng, tức là nhãn trùng với bối cảnh. Đã đổi sang split ghép bối cảnh **trước khi** dùng cho bất kỳ kết quả nào.

**Lưới ngưỡng**
- Lưới θ mở rộng xuống 0,1 sau khi thấy θ tối ưu chạm biên dưới 0,4.
- Sau đó mở rộng thêm lên 0,95 / 0,97 / 0,99 vì θ hiệu chỉnh chạm biên trên 0,9.
- Ma trận thí nghiệm được chạy lại toàn bộ sau mỗi lần mở rộng.

**Huấn luyện**
- Sửa lỗi early stopping khi gộp dữ liệu: trước đó chỉ dùng AUPRC window của ~10 clip UR Fall. Sau đó, ở lượt cuối, chuyển sang chọn checkpoint theo **F1 sự kiện** (mục 13.1).
- Thêm augment che khuất khớp, với seed tái lập được bằng `zlib.crc32` (`hash()` của Python thay đổi theo từng tiến trình).

**Sửa lỗi ảnh hưởng số liệu**
- Máy trạng thái coi t = 0 là "chưa có thời điểm", làm cooldown sai ở frame đầu. Đã sửa.
- Tử số FA/giờ trước đó đếm cả FP trên clip ngã. Đã sửa thành chỉ đếm FP trên clip âm tính.
- Benchmark tính trung bình có cả frame khởi động. Đã loại frame khởi động.

**Chọn ngưỡng và quy tắc hòa**
- Ở một lượt thử, quy tắc phá hòa khi chọn θ/k được quyết định sau khi đã xem test. Đã bỏ cách đó và chuyển sang chọn **chỉ trên OOF**, với quy tắc hòa chốt trước: F1 → ít FP hơn → k lớn hơn → θ cao hơn.
- Ngưỡng và k của mô hình triển khai **không** được chỉnh theo test.

**Thí nghiệm bổ sung (07/11/2026)**
- Augment degrade: quy tắc chọn được ghi vào `degrade_aug_protocol.md` **trước** khi chạy. Kết quả test chỉ được xem sau khi đã áp quy tắc trên dev. Kết luận: không đổi mô hình (§7.4).
- Chạy thêm seed 43, 44 cho ma trận FallVision (§3). Seed đổi cả khởi tạo lẫn cách chia 5 fold.

**Thí nghiệm bổ sung (13/11/2026)**
- Bước xác nhận sau ngã và điểm vận hành: quy tắc chốt trong `confirm_gate_protocol.md` trước khi có xác suất OOF. Kết luận: giữ cấu hình cũ (§7.4).

**Trích lại pose FallVision bằng YOLO26 (04–06/12/2026)** (§3b, §5)
- Phát hiện giả định 30 FPS sai với 27% clip; trích lại từ video gốc theo timestamp thật.
- Giữ nguyên split, quy trình train, cách chọn θ/k. Ma trận CV chạy lại cho 7 thí nghiệm T=20 (chưa chạy lại T=30, stride 5, thí nghiệm rò rỉ).
- Thay mô hình triển khai sau khi: (1) CV xác nhận cải thiện ở mọi mô hình, (2) realtime UR Fall không kém bản cũ, (3) soak test đạt. Test cố định đã được xem trước khi quyết định; quyết định không dựa vào nó.
- Phân tích cho thấy mức tăng đến từ việc sửa độ dài/thời gian clip, không phải từ YOLO26 tốt hơn (§3b).

## 11. Giới hạn và hướng phát triển

- **Khoảng cách miền** là hạn chế lớn nhất.
  - Ưu tiên quay ≥ 1 giờ video sinh hoạt và ngã mô phỏng an toàn tại môi trường triển khai (có sự đồng ý), dùng làm val/test.
  - Đo báo động giả/giờ trên video sinh hoạt thật.
- **Thống nhất bộ trích pose:** đã làm (12/2026, §3b). Chưa thử bản YOLO26 lớn hơn (s/m), có thể cải thiện pose nhưng chậm hơn khi chạy thật.
- **FallVision thiếu thông tin.** Không có subject_id hay mốc thời gian ngã (FPS đã đọc được từ video gốc), nên:
  - phải nhóm theo archive (cách thận trọng);
  - phải huấn luyện MIL;
  - độ trễ chỉ đo được trên UR Fall.
- **Dữ liệu bổ sung chưa có:**
  - SAFER (đang chờ Hugging Face cấp quyền);
  - IKAR (trang tải bị chặn từ mạng hiện tại).
- **Nhãn:** chưa có hai người gán độc lập; chỉ có kiểm tra chéo bằng AI (§2).
- **Số seed:** các cấu hình chính của ma trận FallVision đã chạy 3 seed (§3). Các biến thể T=30 và stride 5 vẫn mới chạy 1 seed.
- **Kịch bản ngã:** ngã mô phỏng bởi người trẻ khỏe, trên đệm. Ngã thật ở người cao tuổi có thể chậm hơn và kết thúc ở tư thế ngồi.
- **Phạm vi:** MVP một camera. Hệ thống không chẩn đoán y khoa và không thay thế người chăm sóc.
