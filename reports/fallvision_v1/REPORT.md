# Báo cáo kết quả thực nghiệm — Phát hiện té ngã qua camera

*Chạy ngày 05–06/11/2026 · Windows 10, CPU (không GPU), Python 3.10.11, PyTorch 2.14.1 CPU,
Ultralytics 8.4.202.* Mọi số liệu được sinh tự động bởi `scripts/` và lưu trong `reports/`.
Bản thử nghiệm đầu chỉ dùng UR Fall được lưu nguyên trong `reports/urfall_only/` (không dùng cho kết luận chính).

## 1. Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Dữ liệu | **FallVision** (train chính): 5 603 clip sau làm sạch (2 884 ngã / 2 719 không ngã), keypoint YOLOv7-pose có sẵn, nhãn mức clip. **UR Fall**: 70 chuỗi (30 ngã / 40 ADL), pose YOLO26n, nhãn onset/impact. |
| Đánh giá chính | FallVision: GroupKFold 5 fold **theo archive** (mỗi clip test 1 lần). External: train FallVision → test 70 clip UR Fall, không tinh chỉnh trên UR Fall. |
| Học sâu vs baseline (FallVision) | TCN 0,81 · GRU-bỏ-vận-tốc 0,81 · GRU 0,80 · RF 0,80 · MLP 0,79 · luật 0,74 (F1 cấp clip). Học sâu nhỉnh hơn, KTC 95% chồng lấn với RF. |
| Tổng quát hóa sang UR Fall | **Kém**: mô hình T=20 train FallVision báo nhầm trên 23–33/40 clip ADL UR Fall (F1 0,58–0,68). |
| V2 hard-negative | FallVision + UR Fall và **hiệu chỉnh θ trên UR Fall**: F1 UR Fall 0,75, báo nhầm 30 → 8/40 ADL, recall 0,77 (CV theo chuỗi UR Fall). |
| Mô hình triển khai | GRU FallVision + UR Fall. Preset mặc định *cân bằng* (θ 0,9, k 2): precision ~1,0 nhưng recall 0,42 (test FallVision) / 1 trên 5 ca (test UR Fall). Preset *ưu tiên phát hiện* (θ 0,9, k 1, chọn từ OOF): recall 0,68 / 5 trên 5 ca, precision 0,997 / 0,83. |
| Tốc độ / ổn định | Pipeline thật ≈ 21,6 FPS tối đa trên CPU (pose 45 ms, GRU 2,6 ms); soak 30 phút không crash. |

**Kết luận trung thực.** (1) Trên FallVision, mô hình theo thời gian (TCN/GRU) đạt F1 ~0,81, ngang
hoặc nhỉnh hơn Random Forest/MLP — chưa đủ bằng chứng thống kê là vượt trội. (2) **Khoảng cách miền dữ
liệu là vấn đề lớn nhất**: FallVision (clip không ngã phần lớn đứng/ngồi yên, quay bằng điện thoại,
keypoint YOLOv7) và UR Fall (ADL khó: cúi, quỳ, ngồi xổm, nằm xuống; Kinect; YOLO26) — mô hình tốt ở miền
này kém ở miền kia **theo cả hai chiều**. (3) Bổ sung hard-negative + hiệu chỉnh ngưỡng theo miền triển
khai giảm mạnh báo nhầm. (4) Mục tiêu Recall ≥ 90% và ≤ 1 báo động giả/giờ **chưa đạt** (§8). Hướng khắc
phục quan trọng nhất là dữ liệu từ chính môi trường triển khai (§9).

## 2. Dữ liệu

**FallVision** (`DATA_SOURCES.md`): 20 archive keypoint CSV tải thủ công, qua kiểm tra CRC; định dạng thật
long-format không có ID người (3 605 tệp có frame ≥ 2 người → tách khối 17 dòng, bám chủ thể theo IoU).
Làm sạch: bỏ 12 tệp rỗng, 223 bản sao nội dung y hệt, 26 clip < 10 frame. Clip ngắn (trung vị ngã 2,9 s,
không ngã 3,8 s); **672/5 603 clip (12%) ngắn hơn cửa sổ 2 s** → không có window nào. Nhóm chống rò rỉ =
archive (20 nhóm; mỗi archive một lớp, một bối cảnh). Split cố định **ghép bối cảnh**: val = giường
(ngã / không ngã), test = đứng (ngã / không ngã). FPS giả định 30 (bài báo: ≥ 30 FPS). Nhãn chỉ mức clip
→ huấn luyện **MIL** (túi = các window của clip ngã, lấy max-logit).

**UR Fall**: 70 chuỗi; onset = frame đầu nhãn 0, impact = frame đầu nhãn 1 (nhãn của tác giả); nhóm = chuỗi.

## 3. Ma trận thí nghiệm trên FallVision (CV 5 fold theo archive, seed 42)

Clip ngã là TP nếu có ≥ 1 cảnh báo; mỗi cảnh báo trên clip không ngã là FP. "Đánh giá được" = bỏ 672 clip
ngắn hơn cửa sổ (luôn FN/TN, không phản ánh mô hình). External = train split FallVision cố định, θ/k chọn
trên val FallVision, test 70 clip UR Fall (TP/FN/FP/TN theo sự kiện; FP đếm từng cảnh báo).

| Thí nghiệm | P | R | F1 (KTC 95%) | F1 đánh giá được | AUPRC clip | External UR Fall F1 (TP/FN/FP/TN) |
|---|---|---|---|---|---|---|
| B0 Luật T=20 | 0,79 | 0,70 | 0,74 [0,73–0,76] | 0,81 | 0,79 | 0,58 (26/4/34/7) |
| B1 MLP T=20 | 0,87 | 0,73 | 0,79 [0,78–0,81] | 0,86 | 0,84 | 0,62 (27/3/30/10) |
| B1 RF T=20 | 0,84 | 0,76 | 0,80 [0,79–0,81] | 0,87 | 0,86 | 0,61 (27/3/32/8) |
| **M1 GRU T=20** | 0,90 | 0,72 | 0,80 [0,79–0,81] | 0,87 | 0,86 | 0,62 (27/3/30/10) |
| GRU chỉ tọa độ | 0,84 | 0,69 | 0,76 [0,75–0,77] | 0,82 | 0,85 | **0,68** (27/3/23/17) |
| GRU bỏ vận tốc | 0,90 | 0,73 | 0,81 [0,80–0,82] | 0,88 | 0,88 | 0,61 (27/3/31/9) |
| **M2 TCN T=20** | **0,91** | 0,73 | **0,81** [0,80–0,82] | **0,88** | 0,87 | 0,60 (24/6/26/14) |
| GRU T=30 | 0,86 | 0,43 | 0,58 [0,56–0,59] | 0,85 | 0,72 | 0,43 |
| MLP T=30 / Luật T=30 | 0,87 / 0,71 | 0,44 / 0,43 | 0,58 / 0,54 | 0,86 / 0,76 | 0,71 / 0,67 | 0,37 / 0,42 |

Nguồn: `reports/experiments.csv`; hình `figures/01_event_f1_comparison.png`, `01b_external_urfall_f1.png`,
`02_pr_curves_window.png` (PR cấp window trên UR Fall external).

**Nhận định.**
1. **Học sâu theo thời gian**: TCN/GRU có precision cao nhất (0,90–0,91) và F1 nhỉnh nhất (0,80–0,81), nhưng
   RF đạt 0,80 với KTC chồng lấn — chưa thể khẳng định học sâu vượt trội trên FallVision. TCN ít tham số hơn
   GRU (103 k vs 178 k) và nhanh hơn (2,4 ms vs 2,9 ms/window).
2. **Ablation đặc trưng**: chỉ dùng tọa độ khớp giảm F1 FallVision (0,80 → 0,76) nhưng lại **tổng quát hóa
   tốt nhất** sang UR Fall (0,68; ít clip ADL bị báo nhầm nhất: 23/40) — đặc trưng động học tường minh giúp
   trong miền nhưng dễ khớp vào phân bố vận tốc của FallVision. Bỏ riêng 4 kênh vận tốc không thay đổi đáng kể.
3. **T = 30 kém hẳn T = 20** chủ yếu vì clip ngắn: 2 030/5 603 clip ngắn hơn 3 s → không có window; trên các
   clip đánh giá được, T = 30 chỉ thấp hơn T = 20 khoảng 0,01–0,04.
4. **Rò rỉ dữ liệu** (UR Fall, GRU): chia ngẫu nhiên theo window F1 window **0,96** so với **0,82** khi chia
   theo chuỗi (`figures/06_leakage_split.png`).
5. **Ngưỡng**: θ chọn trên val FallVision thường thấp (0,1–0,3) — xác suất mô hình MIL không được hiệu chỉnh;
   ngưỡng thấp là một nguyên nhân gây báo nhầm khi sang UR Fall (xem §4).

## 4. V2 hard-negative (mục 6.4) — `reports/hard_negative.csv`, `figures/09_hard_negative.png`

So sánh trên **cùng 5 fold UR Fall theo chuỗi** (mỗi clip UR Fall test đúng 1 lần, bởi mô hình chưa thấy nó):

| Biến thể | P | R | F1 UR Fall (KTC 95%) | ADL báo nhầm | F1 test FallVision |
|---|---|---|---|---|---|
| A. Chỉ FallVision (θ từ val FallVision) | 0,47 | 0,90 | 0,62 [0,49–0,73] | 30/40 | 0,83 |
| A2. Chỉ FallVision, θ hiệu chỉnh trên val UR Fall | 0,52 | 0,77 | 0,62 [0,48–0,75] | 21/40 | — |
| B. Chỉ UR Fall | 0,81 | 0,70 | 0,75 [0,61–0,86] | **5/40** | — |
| C. FallVision + UR Fall (θ từ val gộp) | 0,53 | 0,87 | 0,66 [0,52–0,77] | 22/40 | 0,82 |
| **C2. FallVision + UR Fall, θ hiệu chỉnh trên val UR Fall** | 0,74 | 0,77 | **0,75** [0,62–0,86] | 8/40 | 0,76 |

* Gộp dữ liệu (C) giảm báo nhầm một phần (30 → 22), nhưng θ vẫn chọn trên val gộp bị FallVision áp đảo
  (~420 clip FallVision vs ~12 clip UR Fall) → θ = 0,1–0,2.
* Hiệu chỉnh θ riêng (A2) giảm báo nhầm 30 → 21 nhưng mất recall. **Gộp + hiệu chỉnh (C2)** giảm báo nhầm
  30 → 8 với recall 0,77; F1 ngang mô hình chỉ UR Fall (B). Đổi lại, F1 trên test FallVision giảm 0,83 → 0,76
  (θ hiệu chỉnh cho UR Fall quá cao với FallVision).
* θ hiệu chỉnh thường chạm biên trên của lưới (0,9) → nên mở rộng lưới lên 0,95–0,99 (chưa làm).

## 5. Mô hình triển khai (`models/gru/latest`)

GRU T=20 (177 857 tham số), train trên FallVision train (16 archive) + UR Fall train (49 chuỗi), early
stopping theo AUPRC cấp clip trên toàn bộ val (431 clip; epoch tốt nhất 10). θ, k chọn bằng dự đoán
out-of-fold GroupKFold trên **59 clip UR Fall train+val** (cách C2) — chốt trước khi xem test.

| Tập | Clip | TP/FN/FP/TN | Precision | Recall | F1 (KTC 95%) | Trễ trung vị |
|---|---|---|---|---|---|---|
| OOF dev (FallVision + UR Fall) | 4 898 | 969/1 428/180/2 321 | 0,84 | 0,40 | 0,55 [0,53–0,57] | 0,27 s |
| Test FallVision (đứng, ghép bối cảnh) | 764 | 215/297/1/251 | **0,995** | 0,42 | 0,59 [0,55–0,63] | — |
| Test UR Fall | 11 | 1/4/0/6 | 1,00 | 0,20 | 0,33 [0,0–0,8] | 0,10 s |

**Hai điểm vận hành** (`scripts/operating_points.py`, chọn chỉ từ bảng OOF trên UR Fall; chọn được trong giao diện):

| Preset | Tiêu chí (chốt trước) | θ, k | OOF UR Fall (P / R) | Test FallVision TP/FN/FP/TN (R / P) | Test UR Fall TP/FN/FP/TN |
|---|---|---|---|---|---|
| *Cân bằng* (mặc định) | F1 OOF cao nhất | 0,9 · 2 | 0,72 / 0,72 | 215/297/1/251 (0,42 / 0,995) | 1/4/0/6 |
| *Ưu tiên phát hiện* | recall OOF cao nhất với precision OOF ≥ 0,6 | 0,9 · 1 | 0,65 / 0,80 | 348/164/1/251 (**0,68** / 0,997) | **5/0/1/5** |

⚠ Preset mặc định **quá bảo thủ**: k = 2 cần 2 lượt suy luận liên tiếp ≥ θ — khó đạt khi người mất khỏi khung
ngay sau chạm sàn (UR Fall) hoặc clip ngắn (FallVision). Trên OOF, k = 2 (F1 0,72) chỉ hơn k = 1 (0,71) rất ít.
Với bài toán cảnh báo té ngã (bỏ sót nguy hiểm hơn báo nhầm), **khuyến nghị dùng preset "ưu tiên phát
hiện"**. *Minh bạch:* khuyến nghị này đưa ra **sau khi** đã xem kết quả test của cả hai preset, nên cần
được xác nhận lại trên dữ liệu mới. Tập test UR Fall chỉ 11 clip → KTC rất rộng.

Kiểm tra chéo (chỉ để hiểu khoảng cách miền, không dùng chọn mô hình): mô hình chỉ train UR Fall (bản thử)
trên test FallVision: recall 0,36, precision 0,99.

## 6. Phân tích tình huống thất bại — `reports/error_analysis.csv`, `figures/08_failure_cases.png`

15 ca thất bại của cách tiếp cận C2 trên UR Fall (CV theo chuỗi, mỗi clip test 1 lần). Cơ chế xác định từ dữ
liệu (số window, UNKNOWN, max p, θ/k của fold); mô tả hành vi do rà soát trực tiếp frame
(`reports/manual_review_notes_c2.csv`).

| Nhóm | Clip | Cơ chế | Quan sát |
|---|---|---|---|
| FN — clip ngắn hơn cửa sổ | fall-16, fall-21, fall-22 | 0 window | Clip 1,8 s bắt đầu ngay trước khi ngã — giới hạn đánh giá offline (khi chạy thật camera có lịch sử liên tục) |
| FN — không đủ k | fall-18 | 1 window (p ≈ 1,0), fold yêu cầu k = 2 | Clip 2,1 s |
| FN — mất pose khi chạm sàn | fall-19, fall-25, fall-29 | p tối đa 0,67–0,77 < θ 0,9 | Người nằm sát mép dưới khung, thân/đầu bị cắt, YOLO mất pose ngay tại impact |
| FP — quỳ / bò / chống tay | adl-30, adl-32, adl-34, adl-38 | p 0,79–1,0 | Quỳ, chống tay hoặc bò sát sàn, thường ở mép dưới khung |
| FP — cúi / ngồi xổm | adl-01, adl-05, adl-12 | p 0,92–1,0 | Ngồi xổm gập người, cúi nhặt đồ (adl-12 trong phòng thiếu sáng) |
| FP — nằm xuống chủ động | adl-37 | p 0,93 | Chủ động nằm xuống giường |

**Nhóm nguyên nhân**: (a) clip quá ngắn so với cửa sổ 2 s (cả UR Fall và 12% FallVision); (b) mất pose khi
người nằm sát mép dưới khung (UR Fall: trung bình 49% frame sau chạm sàn không phát hiện được người);
(c) hành vi giống ngã (quỳ, cúi, ngồi xổm, nằm xuống) — FallVision gần như không có loại âm tính khó này;
(d) yêu cầu k lượt xác nhận với clip ngắn.

**Hướng cải thiện**: đặt camera cao/xa để người nằm vẫn trong khung; coi "mất track ngay sau chuyển động rơi
nhanh" là tín hiệu SUSPECT; bổ sung nhiều hard-negative quỳ/cúi/nằm; trích lại pose FallVision bằng cùng
YOLO26; hiệu chỉnh xác suất (temperature scaling) theo miền; mở rộng lưới θ.

## 7. Hiệu năng & ổn định

`scripts/benchmark.py` chạy **đúng code của app** (pose → tracker → buffer → GRU → engine) trên 6 video
UR Fall, không giới hạn tốc độ, đã loại frame khởi động (`reports/metrics/benchmark.json`):

| Chỉ số | Giá trị |
|---|---|
| Pose YOLO26n (CPU, 640) | trung bình 45,4 ms, trung vị 44,7 ms, P95 51,6 ms |
| Classifier GRU PyTorch / ONNX Runtime | 2,25 ms / 0,42 ms mỗi window (sai khác đầu ra 5·10⁻⁷) |
| Tổng mỗi frame | trung bình 46,3 ms (P95 52,7 ms) → **21,6 FPS** tối đa |

**Nhất quán offline ↔ realtime**: video demo (pipeline realtime) trên 11 clip UR Fall tập test cho đúng cùng
kết quả với đánh giá offline ở cả hai preset (cân bằng: 1/5 ngã, 0/6 ADL báo nhầm; ưu tiên phát hiện: 5/5 ngã,
1/6 ADL báo nhầm — adl-02, ngồi xổm cúi nhặt đồ). Video demo lưu lossless (FFV1) vì nén lại bằng mp4v làm
đảo quyết định ở ca sát ngưỡng (bản thử: fall-17 p 0,85 → 0,58).

**Soak test** (`scripts/soak_test.ps1`, 05/11/2026; app + mô hình bản thử, video lặp 30 phút): 60/60 lần lấy
mẫu RUNNING, 17 796 frame, FPS 9,8–10,1 (giới hạn mục tiêu 10), độ trễ end-to-end trung bình 60 ms (tối đa
79 ms), bộ nhớ 412,6 → 415,6 MB (không rò rỉ), không lỗi. Kiến trúc mô hình và đặc trưng không đổi khi thay
trọng số → kết luận về ổn định vẫn áp dụng.

## 8. Đối chiếu tiêu chí nghiệm thu (mục 3.2)

| Chỉ tiêu | Mục tiêu | Đo được | Trạng thái |
|---|---|---|---|
| Recall fall | ≥ 90% | FallVision CV 0,72–0,76 (0,81–0,89 trên clip đánh giá được); triển khai 0,42 (cân bằng) / 0,68 (ưu tiên phát hiện) trên test FallVision | **Chưa đạt** |
| Precision | ≥ 85% | FallVision CV 0,84–0,91; triển khai 0,995–0,997 (test FallVision) | Đạt trên FallVision; UR Fall: 0,74 (C2, CV) |
| Báo động giả | ≤ 1/giờ | FallVision: OOF 180 FP / 2,7 giờ âm tính ≈ 67/giờ; test 1 FP / 0,27 giờ ≈ 3,7/giờ | **Chưa đạt** (video âm tính là clip ngắn có kịch bản, chưa phải sinh hoạt thật) |
| Thời gian cảnh báo | trung vị ≤ 2 s sau impact | 0,10–0,27 s (UR Fall, có nhãn impact) | **Đạt** |
| Thông lượng | ≥ 10 FPS | 21,6 FPS tối đa trên CPU | **Đạt** |
| Vận hành | 30 phút không crash | Đạt (§7) | **Đạt** |

## 9. Quy trình — các điều chỉnh đã làm (minh bạch)

* Split FallVision ban đầu (ngẫu nhiên theo archive) đặt toàn bộ test-ngã ở bối cảnh giường và test-không-ngã
  ở bối cảnh đứng → đổi sang split ghép bối cảnh **trước khi** dùng cho bất kỳ kết quả nào.
* Lưới θ mở rộng xuống 0,1 sau khi thấy θ tối ưu chạm biên dưới 0,4; ma trận chạy lại toàn bộ.
* Phát hiện lỗi early stopping khi gộp dữ liệu (dùng AUPRC window của ~10 clip UR Fall thay vì toàn bộ val) →
  sửa thành AUPRC cấp clip trên toàn bộ val khi có clip chỉ mang nhãn clip; chạy lại V2 và mô hình triển khai.
* Ngưỡng/k của mô hình triển khai **không** được chỉnh theo test; preset "ưu tiên phát hiện" chọn bằng tiêu chí
  chốt trước trên OOF, nhưng khuyến nghị dùng nó được đưa ra sau khi xem test (§5).

## 10. Giới hạn và hướng phát triển

* **Khoảng cách miền** là hạn chế lớn nhất. Ưu tiên: quay ≥ 1 giờ video sinh hoạt + ngã mô phỏng an toàn tại
  môi trường triển khai (có đồng ý), dùng làm val/test; đo báo động giả/giờ trên video sinh hoạt thật.
* Thống nhất bộ trích pose (FallVision dùng YOLOv7-pose, UR Fall/app dùng YOLO26n) — trích lại pose FallVision từ
  video gốc bằng YOLO26 (cần tải video ~50 GB).
* FallVision thiếu subject_id, FPS từng clip, mốc thời gian ngã → nhóm theo archive (thận trọng), FPS giả định 30,
  huấn luyện MIL; độ trễ chỉ đo được trên UR Fall. Có thể gán nhãn onset/impact cho một tập test FallVision bằng
  `scripts/label_tool.py` (cần video).
* Mới chạy 1 seed cho ma trận FallVision (bản thử UR Fall chạy 3 seed: `reports/urfall_only/`).
* Té ngã mô phỏng bởi người trẻ khỏe trên đệm; ngã thật ở người cao tuổi có thể chậm, kết thúc ở tư thế ngồi.
* MVP 1 camera; tracker IoU đơn giản. Hệ thống không chẩn đoán y khoa, không thay thế người chăm sóc.
