# Báo cáo kết quả thực nghiệm — Phát hiện té ngã qua camera

*Ngày chạy: 05/11/2026 · Máy: Windows 10, CPU (không GPU), Python 3.10.11, PyTorch 2.14.1 CPU,
Ultralytics 8.4.202 (yolo26n-pose).* Mọi số liệu dưới đây được sinh tự động bởi các script
trong `scripts/` và lưu tại `reports/` — không có số nhập tay. Lệnh tái lập: xem `README.md` §3.

## 1. Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Dữ liệu đã dùng | UR Fall: 70 chuỗi (30 ngã, 40 ADL; tổng 99 s ngã + 4,9 phút ADL). FallVision **chưa dùng** (Dataverse chặn tải tự động — cần tải thủ công, xem `DATA_SOURCES.md`). |
| Mô hình chính | YOLO26n-pose (pretrained, không train lại) + GRU 2 lớp (177 857 tham số) trên cửa sổ 2 s @10 FPS |
| Đánh giá chính | CV 5 fold **theo chuỗi** (không rò rỉ), 3 seed, F1 cấp sự kiện |
| GRU (T=20) | F1 sự kiện **0,77 ± 0,01** (3 seed); P 0,79 · R 0,74; trễ trung vị **0,30 s** sau impact |
| Baseline tốt nhất | MLP / Random Forest trên thống kê window: F1 **0,81 ± 0,04 / 0,81 ± 0,05** |
| Baseline luật | F1 0,66 ± 0,01 |
| Tốc độ pipeline thật | **≈ 17–18 FPS** tối đa trên CPU (pose ≈ 55 ms, classifier 2,8 ms; ONNX 0,5 ms) |
| Video demo | `reports/demo/demo_urfall_test.mp4` — 11 clip tập test: 5/5 ngã được cảnh báo, 0/6 ADL báo nhầm |
| Ổn định | Soak test 30 phút: không crash, 10 FPS, bộ nhớ ổn định ≈ 415 MB (§7) |

**Kết luận trung thực.** Trên UR Fall, mô hình học sâu theo thời gian (GRU/TCN) **chưa vượt** baseline
thống kê (MLP/RF) — khác biệt nằm trong khoảng dao động (KTC 95% chồng lấn). Lý do khả dĩ: bộ dữ liệu
quá nhỏ (≈ 80 window dương) để GRU khai thác thứ tự thời gian, trong khi các thống kê
(vận tốc hông, góc thân) đã gần như đủ tách lớp. Lợi thế của GRU cần được kiểm chứng trên FallVision
(≈ 6 000 clip). Các mục tiêu Recall ≥ 90% và ≤ 1 báo động giả/giờ **chưa đạt / chưa đo được** (§6).

## 2. Thiết lập

* **Tiền xử lý**: lấy mẫu lại 10 FPS theo timestamp; khớp conf < 0,3 coi là thiếu, nội suy ≤ 3 mẫu,
  có mask; cửa sổ T = 20 (2 s), stride 3 (0,3 s); cửa sổ < 60% frame có vai+hông → `UNKNOWN`.
* **Đặc trưng (62/frame)**: 17 khớp tương đối hông-giữa chia chiều dài thân, mask, dịch chuyển hông,
  sin/cos góc thân, tỷ lệ cao/rộng bbox, vận tốc hông/góc/chiều cao (theo giây thật).
* **Nhãn window (UR Fall)**: onset = frame đầu nhãn 0, impact = frame đầu nhãn 1;
  window dương nếu chứa impact và kết thúc ≤ 1,5 s sau impact; window giao vùng ngã còn lại bỏ qua.
* **Chia tập**: nhóm = chuỗi (UR Fall không công bố subject_id). CV 5 fold phân tầng theo nhãn;
  mỗi fold: 1 fold test, 1 fold val (early stopping + chọn θ, k), 3 fold train.
* **Huấn luyện**: AdamW lr 1e-3, wd 1e-4, batch 64, ≤ 60 epoch, patience 10 theo AUPRC val,
  BCE với pos_weight; augment lật ngang (đổi trái/phải) + nhiễu tọa độ 0,02 thân.
* **Sự kiện**: θ ∈ {0,4…0,9}, k ∈ {1…4} quét trên val; cooldown 10 s.
  TP nếu cảnh báo trong [onset − 1 s, impact + 3 s]; FA/giờ = FP trên video âm tính / giờ video âm tính.

## 3. Ma trận thí nghiệm (UR Fall, CV 5 fold, seed 42; ± = độ lệch chuẩn qua 3 seed)

| Thí nghiệm | P sự kiện | R sự kiện | F1 sự kiện (KTC 95%) | F1 3 seed | TP/FN/FP | Trễ trung vị | F1 window | AUPRC window |
|---|---|---|---|---|---|---|---|---|
| B0 Luật T=20 | 0,64 | 0,70 | 0,67 [0,52–0,79] | 0,66 ± 0,01 | 21/9/12 | 0,20 s | 0,61 | 0,42 |
| B0 Luật T=30 | 0,50 | 0,27 | 0,35 [0,15–0,52] | 0,37 ± 0,04 | 8/22/8 | 0,60 s | 0,45 | 0,33 |
| B1 MLP T=20 | 0,92 | 0,73 | **0,81** [0,68–0,91] | **0,81 ± 0,04** | 22/8/2 | 0,15 s | 0,80 | 0,90 |
| B1 MLP T=30 | 0,90 | 0,30 | 0,45 [0,24–0,63] | 0,41 ± 0,09 | 9/21/1 | 0,90 s | 0,66 | 0,75 |
| B1 RF T=20 | 1,00 | 0,63 | 0,78 [0,63–0,89] | **0,81 ± 0,05** | 19/11/0 | 0,23 s | 0,85 | 0,96 |
| **M1 GRU T=20** | 0,81 | 0,73 | 0,77 [0,64–0,89] | 0,77 ± 0,01 | 22/8/5 | 0,30 s | 0,82 | 0,86 |
| GRU chỉ tọa độ | 0,61 | 0,63 | 0,62 [0,46–0,75] | 0,59 ± 0,03 | 19/11/12 | 0,27 s | 0,70 | 0,76 |
| GRU bỏ vận tốc | 0,71 | 0,67 | 0,69 [0,54–0,81] | 0,73 ± 0,05 | 20/10/8 | 0,30 s | 0,77 | 0,76 |
| GRU T=30 | 0,62 | 0,27 | 0,37 [0,18–0,55] | 0,38 ± 0,09 | 8/22/5 | 0,60 s | 0,61 | 0,64 |
| M2 TCN T=20 | 0,74 | 0,77 | 0,75 [0,63–0,87] | 0,76 ± 0,03 | 23/7/8 | 0,10 s | 0,74 | 0,85 |
| GRU split ngẫu nhiên (rò rỉ) | — | — | — | — | — | — | **0,96** | 0,99 |

Nguồn: `reports/experiments.csv`, `reports/experiments_seeds.csv`; hình `figures/01`, `02`, `06`.

**Nhận định**

1. **Đặc trưng động học tường minh quan trọng**: GRU chỉ dùng tọa độ khớp giảm F1 từ 0,77 → 0,59;
   bỏ riêng 4 kênh vận tốc giảm còn 0,73. Mô hình nhỏ chưa tự học tốt vận tốc từ tọa độ với ít dữ liệu.
2. **T = 30 kém hơn nhiều T = 20** ở mọi mô hình: clip ngã UR Fall trung bình chỉ 3,3 s, cửa sổ 3 s
   gần bằng cả clip → còn rất ít window dương / window hợp lệ. Đây là giới hạn của dữ liệu, không
   phải kết luận chung về độ dài cửa sổ.
3. **Rò rỉ dữ liệu**: chia ngẫu nhiên theo window cho F1 window 0,96 so với 0,82 khi chia theo
   chuỗi — chênh 0,14 do các window chồng lấn của cùng một chuỗi rơi vào cả train và test.
4. **GRU vs baseline**: MLP/RF đạt F1 cao hơn GRU nhưng KTC 95% chồng lấn; RF có precision cao
   nhất (0 FP) nhưng recall thấp nhất trong nhóm T=20. Chưa có bằng chứng thống kê rằng mô hình
   nào vượt trội trên UR Fall.
5. **Độ trễ**: mọi mô hình T=20 báo trong vòng < 1 s sau impact (trung vị 0,1–0,3 s) — đạt mục tiêu ≤ 2 s.

## 4. Mô hình triển khai (`models/gru/latest`)

GRU T=20, train trên 49 clip (split cố định 70/15/15 theo nhóm), early stopping trên 10 clip val
(epoch tốt nhất 5). **θ = 0,85, k = 1** được chọn bằng dự đoán *out-of-fold* GroupKFold trên
59 clip train+val (không dùng test).

| Tập | Clip | TP/FN/FP/TN | Precision | Recall | F1 | Trễ trung vị |
|---|---|---|---|---|---|---|
| OOF train+val | 59 | 21/4/4/30 | 0,84 | 0,84 | 0,84 [0,71–0,94] | 0,20 s |
| Test (khóa) | 11 | 5/0/0/6 | 1,00 | 1,00 | 1,00 | 0,40 s |

⚠ Tập test chỉ có 5 clip ngã / 6 clip ADL (≈ 40 s video âm tính) — kết quả 100% **không**
đại diện; số OOF trên 59 clip (F1 0,84) và số CV ở §3 đáng tin hơn.

*Ghi chú quy trình (minh bạch):* trong quá trình phát triển, tập test đã được xem 2 lần với hai
luật phá hòa khác nhau khi chọn θ/k trên tập val 10 clip (k=1: R 0,8; k=3: R 0,2). Nhận thấy val
quá nhỏ để chọn ngưỡng, phương pháp được đổi sang OOF trên train+val và chốt **trước** khi chạy
lại; không chọn phương pháp theo kết quả test.

## 5. Phân tích tình huống thất bại (13 ca — `reports/error_analysis.csv`, `figures/08_failure_cases.png`)

Cơ chế được xác định từ dữ liệu (số window, UNKNOWN, max p, θ/k của fold); mô tả hành vi do
rà soát trực tiếp frame (`reports/manual_review_notes.csv`).

| Clip | Loại | Cơ chế | Quan sát |
|---|---|---|---|
| fall-16, fall-21, fall-22 | FN | Clip 1,8 s < cửa sổ 2 s → **không có window** | Clip bắt đầu ngay trước khi ngã. Giới hạn của đánh giá offline; khi chạy thật camera có lịch sử liên tục. |
| fall-18 | FN | 1 window duy nhất (p 0,98), fold yêu cầu k=2 | Clip 2,1 s — không thể đủ 2 lượt xác nhận |
| fall-05 | FN | p 0,93 ≥ θ nhưng không đủ k=2 lượt liên tiếp | Người nằm sát mép dưới, pose mất ngay sau impact |
| fall-27 | FN | p tối đa 0,60 < θ 0,9 | Đầu bị cắt khỏi khung khi nằm, pose mất tại impact |
| fall-13 | FN | p tối đa 0,80 < θ 0,9 | **Có 2 người** trong khung — bộ chọn chủ thể bám vào người đang đứng |
| fall-03 | FN | p tối đa 0,02 | Ngã từ ghế kết thúc ở tư thế **ngồi**, thân gần thẳng → bỏ sót thật |
| adl-04 | FP | p 0,93 | Cúi gập người nhặt đồ (phòng khác) |
| adl-33 | FP | p 1,00 | Ngồi xổm/quỳ sát mép khung cạnh ghế, pose bị cắt |
| adl-35 | FP | p 0,94 | Chủ động cúi/nằm xuống sàn cạnh ghế |
| adl-39 | FP | p 0,97 | Ngồi/cúi xuống sàn cạnh giường ở mép dưới khung |
| adl-19 | FP | p 0,98 | Phòng thiếu sáng, pose nhiễu/mất |

**Nhóm nguyên nhân**: (a) mất pose khi người nằm sát mép dưới khung — trung bình **49%** frame sau
chạm sàn không phát hiện được người, confidence giảm 0,91 → 0,33 (`notebooks/02_pose_audit`);
(b) clip quá ngắn so với cửa sổ; (c) hành vi giống ngã (cúi, ngồi xổm, nằm xuống chủ động);
(d) đa người; (e) ngã kết thúc ở tư thế ngồi.

**Hướng cải thiện**: đặt camera cao/xa để người nằm vẫn trong khung; pose lớn hơn (yolo26m bắt
16/38 frame nằm so với 8/38 của bản n trên fall-01, nhưng chậm ≈ 4×) hoặc fine-tune pose cho người
nằm; coi "mất track ngay sau chuyển động rơi nhanh" là tín hiệu SUSPECT; bổ sung hard-negative
(cúi, ngồi xổm, nằm chủ động) — mục V2 của tài liệu; thay tracker IoU bằng ByteTrack khi đa người;
thêm lớp "ngã ngồi".

## 6. Đối chiếu tiêu chí nghiệm thu (mục 3.2 tài liệu định hướng)

| Chỉ tiêu | Mục tiêu | Đo được | Trạng thái |
|---|---|---|---|
| Recall fall | ≥ 90% | CV: 0,74 ± 0,05 (GRU), 0,74 (TCN); test 5/5 (n quá nhỏ) | **Chưa đạt** trên CV |
| Precision | ≥ 85% | CV: 0,79 (GRU); 0,96 (MLP); 1,00 (RF) | GRU chưa đạt; MLP/RF đạt |
| Cảnh báo giả | ≤ 1 / giờ | UR Fall chỉ có 4,9 phút ADL (toàn cảnh gây nhầm) → CV GRU 60,7/giờ, OOF 56/giờ | **Không đo được tin cậy** — cần video sinh hoạt dài (≥ 1 giờ) |
| Thời gian cảnh báo | trung vị ≤ 2 s sau impact | 0,30 s (GRU CV), P95 < 1 s | **Đạt** |
| Thông lượng | ≥ 10 FPS | 17–18 FPS tối đa (CPU); app chạy ổn định 10 FPS (giới hạn mục tiêu) | **Đạt** |
| Vận hành | không crash 30 phút | 30 phút, 17 796 frame, 10 FPS ổn định, bộ nhớ không tăng | **Đạt** (video file) |

## 7. Hiệu năng & ổn định

`scripts/benchmark.py` chạy **đúng code của app** (pose → tracker → buffer → GRU → engine) trên
6 video UR Fall, không giới hạn tốc độ (`reports/metrics/benchmark.json`):

| Chỉ số | Giá trị |
|---|---|
| Pose YOLO26n (CPU, 640) | 57,5 ms/frame (P95 61,5) |
| Classifier GRU PyTorch / ONNX Runtime | 2,34 ms / 0,50 ms mỗi window (sai khác đầu ra 1e-6) |
| Tổng mỗi frame | 58,5 ms (P95 63,2) → **17,1 FPS** tối đa (lần đo trước: 18,1 FPS — dao động do tải máy) |
| Độ trễ end-to-end trong app (capture → hiển thị) | trung bình 60 ms, tối đa 79 ms (soak test) |

**Tính nhất quán offline ↔ realtime và độ nhạy với nén video.** Chạy pipeline realtime trên đúng
frame gốc mà bước đánh giá offline dùng cho 5 clip ngã tập test → 5/5 cảnh báo, thời điểm khớp
offline (logic hai đường nhất quán). Nhưng khi nạp bản video *đã nén lại* bằng mp4v: fall-17
(ca sát ngưỡng, p = 0,85 = θ) tụt còn p = 0,58 → bỏ sót; fall-24 (clip 1,9 s) thiếu 1 mẫu để đủ
cửa sổ. ⇒ mô hình **nhạy với chất lượng nén** ở ca sát ngưỡng — cần augment nén/nhiễu ảnh khi
train và đánh giá trên luồng camera thật. Video demo cho app vì vậy được lưu **lossless (FFV1 .mkv)**.

Soak test: `scripts/soak_test.ps1` chạy app 30 phút với video lặp, ghi mỗi 30 s vào
`reports/metrics/soak_test.csv`. Kết quả (05/11/2026 21:09–21:39, video `adl-35` 9,3 s (bản mp4v cũ) phát lặp
≈ 190 lượt):

| Chỉ số | Giá trị |
|---|---|
| Trạng thái 60/60 lần lấy mẫu | RUNNING — không crash, không SYSTEM_ERROR, không lỗi trong log server |
| FPS xử lý | 9,82 – 10,14 (trung bình 10,00; app giới hạn ở FPS mục tiêu 10) |
| Độ trễ end-to-end | trung bình 60 ms, tối đa 79 ms |
| Frame đã xử lý | 17 796 |
| Bộ nhớ tiến trình server | 412,6 MB (phút 3) → 417,8 MB (phút 26) → 415,6 MB (phút 30) — không rò rỉ |
| Cảnh báo mới | 0 (clip ADL — đúng kỳ vọng; lưu ý `adl-35` thuộc tập *val* của mô hình triển khai, chỉ dùng cho early stopping) |

→ Tiêu chí "không crash trong phiên demo 30 phút": **Đạt** (với nguồn video file; chưa soak với webcam thật).

## 8. Giới hạn cần công bố

* Chỉ dùng **một** bộ dữ liệu nhỏ (UR Fall: chuỗi ngã quay trong một văn phòng; ADL thêm phòng khách,
  phòng ngủ, phòng tối — phân bố bối cảnh giữa hai lớp không cân bằng);
  chưa có external test khác bộ dữ liệu. FallVision/SAFER cần thiết cho kết luận tổng quát.
* Té ngã trong dữ liệu là **mô phỏng** bởi người trẻ khỏe; té ngã thật ở người cao tuổi có thể chậm hơn,
  kết thúc ở tư thế ngồi (như fall-03) — dạng hiện đang bị bỏ sót.
* Không đo được báo động giả/giờ trong điều kiện sinh hoạt thật.
* MVP 1 camera; tracker IoU đơn giản, chưa đánh giá ID switch; bộ chọn chủ thể offline sai khi có 2 người.
* Hệ thống không chẩn đoán y khoa và không thay thế người chăm sóc.
