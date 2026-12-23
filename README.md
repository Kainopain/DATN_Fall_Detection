# Phát hiện & cảnh báo té ngã theo thời gian thực qua camera

[![tests](https://github.com/Kainopain/DATN_Fall_Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Kainopain/DATN_Fall_Detection/actions/workflows/tests.yml)

Đồ án: *Nghiên cứu và ứng dụng mô hình học sâu trong bài toán giám sát và cảnh báo hành vi bất thường
theo thời gian thực* — hướng triển khai **phát hiện té ngã từ camera RGB**.

Pipeline: **YOLO26-Pose (17 keypoint, pretrained)** → tracker IoU → buffer chuỗi theo từng người
(10 FPS, cửa sổ 2 s) → **GRU** (hoặc TCN / MLP / luật để đối chứng) → **máy trạng thái**
NORMAL → SUSPECT → ALERT → COOLDOWN → web FastAPI (dashboard, WebSocket, lịch sử SQLite, xác nhận).

Dữ liệu: **FallVision** (5 603 clip, train chính; pose trích lại bằng YOLO26 từ video gốc, đúng FPS thật) + **UR Fall**
(70 chuỗi video: external test, hard-negative). Mô hình triển khai `models/gru/latest`: GRU train FallVision + UR Fall,
ngưỡng hiệu chỉnh trên UR Fall (mốc V2 hard-negative). Bản cũ dùng keypoint YOLOv7: `models/gru/latest_yolov7_20261106`. Bản thử chỉ dùng UR Fall: `models/gru/urfall_pilot`, `reports/urfall_only/`.

> **Giới hạn.** Không phải thiết bị y tế, không chẩn đoán, không thay thế người chăm sóc. MVP 1 camera.
> Số liệu trong `reports/` đo trên dữ liệu công khai với té ngã **mô phỏng**.
> - CV 5 fold FallVision (GRU): F1 0,87, recall 0,84. Test FallVision: precision 0,998, recall 0,92, F1 0,96.
> - Test UR Fall (11 clip): bắt 5/5 ca ngã, báo nhầm 2/6 clip sinh hoạt (ngồi xổm, cúi); realtime 3/6.
> - Tổng quát hóa giữa hai bộ dữ liệu còn kém. Xem `reports/REPORT.md`.
>
> Video demo có chú thích: `reports/demo/demo_urfall_test_can_bang.mp4`, gồm 11 clip UR Fall tập test (tạo bằng `python scripts/render_demo.py`).

## 1. Cài đặt (Windows PowerShell)

```powershell
py -3.11 -m venv .venv            # đã kiểm thử với Python 3.11.9 (cài: winget install Python.Python.3.11 --scope user)
.\.venv\Scripts\Activate.ps1      # nếu bị chặn: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Checkpoint pose `models/pose/yolo26n-pose.pt` được Ultralytics tự tải ở lần chạy đầu.
Không cần GPU hay Docker.

### Tự đồng bộ lên GitHub

Mở thư mục dự án bằng VS Code thì `scripts/auto_sync.py` tự chạy (lần đầu VS Code hỏi, chọn **Allow**).
Sau khi lưu tệp và không sửa gì thêm trong 60 giây, thay đổi được tự commit và push lên nhánh `main`.

- Đồng bộ ngay: `python scripts/auto_sync.py --once`. Xem trước: thêm `--dry-run`.
- Bị **giữ lại**, không đẩy: ảnh/video/model mới, tệp quá lớn, tệp có vẻ chứa mật khẩu hoặc token. Muốn đẩy thì tự `git add` + `git commit`.
- Nếu GitHub có commit mới hơn, script tự ghép (rebase). Khi xung đột thì dừng và báo, không ghi đè bên nào.

## 2. Chạy demo ngay (đã có model huấn luyện sẵn trong `models/gru/latest/`)

```powershell
python -m app.main                                   # mở http://127.0.0.1:8000
python -m app.main --source 0 --autostart            # webcam
python -m app.main --source data/interim/urfall/videos/fall-01.mkv --autostart
python -m app.main --source droidcam:192.168.1.5 --autostart   # điện thoại làm camera (DroidCam)
python -m app.main --source droidcam:192.168.1.5 --rotate 90 --autostart   # điện thoại dựng dọc
```

### Cách nhanh nhất (không cần gõ lệnh)

1. Bấm đúp **`Chay_he_thong.bat`** trong thư mục dự án. Trình duyệt sẽ tự mở http://127.0.0.1:8000.
2. Đăng nhập `admin` / `admin123`.
3. Bấm **Kết nối camera** rồi chọn 📱 **Điện thoại**, 💻 **Webcam** hoặc 🎞 **Video mẫu**.
4. Với điện thoại: nhập *WiFi IP* hiện trong app DroidCam rồi bấm **Kiểm tra**.
   - Ảnh xem trước sẽ hiện ra, và app **tự chọn chiều xoay** sao cho người đứng thẳng. Nếu cần, bạn chỉnh lại bằng các nút 0° / ↻ 90° / 180° / ↺ 90°.
   - Bấm **Kết nối**.
5. Nếu để tick **"Tự kết nối lại camera này khi mở app"**, lần sau chỉ cần bấm đúp `.bat` là có hình ngay. IP và chiều xoay được lưu ở `data/app/camera_prefs.json`.

Trong lúc đang chạy, nút **↻ Xoay** trên Dashboard xoay hình ngay mà không phải kết nối lại. Nút **Đổi camera** để chuyển sang nguồn khác.

### Dùng điện thoại làm camera qua DroidCam (dòng lệnh)

1. Cài app **DroidCam** trên điện thoại (Android hoặc iOS), rồi mở app.
2. Cho điện thoại và máy tính **cùng một mạng Wi-Fi**. App sẽ hiện *WiFi IP* (ví dụ `192.168.1.5`) và *Port* (mặc định `4747`).
3. Kiểm tra luồng hình: `python scripts/camera_viewer.py droidcam:192.168.1.5` (thêm `--pose` để vẽ khung xương).
4. Chạy hệ thống bằng một trong hai cách:
   - dùng lệnh ở trên;
   - hoặc bấm **Kết nối camera** trên giao diện (xem mục trên).

Ghi chú:
- `droidcam:<IP>[:cổng]` là cách viết tắt của `http://<IP>:4747/video`. Nếu đường này không mở được, hệ thống tự thử `/mjpegfeed` (DroidCam bản cũ).
- DroidCam chỉ cho **một** kết nối tại một thời điểm. Hãy đóng DroidCam Client hoặc tab trình duyệt đang xem luồng trước khi kết nối.
- Nếu cài **DroidCam Client** trên Windows, app sẽ tạo một webcam ảo. Khi đó chỉ cần chọn chỉ số webcam: `--source 1` (hoặc `2`).
- Khi mất Wi-Fi, camera chuyển sang SYSTEM_ERROR và tự kết nối lại sau 2 s.
- Nên đặt điện thoại cao khoảng 2 m, nhìn chéo xuống, để người nằm trên sàn vẫn nằm trong khung (xem REPORT §6).
- **Hình bị nằm ngang** (điện thoại dựng dọc nhưng DroidCam phát hình ngang): bấm **Kiểm tra** trong trình kết nối để app tự chọn chiều xoay, hoặc bấm **↻ Xoay** trên Dashboard. Khi chạy bằng dòng lệnh thì thêm `--rotate 90`.
  - Thử thật trên điện thoại: không xoay nhận ra người ở 17/20 frame; xoay 90° nhận ra 20/20; xoay ngược 90° chỉ 1/20.
  - Tốt nhất là đặt điện thoại **nằm ngang**. Khung hình rộng giúp người nằm trên sàn vẫn trong khung, và khi đó không cần xoay.

Tài khoản mặc định: `admin / admin123` (đổi nguồn, ngưỡng), `viewer / viewer123` (xem, xác nhận).
Đặt biến môi trường `FALL_ADMIN_PASSWORD`, `FALL_VIEWER_PASSWORD` trước lần chạy đầu, hoặc đổi
trong tab *Cài đặt camera*.

| Trang | Nội dung |
|---|---|
| Dashboard | Luồng camera + skeleton + trạng thái từng người, p(fall), FPS, độ trễ e2e, cảnh báo có âm thanh |
| Lịch sử sự kiện | Lọc theo ngày/trạng thái, thumbnail (mặt đã làm mờ), *Xác nhận* / *Báo động giả* + ghi chú |
| Cài đặt camera | Chọn webcam / MP4 / RTSP / DroidCam, θ, k, cooldown, FPS, quyền riêng tư, đổi mật khẩu, nhật ký hệ thống |
| Đánh giá | Bảng thí nghiệm, biểu đồ, mô hình triển khai, bảng tình huống thất bại, clip thử nghiệm đã ghi |

### Quay clip thử nghiệm (demo + báo động giả/giờ thực tế)

Kịch bản và quy tắc an toàn: [`docs/kich_ban_quay.md`](docs/kich_ban_quay.md).
1. Kết nối camera, rồi bấm **⏺ Ghi clip** trên Dashboard.
2. Chọn kịch bản (ngã / động tác dễ nhầm / sinh hoạt dài), tick ô đồng ý, rồi bấm **Bắt đầu ghi**.
3. Bấm **⏹ Dừng ghi** khi xong.

Clip lưu ở `data/recordings/` (chỉ trên máy), gồm video, timestamp thật và nhãn kịch bản. Sau khi quay:
```powershell
.\.venv\Scripts\python.exe scripts\eval_recordings.py   # → reports/metrics/recordings_eval.csv/.json, hiện ở tab Đánh giá
```
Các clip này chỉ dùng để kiểm thử và demo, **không** dùng để huấn luyện hay chỉnh ngưỡng.

API: `GET /api/health` · `GET|POST /api/cameras` · `GET /api/stream/{id}` (MJPEG) ·
`GET /api/events` · `POST /api/events/{id}/ack` · `GET|PUT /api/settings` · `GET /api/evaluation` ·
`GET|POST /api/recordings` · `DELETE /api/recordings/{stem}` · `GET /api/recordings/eval` ·
`WS /ws/alerts`. Tài liệu tương tác: http://127.0.0.1:8000/docs

## 3. Tái lập toàn bộ từ đầu

```powershell
python scripts/download_data.py urfall                 # 70 MP4 + nhãn UR Fall (~100 MB)
python scripts/extract_pose_urfall.py --video          # YOLO pose → data/interim/urfall/pose/*.npz + video demo .mkv lossless (~5 phút CPU)
# FallVision: tải tay + verify/extract/convert — xem mục "Thêm FallVision" bên dưới
python scripts/build_dataset.py                        # manifest, split theo nhóm, cửa sổ T=20
python scripts/build_dataset.py --window 30            # cửa sổ T=30 cho ablation
python scripts/run_experiments.py                      # ma trận thí nghiệm FallVision + external UR Fall (≈ 3,7 giờ CPU)
python scripts/run_hard_negative.py                    # mốc V2 hard-negative (≈ 35 phút)
python scripts/train.py --data mix --calibrate-on urfall   # model triển khai → models/gru/latest (≈ 30 phút)
python scripts/operating_points.py                     # thêm preset "ưu tiên phát hiện" (chọn từ OOF)
python scripts/benchmark.py                            # FPS / độ trễ pipeline thật + ONNX
python scripts/make_figures.py                         # reports/figures + error_analysis.csv
python scripts/make_notebooks.py                       # notebooks/01..03 (đã chạy sẵn kết quả)
python scripts/robustness_test.py                      # kiểm thử lỗi nguồn + điều kiện khó (mục 16.4)
python scripts/eval_tracking.py                         # so sánh tracker IoU / ByteTrack / BoT-SORT
python -m pytest -q                                    # 53 unit test
# Hoặc chạy cả chuỗi (≈ 5 giờ CPU, log ở reports/logs/): powershell -File run_all.ps1
```

### Gán nhãn onset / impact (mục 8 tài liệu định hướng)

Chi tiết quy tắc và phím tắt: `data/labels/README.md`.

```powershell
python scripts/label_tool.py --reviewer an      # người 1 gán độc lập (mặc định: clip tập test)
python scripts/label_tool.py --reviewer binh    # người 2 gán độc lập
python scripts/label_agreement.py               # lệch > 5 frame → to_review.csv; tỷ lệ thống nhất
python scripts/label_tool.py --reviewer joint --clips <clip cần xem lại>   # hai người cùng xem lại
python scripts/label_agreement.py               # → data/labels/consensus_*.csv
python scripts/ai_labels_urfall.py               # (tham khảo) nhãn AI vs nhãn tác giả UR Fall → data/labels/_ai_reference/ — KHÔNG phải nhãn người
python scripts/build_dataset.py                 # tự dùng nhãn đồng thuận (UNCERTAIN bị loại; split giữ nguyên)
```

Khi chưa có nhãn tự gán, UR Fall dùng nhãn frame của tác giả (onset = frame đầu nhãn 0,
impact = frame đầu nhãn 1); cột `label_source` trong `data/manifest.csv` ghi rõ nguồn nhãn từng clip.

### Thêm FallVision (dữ liệu huấn luyện chính theo tài liệu định hướng)

Dataverse chặn tải tự động → tải **bằng trình duyệt** 20 tệp `*_keypoints_csv.rar` / `*_ketpoints_csv.rar`
(≈ 340 MB) tại https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/75QPKK
vào `data/raw/fallvision/keypoints_rar/`, rồi:

```powershell
python -m src.dataset.fallvision verify     # ghi SHA-256
python -m src.dataset.fallvision extract    # kiểm tra CRC (7z t) rồi giải nén — cần 7-Zip hoặc WinRAR
python -m src.dataset.fallvision convert    # long CSV → cache; bỏ rỗng/bản sao; chọn chủ thể chính
python scripts/audit_fallvision_csv.py      # (tùy chọn) khảo sát định dạng toàn bộ tệp
python scripts/build_dataset.py ; python scripts/build_dataset.py --window 30
python scripts/run_experiments.py           # có FallVision → CV 5 fold theo archive + external test UR Fall
python scripts/train.py                     # (tùy chọn) model chỉ FallVision; bản triển khai dùng --data mix

# Trích lại pose bằng YOLO26 từ video gốc (tải 20 tệp *_raw_*.rar vào data/raw/fallvision/videos_rar/, ~17 GB)
python scripts/extract_pose_fallvision.py          # ~1,6 giờ CPU → data/interim/fallvision_y26/pose/
python scripts/build_dataset.py --fv-pose y26 --suffix _y26
python scripts/run_experiments.py --data-suffix _y26 --only gru_all_T20     # → reports/y26/
python scripts/train.py --data mix --calibrate-on urfall --data-suffix _y26 --out models/gru/y26
python scripts/eval_realtime_urfall.py --model-dirs models/gru/latest models/gru/y26
```

## 4. Cấu trúc thư mục

```
configs/        dataset.yaml (tiền xử lý, split) · model.yaml (GRU/TCN, train) · alerts.yaml (realtime, quyền riêng tư)
data/           raw/ (chỉ đọc) · interim/ (cache pose, video dựng lại) · processed/ (tensor cửa sổ) · splits/ · manifest.csv
src/common      keypoint COCO, cấu hình, vẽ skeleton, làm mờ mặt
src/dataset     UR Fall, FallVision, cửa sổ + nhãn, chia tập theo nhóm
src/pose        YOLO Pose, tracker IoU, trích pose offline
src/features    lấy mẫu theo timestamp, nội suy khớp thiếu, 62 đặc trưng / frame
src/models      GRU, TCN causal, luật hình học, tập con đặc trưng
src/training    trainer (window + MIL), baseline MLP/RF/luật
src/evaluation  metric cấp window / sự kiện / vận hành, quét ngưỡng
src/alerts      EventEngine (máy trạng thái)
src/labels      định dạng nhãn mục 8 (CSV 8.2, nhãn clip, pha thời gian), so sánh 2 người & đồng thuận
data/labels     nhãn do người gán: <reviewer>/, joint/, to_review.csv, consensus_*.csv
src/inference   capture (frame mới nhất, giữ timestamp), pipeline realtime
app/            FastAPI, camera worker, SQLite, giao diện HTML/JS
models/         pose/ · gru/latest (model.pt, scaler.npz, config.json, model.onnx, history.csv)
reports/        experiments.csv · experiments_seeds.csv · metrics/ · figures/ · error_analysis.csv · REPORT.md
notebooks/      01_eda · 02_pose_audit · 03_results
tests/          test_dataset · test_pipeline · test_alerts · test_labels
```

## 5. Quyết định thiết kế quan trọng

* **Chia tập theo nhóm trước khi tạo cửa sổ** (không chia ngẫu nhiên theo window): thí nghiệm
  `gru_all_T20_randomsplit` cho thấy split ngẫu nhiên thổi phồng F1 window.
* **Đặc trưng tính trong từng cửa sổ**, chuẩn hóa theo chiều dài thân → code offline và realtime giống hệt nhau.
* **Khớp thiếu có mask**, nội suy ≤ 3 mẫu; cửa sổ < 60% frame hợp lệ → `UNKNOWN`, không báo ngã.
* **θ, k chọn bằng dự đoán out-of-fold trên train+val**, tập test chỉ dùng để báo cáo.
* **FallVision chỉ có nhãn clip** → huấn luyện MIL; nhóm = archive; split cố định ghép bối cảnh (val/test
  có cả ngã và không ngã cùng bối cảnh) để lớp không trùng với bối cảnh.
* **Quyền riêng tư:** mặc định chỉ lưu metadata + thumbnail mờ mặt; clip tắt; tự xóa sau 7 ngày;
  Telegram (tùy chọn) chỉ gửi văn bản, token đặt trong biến môi trường.
