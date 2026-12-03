# Nguồn dữ liệu, giấy phép và cách tái lập

Ghi theo mục 7.1 của tài liệu định hướng. Thời điểm truy cập: **05/11/2026**.
Dữ liệu gốc nằm trong `data/raw/` (chỉ đọc), **không** đưa lên kho công khai.
SHA-256 của từng tệp đã tải nằm trong `data/raw/<nguồn>/download_log.csv`;
danh sách clip thực dùng nằm trong `data/manifest.csv`.

## 1. UR Fall Detection Dataset (URFD) — ĐANG DÙNG

| Mục | Giá trị |
|---|---|
| Trang chính thức | http://fenix.ur.edu.pl/~mkepski/ds/uf.html |
| Tác giả / trích dẫn | B. Kwolek, M. Kepski, “Human fall detection on embedded platform using depth maps and wireless accelerometer”, *Computer Methods and Programs in Biomedicine* 117(3), 2014. |
| Giấy phép | CC BY-NC-SA 4.0 — chỉ dùng học thuật, phi thương mại, phải trích dẫn |
| Phần đã tải | 70 chuỗi camera 0: `fall-01…30`, `adl-01…40` dạng `*-cam0.mp4` (~100 MB) + nhãn `urfall-cam0-falls.csv`, `urfall-cam0-adls.csv` |
| Lệnh tải | `python scripts/download_data.py urfall` |
| Ghi chú định dạng | MP4 của tác giả ghép ngang **[depth \| RGB]** 640×240, 30 FPS → code lấy nửa phải (RGB 320×240). Bản PNG gốc 640×480 có thể tải bằng `--rgb-zip` (~4 GB, máy chủ ~200 KB/s). Thử nghiệm trên `fall-01`: YOLO bắt được người nhiều hơn ở bản MP4 (19 frame mất) so với PNG (35 frame mất) do người nằm bị cắt ở mép khung. |
| Nhãn | Cột 3 của CSV: −1 không nằm, 0 tư thế tạm thời, 1 nằm trên sàn. Đồ án quy ước **onset = frame đầu nhãn 0**, **impact = frame đầu nhãn 1**. |
| Hạn chế | Không công bố subject_id → nhóm (group) = chuỗi. Quy mô nhỏ (30 ngã, tổng 99 s / 40 ADL, tổng ≈ 4,9 phút) → không đo được báo động giả/giờ đáng tin cậy. |

## 2. FallVision — ĐANG DÙNG (dữ liệu huấn luyện chính)

| Mục | Giá trị |
|---|---|
| Bài báo | “FallVision: A benchmark video dataset for fall detection”, *Data in Brief* (2025), DOI 10.1016/j.dib.2025.111440 — https://pmc.ncbi.nlm.nih.gov/articles/PMC11950752/ (bài báo: CC BY-NC 4.0) |
| Kho dữ liệu | Harvard Dataverse, DOI 10.7910/DVN/75QPKK — https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/75QPKK |
| Giấy phép dữ liệu | **CC0 1.0** (metadata API Dataverse đọc ngày 05/11/2026; bài báo ghi dùng cho mục đích học thuật/nghiên cứu/giảng dạy) |
| Phần đã tải | 20 tệp CSV keypoint (≈ 340 MB), tải thủ công bằng trình duyệt ngày 05/11/2026 (API tải tệp yêu cầu xác minh trình duyệt). SHA-256 trong `data/raw/fallvision/download_log.csv`; cả 20 archive qua kiểm tra CRC `7z t`. Không tải video. |
| Thông tin từ bài báo | 11 732 video (6 002 ngã / 5 730 không ngã, chia đều bản raw và bản mask); ≥ 30 FPS, 720p/1080p; 58 tình nguyện viên 22–27 tuổi; 6 góc quay (trước, sau, trái, phải, sàn, trần); ngã xuống đệm; keypoint trích bằng **YOLOv7-pose** (17 khớp COCO, letterbox giữ tỷ lệ). Không công bố subject_id, không đề xuất split. |
| Định dạng CSV thật | Long format `Frame, Keypoint, X, Y, Confidence` (pixel); **không có ID người** — frame có k người → 17·k dòng nối tiếp (3 605/5 864 tệp có ≥ 2 người); frame không có người bị bỏ khỏi tệp. Khảo sát: `reports/metrics/fallvision_csv_audit.json`. |
| Làm sạch | 5 864 tệp → **5 603 clip** (2 884 ngã / 2 719 không ngã): bỏ 12 tệp rỗng, 223 bản sao nội dung y hệt (giữ 1 bản), 26 clip < 10 frame. Chi tiết từng tệp: `reports/metrics/fallvision_convert_log.csv`, `fallvision_duplicates.csv`. Tên tệp trùng giữa archive ngã và không ngã là trùng số thứ tự, nội dung khác → clip_id gồm cả tên archive. |
| Chọn chủ thể | Tách khối 17 dòng thành từng người, bám chủ thể chính theo IoU qua thời gian (giống UR Fall). |
| Chia tập | Nhóm = archive (20 nhóm; mỗi archive một lớp + một bối cảnh). Split cố định **ghép bối cảnh**: val = ngã/không ngã cùng bối cảnh giường, test = cùng bối cảnh đứng (`data/splits/fallvision_split.json`). Đánh giá chính: GroupKFold 5 fold theo archive. |
| Nhãn | Chỉ nhãn cấp clip → huấn luyện MIL cho clip ngã; không suy diễn thời điểm ngã từ tên thư mục. |
| Giả định / hạn chế | FPS từng clip không có trong CSV → giả định 30 (bài báo: “tối thiểu 30 FPS”); clip quay 60 FPS (nếu có) sẽ bị tính vận tốc thấp hơn thực. Không biết nghĩa tiền tố tên tệp `D/N/M`. Clip không ngã phần lớn là đứng/ngồi gần như yên. |
| Lệnh | `python -m src.dataset.fallvision verify` → `extract` → `inspect` → `convert` → `python scripts/build_dataset.py` |

## 3. Nguồn đã khảo sát, chưa dùng

| Dataset | Liên kết | Lý do chưa dùng |
|---|---|---|
| SAFER-Activities (ECCV 2026) | https://safer-activities.github.io/ · https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities | ~173 GB, cần đăng nhập + đồng ý điều khoản HF (CC BY-NC-SA 4.0). Khuyến nghị: chỉ tải phần skeleton + official split làm external test. |
| IKAR (AGH Kraków) | https://doi.org/10.58032/AGH/A1NZPE | Chỉ có video ngã (278) — dùng đánh giá thêm recall kiểu ngã mới; không đủ cho bài toán nhị phân. CC BY 4.0. |
| UP-Fall (HAR-UP) | https://sites.google.com/up.edu.mx/har-up/ | > 850 GB; nếu cần, lấy theo subject/activity/trial. |

## 4. Mô hình pretrained

| Thành phần | Nguồn | Giấy phép |
|---|---|---|
| `yolo26n-pose.pt` (Ultralytics 8.4.202) | https://docs.ultralytics.com/tasks/pose | AGPL-3.0 (https://www.ultralytics.com/license) — dùng nghiên cứu; sản phẩm thương mại cần license Enterprise. |
