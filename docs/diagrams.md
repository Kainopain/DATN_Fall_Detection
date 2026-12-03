# Sơ đồ hệ thống

Bản PNG dùng cho báo cáo/slide: `reports/figures/10_kien_truc_he_thong.png`, `reports/figures/11_may_trang_thai.png`
(sinh bằng `python scripts/make_diagrams.py`). Bản Mermaid dưới đây hiển thị trực tiếp trên GitHub/VS Code.

## Hình 1. Kiến trúc pipeline (mục 10)

```mermaid
flowchart LR
  subgraph RT["Suy luận thời gian thực (mỗi camera)"]
    SRC["Nguồn hình<br/>Webcam · MP4/MKV · RTSP"] -->|frame| CAP["capture<br/>frame mới nhất, giữ timestamp<br/>bỏ frame cũ, reconnect"]
    CAP -->|FramePacket| POSE["pose<br/>YOLO26n-pose · 17 khớp"]
    POSE -->|PoseDetection| TRK["tracker<br/>IoU / ByteTrack · TTL 2 s"]
    TRK -->|track_id| FEAT["features<br/>buffer T=20 @10 FPS<br/>nội suy ≤3 · mask · 62 đặc trưng"]
    FEAT -->|tensor| CLF["classifier<br/>GRU (TCN/MLP/luật đối chứng)"]
    CLF -->|"p(fall)"| ENG["event_engine<br/>θ · k lượt · cooldown · UNKNOWN"]
  end
  subgraph WEB["Ứng dụng web (FastAPI, local)"]
    BE["backend<br/>REST /api/* · WebSocket /ws/alerts · MJPEG"]
    DB["SQLite + media<br/>fall_events · thumbnail mờ mặt · 7 ngày"]
    UI["Giao diện<br/>Dashboard · Lịch sử · Cài đặt · Đánh giá F07"]
  end
  ENG -->|"FallEvent / SUSPECT"| DB
  DB --> BE --> UI
  CAP -. "JPEG có skeleton" .-> BE
  subgraph OFF["Huấn luyện & đánh giá offline"]
    DS["FallVision + UR Fall<br/>data/raw (chỉ đọc)"] --> ETL["ETL<br/>CRC · bỏ trùng · manifest · QC<br/>split theo nhóm · cửa sổ"]
    ETL --> TR["Huấn luyện<br/>GRU/TCN · MIL · checkpoint theo F1 sự kiện"]
    TR --> EV["Đánh giá<br/>CV theo nhóm · external · θ/k từ OOF"]
    EV --> MD["models/gru/latest<br/>model.pt · scaler · config · onnx"]
  end
  MD -. "nạp model + θ/k" .-> CLF
```

## Hình 2. Máy trạng thái (mục 15.2)

```mermaid
stateDiagram-v2
  [*] --> OBSERVING
  OBSERVING --> NORMAL: đủ T mẫu
  NORMAL --> SUSPECT: p ≥ θ
  SUSPECT --> NORMAL: p < θ (đặt lại bộ đếm)
  SUSPECT --> ALERT: k lượt liên tiếp p ≥ θ
  NORMAL --> ALERT: k = 1 và p ≥ θ
  ALERT --> COOLDOWN: phát đúng 1 FallEvent
  COOLDOWN --> NORMAL: hết cooldown VÀ p < θ_reset
  note right of SUSPECT: vàng, không âm thanh,\nghi nhật ký mức SUSPECT
  note left of NORMAL: UNKNOWN (pose kém): giữ trạng thái,\nkhông tăng bộ đếm, không tạo sự kiện
```

Mức hiển thị (mục 16.1): OBSERVING/NORMAL → **INFO**, SUSPECT → **SUSPECT**, ALERT/COOLDOWN → **ALERT**,
người quản trị xác nhận → **ACKNOWLEDGED**; lỗi nguồn → **SYSTEM_ERROR** (trạng thái camera, không phải ngã).
