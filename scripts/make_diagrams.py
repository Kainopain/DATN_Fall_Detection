"""Hình 1 (kiến trúc hệ thống, mục 10) và Hình 2 (máy trạng thái, mục 15.2) → reports/figures/.

    python scripts/make_diagrams.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SURFACE, INK, INK2, MUTED, LINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#6250d6"
TINT = {BLUE: "#e6f0fb", ORANGE: "#fdeee7", AQUA: "#e3f6ef", YELLOW: "#fdf3dc", RED: "#fbe8e8", VIOLET: "#eceafb",
        MUTED: "#f1f0ec"}


def box(ax, x, y, w, h, title, sub="", color=BLUE, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=TINT.get(color, "#f4f4f4"), ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h - 0.44, sub, ha="center", va="top", fontsize=fs - 2.2, color=INK2,
                linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, p, q, label="", color=INK2, rad=0.0, fs=8, lw=1.4, label_dy=0.12, ls="-", label_xy=None,
          ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))
    if label:
        mx, my = label_xy or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + label_dy)
        ax.text(mx, my, label, ha=ha, va="bottom", fontsize=fs, color=INK2,
                bbox=dict(fc=SURFACE, ec="none", pad=1.0))


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


def architecture() -> Path:
    fig, ax = plt.subplots(figsize=(16, 9.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    ax.text(0.2, 8.95, "Hình 1. Kiến trúc pipeline nhận diện và cảnh báo té ngã", fontsize=14,
            fontweight="bold", color=INK, va="top")

    # --- hàng realtime
    ax.text(0.2, 8.25, "SUY LUẬN THỜI GIAN THỰC (mỗi camera)", fontsize=9, color=MUTED, fontweight="bold")
    W, H, y = 2.25, 1.55, 6.3
    src = box(ax, 0.2, y, 1.75, H, "Nguồn hình", "Webcam\nMP4 / MKV\nRTSP", MUTED)
    cap = box(ax, 2.25, y, W, H, "capture", "frame mới nhất\ngiữ timestamp\nbỏ frame cũ khi chậm\nreconnect", BLUE)
    pose = box(ax, 4.8, y, W, H, "pose", "YOLO26n-pose\n17 khớp COCO\n+ confidence", BLUE)
    trk = box(ax, 7.35, y, W, H, "tracker", "IoU (mặc định) /\nByteTrack · TTL 2 s\ntrack_id riêng", BLUE)
    feat = box(ax, 9.9, y, W, H, "features", "buffer T=20 @10 FPS\nnội suy ≤3, mask\n62 đặc trưng/frame", BLUE)
    clf = box(ax, 12.45, y, 1.65, H, "classifier", "GRU 2 lớp\n(TCN/MLP/luật\nđối chứng)", ORANGE)
    eng = box(ax, 14.35, y, 1.5, H, "event_engine", "θ, k lượt\ncooldown\nUNKNOWN", RED, fs=9)
    for a, b, lab in ((src, cap, "frame"), (cap, pose, "FramePacket"), (pose, trk, "PoseDetection"),
                      (trk, feat, "track_id"), (feat, clf, "tensor"), (clf, eng, "p(fall)")):
        arrow(ax, right(a), left(b), lab, fs=7.5)

    # --- ứng dụng
    ax.text(0.2, 5.35, "ỨNG DỤNG WEB (FastAPI, chạy local)", fontsize=9, color=MUTED, fontweight="bold")
    be = box(ax, 9.9, 3.45, 3.0, 1.6, "backend FastAPI", "REST /api/*  ·  WebSocket /ws/alerts\nMJPEG /api/stream\n"
                                                       "đăng nhập admin/viewer", VIOLET)
    db = box(ax, 13.3, 3.45, 2.55, 1.6, "SQLite + media", "fall_events (ALERT/SUSPECT)\nthumbnail mờ mặt\n"
                                                      "xóa sau 7 ngày", VIOLET)
    ui = box(ax, 5.6, 3.45, 3.85, 1.6, "Giao diện web", "Dashboard · Lịch sử sự kiện\nCài đặt camera · Đánh giá (F07)\n"
                                                    "âm thanh khi ALERT", VIOLET)
    arrow(ax, bottom(eng), (14.9, 5.08), "FallEvent / SUSPECT", rad=0.0, fs=7.5, label_xy=(15.2, 5.55),
          ha="left")
    arrow(ax, left(db), right(be), "", fs=7.5)
    arrow(ax, left(be), right(ui))
    arrow(ax, bottom(cap), (10.6, 5.08), "JPEG có skeleton (MJPEG)", rad=0.0, fs=7.5, color=MUTED, ls="--",
          label_xy=(6.4, 5.62))

    # --- offline
    ax.text(0.2, 2.75, "HUẤN LUYỆN & ĐÁNH GIÁ OFFLINE", fontsize=9, color=MUTED, fontweight="bold")
    ds = box(ax, 0.2, 0.35, 2.3, 2.1, "Dữ liệu công khai", "FallVision (keypoint\nYOLOv7, 5 603 clip)\n"
                                                         "UR Fall (70 video)\ndata/raw (chỉ đọc)", MUTED)
    etl = box(ax, 2.9, 0.35, 2.6, 2.1, "ETL", "kiểm CRC, bỏ trùng\nmanifest + QC\nsplit theo nhóm\n"
                                             "cửa sổ + nhãn MIL", AQUA)
    tr = box(ax, 5.9, 0.35, 2.7, 2.1, "Huấn luyện", "GRU/TCN · MIL\nchọn checkpoint\ntheo F1 sự kiện\n"
                                                  "augment lật/nhiễu/che", AQUA)
    ev = box(ax, 9.0, 0.35, 2.7, 2.1, "Đánh giá", "CV theo nhóm\nexternal UR Fall\nθ, k từ OOF\n"
                                                "phân tích lỗi", AQUA)
    md = box(ax, 12.1, 0.35, 3.75, 2.1, "models/gru/latest", "model.pt · scaler.npz\nconfig.json (preprocess,\n"
                                                           "θ/k, preset, metric)\nmodel.onnx", ORANGE)
    for a, b in ((ds, etl), (etl, tr), (tr, ev), (ev, md)):
        arrow(ax, right(a), left(b))
    arrow(ax, (13.1, 2.45), (13.1, 6.3), "nạp model + θ/k", rad=0.0, fs=7.5, color=ORANGE, ls="--",
          label_xy=(13.15, 2.62), ha="left")
    out = FIG / "10_kien_truc_he_thong.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def state_machine() -> Path:
    fig, ax = plt.subplots(figsize=(13, 6.6))
    fig.patch.set_facecolor(SURFACE)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.text(0.2, 6.45, "Hình 2. Máy trạng thái xác nhận sự kiện và hạn chế báo động lặp (theo từng track_id)",
            fontsize=13, fontweight="bold", color=INK, va="top")
    W, H = 2.2, 1.15
    obs = box(ax, 0.3, 3.0, W, H, "OBSERVING", "chưa đủ T mẫu\n(hiển thị INFO)", MUTED)
    nor = box(ax, 3.6, 3.0, W, H, "NORMAL", "mức INFO", AQUA)
    sus = box(ax, 7.0, 4.6, W, H, "SUSPECT", "vàng · không âm thanh\nghi nhật ký SUSPECT", YELLOW)
    ale = box(ax, 10.4, 3.0, W, H, "ALERT", "tạo ĐÚNG 1 FallEvent\nâm thanh · WebSocket", RED)
    coo = box(ax, 7.0, 1.0, W, H, "COOLDOWN", "không báo lại\ntrong cooldown", BLUE)
    arrow(ax, right(obs), left(nor), "đủ T mẫu", fs=8)
    arrow(ax, (5.8, 4.0), (7.0, 5.0), "p ≥ θ", rad=-0.15, fs=8, label_xy=(6.1, 4.95), ha="right")
    arrow(ax, (7.0, 4.75), (5.8, 3.85), "p < θ (đặt lại bộ đếm)", rad=-0.15, fs=8, label_xy=(6.95, 3.98),
          ha="left")
    arrow(ax, (9.2, 5.0), (10.6, 4.15), "k lượt liên tiếp p ≥ θ", rad=-0.15, fs=8, label_xy=(10.0, 5.3),
          ha="left")
    arrow(ax, right(nor), left(ale), "k = 1 và p ≥ θ", fs=8, rad=0.0, label_xy=(8.1, 3.15))
    arrow(ax, (11.4, 3.0), (9.2, 1.6), "ngay sau khi phát", rad=-0.15, fs=8, label_dy=-0.3)
    arrow(ax, (7.0, 1.6), (4.6, 3.0), "hết cooldown VÀ p < θ_reset", rad=-0.15, fs=8, label_dy=-0.35)
    ax.text(0.3, 1.9, "UNKNOWN (pose kém, < 60% frame hợp lệ):\n• giữ nguyên trạng thái, KHÔNG tăng bộ đếm\n"
                      "• không bao giờ tạo sự kiện ngã\nSYSTEM_ERROR (mất nguồn/camera bị che):\n"
                      "• trạng thái riêng của camera, không suy diễn là ngã",
            fontsize=8.5, color=INK2, va="top", linespacing=1.5,
            bbox=dict(fc="#f4f3ef", ec=LINE, boxstyle="round,pad=0.5"))
    ax.text(12.8, 0.25, "θ, k chọn bằng dự đoán out-of-fold (models/gru/latest/config.json); cooldown = 10 s; "
                        "θ_reset = min(0,5; θ)", fontsize=8, color=MUTED, ha="right")
    out = FIG / "11_may_trang_thai.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    print(architecture(), state_machine())
