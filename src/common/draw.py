"""Vẽ skeleton / bbox / trạng thái lên frame và làm mờ khuôn mặt."""
from __future__ import annotations

import cv2
import numpy as np

from src.common.keypoints import HEAD, SKELETON

STATE_COLORS = {  # BGR
    "NORMAL": (80, 200, 80),
    "SUSPECT": (0, 200, 255),
    "ALERT": (40, 40, 230),
    "COOLDOWN": (200, 120, 40),
    "OBSERVING": (180, 180, 180),
    "UNKNOWN": (150, 150, 150),
}


def draw_pose(img: np.ndarray, kp: np.ndarray, conf: np.ndarray, color=(255, 200, 0),
              thr: float = 0.3) -> None:
    for a, b in SKELETON:
        if conf[a] >= thr and conf[b] >= thr:
            cv2.line(img, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), color, 2,
                     cv2.LINE_AA)
    for j in range(len(kp)):
        if conf[j] >= thr:
            cv2.circle(img, (int(kp[j, 0]), int(kp[j, 1])), 3, (255, 255, 255), -1, cv2.LINE_AA)


def text_scale(img: np.ndarray) -> float:
    """Cỡ chữ theo độ rộng khung (khung nhỏ 320 px → chữ nhỏ)."""
    return float(np.clip(img.shape[1] / 1280, 0.35, 0.8))


def draw_track(img: np.ndarray, box: np.ndarray, track_id: int, state: str,
               p: float | None) -> None:
    c = STATE_COLORS.get(state, (200, 200, 200))
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
    label = f"#{track_id} {state}" + (f" p={p:.2f}" if p is not None else "")
    fs = text_scale(img)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    lx = int(np.clip(x1, 0, max(0, W - tw - 6)))        # giữ nhãn trong khung
    ly = y1 if y1 - th - 8 >= 0 else min(H, y1 + th + 8)
    cv2.rectangle(img, (lx, ly - th - 8), (lx + tw + 6, ly), c, -1)
    cv2.putText(img, label, (lx + 3, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1,
                cv2.LINE_AA)


def blur_faces(img: np.ndarray, kps: list[np.ndarray], confs: list[np.ndarray],
               thr: float = 0.3) -> np.ndarray:
    """Làm mờ vùng đầu ước lượng từ mũi/mắt/tai (bảo vệ riêng tư cho thumbnail)."""
    out = img.copy()
    H, W = img.shape[:2]
    for kp, cf in zip(kps, confs):
        pts = kp[HEAD][cf[HEAD] >= thr]
        if len(pts) == 0:
            continue
        cx, cy = pts.mean(0)
        span = max(np.ptp(pts[:, 0]) if len(pts) > 1 else 0, 20) * 1.8
        r = int(max(span, 30))
        x1, y1 = max(0, int(cx - r)), max(0, int(cy - r))
        x2, y2 = min(W, int(cx + r)), min(H, int(cy + r))
        if x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            k = max(15, (r // 2) * 2 + 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out
