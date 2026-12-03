"""Biểu diễn chuỗi pose, lấy mẫu lại theo thời gian và xử lý khớp thiếu.

Quy ước chung cho MỌI nguồn (CSV FallVision, YOLO Pose offline, webcam realtime):
    kp   : float32 [N, 17, 2]  tọa độ pixel (x phải, y xuống); NaN nếu không có
    conf : float32 [N, 17]     độ tin cậy 0..1 (0 nếu không có)
    t    : float64 [N]         thời điểm (giây) của từng frame, tăng dần
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.common.keypoints import NUM_KP


@dataclass
class PoseSequence:
    seq_id: str
    kp: np.ndarray
    conf: np.ndarray
    t: np.ndarray
    width: float = 0.0
    height: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.kp = np.asarray(self.kp, dtype=np.float32).reshape(-1, NUM_KP, 2)
        self.conf = np.asarray(self.conf, dtype=np.float32).reshape(-1, NUM_KP)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(-1)
        if not (len(self.kp) == len(self.conf) == len(self.t)):
            raise ValueError(f"{self.seq_id}: số frame kp/conf/t không khớp "
                             f"({len(self.kp)}, {len(self.conf)}, {len(self.t)})")

    def __len__(self) -> int:
        return len(self.t)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0


def resample_indices(t: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Chọn frame gần nhất cho lưới thời gian đều 1/fps (theo timestamp thật,
    không phải "mỗi N frame", để các nguồn có fps khác nhau vẫn đồng nhất).

    Trả về (chỉ số frame gốc, thời điểm lưới)."""
    if len(t) == 0:
        return np.zeros(0, dtype=int), np.zeros(0)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    idx = np.searchsorted(t, grid)
    idx = np.clip(idx, 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    choose_prev = np.abs(t[prev] - grid) <= np.abs(t[idx] - grid)
    idx = np.where(choose_prev, prev, idx)
    return idx, grid


def resample(seq: PoseSequence, fps: float) -> PoseSequence:
    idx, grid = resample_indices(seq.t, fps)
    return PoseSequence(seq.seq_id, seq.kp[idx], seq.conf[idx], grid, seq.width, seq.height,
                        {**seq.meta, "resample_fps": fps, "source_index": idx})


def clean_keypoints(kp: np.ndarray, conf: np.ndarray, conf_thr: float = 0.3,
                    max_gap: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Lọc keypoint confidence thấp, nội suy tuyến tính các đoạn mất ngắn (≤ max_gap).

    Trả về (kp đã điền, mask). Khớp không nội suy được giữ NaN và mask=0 —
    KHÔNG gán 0 vì mô hình sẽ hiểu nhầm là góc ảnh."""
    kp = kp.astype(np.float32).copy()
    valid = (conf >= conf_thr) & np.isfinite(kp).all(-1)
    kp[~valid] = np.nan
    mask = valid.copy()
    T = len(kp)
    for j in range(kp.shape[1]):
        v = valid[:, j]
        if v.all() or not v.any():
            continue
        i = 0
        while i < T:
            if v[i]:
                i += 1
                continue
            start = i
            while i < T and not v[i]:
                i += 1
            end = i  # [start, end) là đoạn thiếu
            gap = end - start
            if start > 0 and end < T and gap <= max_gap:
                a, b = kp[start - 1, j], kp[end, j]
                for k in range(gap):
                    w = (k + 1) / (gap + 1)
                    kp[start + k, j] = (1 - w) * a + w * b
                mask[start:end, j] = True
    return kp, mask.astype(np.float32)
