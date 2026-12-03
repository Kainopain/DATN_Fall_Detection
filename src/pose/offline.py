"""Trích pose offline cho một chuỗi frame / video, chọn chủ thể chính để tạo PoseSequence."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from src.common.draw import draw_pose
from src.features.sequence import PoseSequence
from src.pose.estimator import PoseDetection, PoseEstimator
from src.pose.tracker import iou


def _pick(dets: list[PoseDetection], prev_box: Optional[np.ndarray]) -> Optional[PoseDetection]:
    if not dets:
        return None
    if prev_box is not None:
        best = max(dets, key=lambda d: iou(d.box, prev_box))
        if iou(best.box, prev_box) > 0.1:
            return best
    # không có lịch sử → người lớn nhất × độ tin cậy
    return max(dets, key=lambda d: d.score * (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))


def extract_sequence(seq_id: str, frames: Iterable[tuple[float, np.ndarray]],
                     est: PoseEstimator, audit_dir: Optional[Path] = None,
                     audit_every: int = 0) -> PoseSequence:
    """frames: iterable (timestamp_s, BGR). Frame không có người → conf=0, kp=NaN."""
    kps, confs, ts = [], [], []
    prev_box = None
    W = H = 0
    n_missing = 0
    for i, (t, img) in enumerate(frames):
        H, W = img.shape[:2]
        d = _pick(est(img), prev_box)
        if d is None:
            kps.append(np.full((17, 2), np.nan, np.float32))
            confs.append(np.zeros(17, np.float32))
            n_missing += 1
        else:
            prev_box = d.box
            kps.append(d.kp)
            confs.append(d.kp_conf)
            if audit_dir is not None and audit_every and i % audit_every == 0:
                vis = img.copy()
                draw_pose(vis, d.kp, d.kp_conf)
                audit_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(audit_dir / f"{seq_id}_{i:04d}.jpg"), vis)
        ts.append(t)
    if not ts:
        raise ValueError(f"{seq_id}: không đọc được frame nào")
    return PoseSequence(seq_id, np.stack(kps), np.stack(confs), np.array(ts), W, H,
                        {"pose_model": est.weights_name, "frames": len(ts),
                         "frames_without_person": n_missing})


def video_frames(path: Path, max_frames: int | None = None):
    """Duyệt (timestamp, frame) của file video bằng OpenCV, dùng timestamp của container."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Không mở được video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = pos / 1000.0 if pos and pos > 0 else i / fps
            yield t, img
            i += 1
            if max_frames and i >= max_frames:
                break
    finally:
        cap.release()
