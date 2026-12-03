"""Bọc YOLO Pose (Ultralytics) — trả về danh sách người: bbox, 17 keypoint, confidence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.common.config import resolve


@dataclass
class PoseDetection:
    box: np.ndarray    # [4] x1,y1,x2,y2 (pixel)
    score: float       # confidence người
    kp: np.ndarray     # [17,2] pixel
    kp_conf: np.ndarray  # [17]


class PoseEstimator:
    def __init__(self, weights: str = "models/pose/yolo26n-pose.pt", imgsz: int = 640,
                 conf: float = 0.35, device: str = "cpu", fallback: str = "yolo11n-pose.pt"):
        from ultralytics import YOLO

        p = resolve(weights)
        if not p.exists():
            # Ultralytics tự tải theo tên; dùng tên file khi không có bản cục bộ
            name = Path(weights).name
            try:
                self.model = YOLO(name)
            except Exception:  # noqa: BLE001 — bản cài không hỗ trợ checkpoint này
                self.model = YOLO(fallback)
        else:
            self.model = YOLO(str(p))
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.weights_name = Path(getattr(self.model, "ckpt_path", None) or weights).name

    def __call__(self, frame_bgr: np.ndarray) -> list[PoseDetection]:
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device,
                               verbose=False)[0]
        return self._parse(r)

    def track(self, frame_bgr: np.ndarray, tracker: str = "bytetrack.yaml") -> list[tuple[int, PoseDetection]]:
        """Pose + ByteTrack/BoT-SORT của Ultralytics (mục 12.3). Trả [(track_id, det)] — chỉ track đã xác nhận."""
        r = self.model.track(frame_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, persist=True,
                             tracker=tracker, verbose=False)[0]
        dets = self._parse(r)
        if r.boxes is None or r.boxes.id is None:
            return []
        ids = r.boxes.id.int().cpu().numpy().tolist()
        return list(zip(ids, dets))

    def reset_tracker(self) -> None:
        pred = getattr(self.model, "predictor", None)
        for t in getattr(pred, "trackers", []) or []:
            t.reset()

    def _parse(self, r) -> list[PoseDetection]:
        out: list[PoseDetection] = []
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            return out
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        data = r.keypoints.data.cpu().numpy()  # [N,17,3] (x,y,conf) hoặc [N,17,2]
        for i in range(len(boxes)):
            kp = data[i, :, :2].astype(np.float32)
            kc = data[i, :, 2].astype(np.float32) if data.shape[-1] == 3 else np.ones(17, np.float32)
            # YOLO trả (0,0) cho khớp không thấy → coi như thiếu
            kc = np.where((kp[:, 0] <= 0) & (kp[:, 1] <= 0), 0.0, kc)
            out.append(PoseDetection(boxes[i].astype(np.float32), float(scores[i]), kp, kc))
        return out
