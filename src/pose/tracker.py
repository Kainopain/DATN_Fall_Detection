"""Tracker IoU tham lam, có TTL — đủ cho MVP 1 camera, ít người.

Mỗi detection được gán track_id ổn định; track không được cập nhật quá
`ttl_s` giây sẽ bị xóa (kèm buffer/trạng thái cảnh báo của nó).
Với cảnh đông người nên thay bằng ByteTrack/BoT-SORT và đo ID switch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.pose.estimator import PoseDetection


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    last_t: float
    hits: int = 1
    boxes: list = field(default_factory=list)   # vài bbox đầu / gần nhất, để biết track đã từng di chuyển chưa
    moved: bool = False
    scores: list = field(default_factory=list)  # độ tin cậy "là người" của các frame gần nhất

    def is_person(self, sure_conf: float) -> bool:
        """Đã từng di chuyển, hoặc YOLO chắc chắn là người (trung vị độ tin cậy ≥ sure_conf)."""
        return self.moved or (len(self.scores) > 0 and float(np.median(self.scores)) >= sure_conf)

    def note_motion(self, min_move: float, score: float = 0.0, n_first: int = 5, n_last: int = 3) -> None:
        """Đánh dấu `moved` khi n_last frame liên tiếp đều có tâm hoặc kích thước bbox đổi ≥ min_move × chiều cao
        so với lúc đầu (trung vị n_first frame). n_last nhỏ vì cú ngã có thể chỉ kéo dài vài frame rồi mất pose.
        Quần áo treo, ghế… bị YOLO nhận nhầm là người thì đứng yên mãi và độ tin cậy thấp → không được báo ngã (xem is_person)."""
        self.scores = (self.scores + [float(score)])[-20:]
        if self.moved:
            return
        b = self.box
        self.boxes.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1], b[2] - b[0]))
        if len(self.boxes) < n_first + n_last:
            return
        a = np.median(self.boxes[:n_first], axis=0)
        z = np.array(self.boxes[-n_last:])
        change = np.maximum(np.hypot(z[:, 0] - a[0], z[:, 1] - a[1]), np.abs(z[:, 2:] - a[2:]).max(axis=1))
        self.moved = bool((change >= min_move * np.maximum(np.maximum(a[2], z[:, 2]), 1.0)).all())
        del self.boxes[n_first:-(n_last - 1)]


@dataclass
class ExternalIdTracker:
    """Quản lý TTL cho track_id do tracker ngoài cấp (ByteTrack/BoT-SORT): cùng giao diện IoUTracker."""
    ttl_s: float = 2.0
    tracks: dict[int, Track] = field(default_factory=dict)

    def update_ids(self, pairs: list[tuple[int, PoseDetection]], t: float):
        for tid, d in pairs:
            tr = self.tracks.get(tid)
            if tr is None:
                self.tracks[tid] = Track(tid, d.box, t)
            else:
                tr.box, tr.last_t, tr.hits = d.box, t, tr.hits + 1
        removed = [tid for tid, tr in self.tracks.items() if t - tr.last_t > self.ttl_s]
        for tid in removed:
            del self.tracks[tid]
        return list(pairs), removed


@dataclass
class IoUTracker:
    iou_thr: float = 0.25
    ttl_s: float = 2.0
    new_conf: float = 0.0   # detection dưới mức này không được mở track mới (track đang có vẫn được nối tiếp)
    tracks: dict[int, Track] = field(default_factory=dict)
    _next_id: int = 1

    def update(self, dets: list[PoseDetection], t: float) -> tuple[list[tuple[int, PoseDetection]], list[int]]:
        """Trả về ([(track_id, det)], [track_id bị xóa])."""
        pairs = []
        for tid, tr in self.tracks.items():
            for j, d in enumerate(dets):
                pairs.append((iou(tr.box, d.box), tid, j))
        pairs.sort(reverse=True)
        used_t, used_d, assigned = set(), set(), []
        for score, tid, j in pairs:
            if score < self.iou_thr:
                break
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid)
            used_d.add(j)
            tr = self.tracks[tid]
            tr.box, tr.last_t, tr.hits = dets[j].box, t, tr.hits + 1
            assigned.append((tid, dets[j]))
        for j, d in enumerate(dets):
            if j not in used_d and d.score >= self.new_conf:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = Track(tid, d.box, t)
                assigned.append((tid, d))
        removed = [tid for tid, tr in self.tracks.items() if t - tr.last_t > self.ttl_s]
        for tid in removed:
            del self.tracks[tid]
        return assigned, removed
