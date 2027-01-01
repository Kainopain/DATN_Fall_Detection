"""Pipeline realtime cho một camera (mục 15.1).

frame → pose → tracker → buffer theo track (lấy mẫu target_fps theo timestamp)
→ đủ T mẫu: mỗi `stride` mẫu tính window_features → p(fall) → EventEngine → FallEvent.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from src.alerts.event_engine import EngineConfig, EventEngine, FallEvent, drop_speed_px, head_down, head_raised, hip_ankle, is_upright, \
    on_floor, posture, propped_up, squatting, still_down, torso_height, torso_length
from src.features.window import window_features
from src.pose.estimator import PoseEstimator
from src.pose.tracker import ExternalIdTracker, IoUTracker, iou
from src.training.common import FallClassifier


# Mức cảnh báo hiển thị (mục 16.1): trạng thái máy → mức cho người vận hành
LEVEL_OF_STATE = {"OBSERVING": "INFO", "NORMAL": "INFO", "UNKNOWN": "UNKNOWN",
                  "SUSPECT": "SUSPECT", "ALERT": "ALERT", "COOLDOWN": "ALERT"}


@dataclass
class TrackView:
    track_id: int
    box: np.ndarray
    kp: np.ndarray
    kp_conf: np.ndarray
    state: str
    p: Optional[float]
    samples: int

    @property
    def level(self) -> str:
        return LEVEL_OF_STATE.get(self.state, "INFO")


@dataclass
class SuspectEvent:
    """Track vừa chuyển NORMAL → SUSPECT (p ≥ θ nhưng chưa đủ k lượt): chỉ hiển thị vàng + ghi nhật ký."""
    track_id: int
    t: float
    p: float


@dataclass
class FrameResult:
    t: float
    tracks: list[TrackView]
    events: list[FallEvent]
    pose_ms: float
    cls_ms: float
    total_ms: float
    suspects: list[SuspectEvent] = field(default_factory=list)


@dataclass
class _Buffer:
    kp: deque
    conf: deque
    t: deque
    since_infer: int = 0
    last_p: Optional[float] = None
    last_unknown: bool = False
    torso: deque = field(default_factory=lambda: deque(maxlen=600))   # chiều dài thân ~60 s gần nhất → cỡ người lúc đứng
    by_down: bool = False           # đang chờ xác nhận chỉ nhờ dấu hiệu đầu gục (chưa thấy thân nằm ngang)
    hips: deque = field(default_factory=lambda: deque(maxlen=60))     # (t, hông–cổ chân, chiều dài thân, góc thân) ~6 s gần nhất
    floor: Optional[tuple] = None   # đã ở dưới sàn trước khi nghi ngã: (tốc độ cần đạt, chiều dài thân lúc đó), xem on_floor
    first_t: float = 0.0            # lúc và chỗ track xuất hiện / được thấy lần cuối (xem _replaced)
    first_box: Optional[np.ndarray] = None
    last_t: float = 0.0
    last_box: Optional[np.ndarray] = None
    ref_h: Optional[float] = None   # chiều cao thân (pixel) trước cú ngã đang chờ xác nhận


@dataclass
class FallPipeline:
    classifier: FallClassifier
    pose: PoseEstimator
    engine: EventEngine
    tracker: IoUTracker = field(default_factory=IoUTracker)
    conf_thr: float = 0.3
    max_gap: int = 3
    buffers: dict[int, _Buffer] = field(default_factory=dict)
    tracker_kind: str = "iou"   # "iou" | "bytetrack" | "botsort" (mục 12.3)
    min_move: float = 0.0       # track chưa từng di chuyển ≥ min_move × chiều cao bbox → không báo ngã (0 = tắt)
    sure_conf: float = 0.6      # …trừ khi YOLO chắc chắn là người (trung vị độ tin cậy ≥ mức này)

    @classmethod
    def from_config(cls, cfg: dict, pose_cfg: dict) -> "FallPipeline":
        from src.common.config import resolve

        clf = FallClassifier(resolve(cfg["model_dir"]))
        eng_cfg = dict(cfg.get("engine", {}))
        eng_cfg.update(clf.cfg.get("engine", {}))      # ngưỡng chọn trên validation
        eng_cfg.update(cfg.get("engine_override", {}))  # chỉnh tay của admin (nếu có)
        pose = PoseEstimator(pose_cfg["weights"], pose_cfg.get("imgsz", 640), pose_cfg.get("conf", 0.35),
                             pose_cfg.get("device", "cpu"))
        tr = cfg.get("tracker", {})
        pre = clf.cfg["preprocess"]
        kind = tr.get("type", "iou")
        trk = IoUTracker(tr.get("iou_thr", 0.25), tr.get("ttl_s", 2.0), tr.get("new_conf", 0.0)) if kind == "iou" \
            else ExternalIdTracker(tr.get("ttl_s", 2.0))
        return cls(clf, pose, EventEngine(EngineConfig.from_dict(eng_cfg), cfg.get("camera_id", "cam0")),
                   trk, pre.get("conf_thr", 0.3), pre.get("max_gap", 3), tracker_kind=kind,
                   min_move=float(tr.get("min_move", 0.0)), sure_conf=float(tr.get("sure_conf", 0.6)))

    @property
    def window(self) -> int:
        return self.classifier.window

    def _push(self, tid: int, kp: np.ndarray, conf: np.ndarray, t: float) -> bool:
        """Thêm mẫu nếu đã đủ 1/fps kể từ mẫu trước. Trả True nếu đã thêm."""
        b = self.buffers.get(tid)
        if b is None:
            T = self.window
            b = self.buffers[tid] = _Buffer(deque(maxlen=T), deque(maxlen=T), deque(maxlen=T))
        period = 1.0 / self.classifier.fps
        if b.t and t - b.t[-1] < period * 0.8:
            return False
        b.kp.append(kp)
        b.conf.append(conf)
        b.t.append(t)
        n = torso_length(kp, conf, self.conf_thr)
        if n is not None:
            b.torso.append(n)
        h = hip_ankle(kp, conf, self.conf_thr)
        if h is not None:
            b.hips.append((t, *h))
        b.since_infer += 1
        return True

    def _replaced(self, tid: int, t: float) -> bool:
        """Track tid đã mất dấu, nhưng chính người đó đang đứng dưới ID mới → không phải ngã.
        ID mới phải xuất hiện đúng chỗ, đúng lúc ID cũ mất (người khác đi tới thì xuất hiện ở chỗ khác)
        và hiện đang đứng thẳng, hông cao hẳn so với cổ chân. Không chắc → False (vẫn báo)."""
        old = self.buffers.get(tid)
        if old is None or old.last_box is None or t - old.last_t < 0.5:
            return False
        for k, b in self.buffers.items():
            if k == tid or b.first_box is None or not -1.0 <= b.first_t - old.last_t <= 1.0 \
                    or iou(b.first_box, old.last_box) < 0.2 or t - b.last_t > 0.5 or len(b.kp) < 5:
                continue
            _, ang = torso_height(np.stack(list(b.kp)[-5:]), np.stack(list(b.conf)[-5:]), self.conf_thr)
            # so với cỡ người đã biết: nằm dọc hướng nhìn thì thân co ngắn, tỉ lệ hông/thân trông như đang đứng
            size = max(np.percentile(x.torso, 90) if x.torso else 0.0 for x in (old, b))
            h = [d / max(size, n) for s, d, n, _ in b.hips if t - s <= 0.6]
            if np.isfinite(ang).sum() >= 3 and np.nanmedian(ang) < self.engine.cfg.upright_angle \
                    and len(h) >= 3 and np.median(h) > 0.72:
                return True
        return False

    def _step(self, tid: int, kp: np.ndarray, conf: np.ndarray, t: float,
              suspects: Optional[list] = None) -> tuple[Optional[FallEvent], float]:
        if not self._push(tid, kp, conf, t):
            return None, 0.0
        b = self.buffers[tid]
        if len(b.t) < self.window or b.since_infer < self.classifier.stride:
            return None, 0.0
        b.since_infer = 0
        wf = window_features(np.stack(b.kp), np.stack(b.conf), np.array(b.t),
                             self.conf_thr, self.max_gap)
        unknown = wf.valid_ratio < self.classifier.min_valid
        tr = self.tracker.tracks.get(tid)
        if self.min_move > 0 and tr is not None and not tr.is_person(self.sure_conf):
            unknown = True      # vật đứng yên + độ tin cậy thấp (quần áo treo…) → chưa coi là người
        p = None if unknown else self.classifier(wf.x)
        b.last_p, b.last_unknown = p, unknown
        before = self.engine.state_of(tid).value
        up = bool(is_upright(wf.x, self.engine.cfg)) if self.engine.cfg.confirm_s > 0 else None
        lying, speed = posture(wf.x, np.array(b.t), self.engine.cfg) if self.engine.cfg.lying_confirm_s > 0 else (None, None)
        if self.engine.holding(tid):
            lying = still_down(np.stack(b.kp), np.stack(b.conf), b.ref_h, self.engine.cfg, self.conf_thr)
        if lying and any(f(np.stack(b.kp), np.stack(b.conf), self.engine.cfg, self.conf_thr)
                         for f in (squatting, head_raised)):
            lying = False
        was_holding = self.engine.holding(tid)
        stand = float(np.percentile(b.torso, 90)) if len(b.torso) >= self.window else None
        down = head_down(np.stack(b.kp), np.stack(b.conf), stand, self.engine.cfg, self.conf_thr)
        if was_holding:         # mỗi lần chờ phải được xác nhận bằng chính dấu hiệu đã khởi động nó
            if not b.by_down:
                down = False
            elif lying and not down:
                # ngẩng đầu lại trong lúc chờ → chỉ là ngồi xổm cúi đầu thoáng qua, trừ khi thân đã nằm ngang hẳn
                _, ang = torso_height(np.stack(b.kp)[-5:], np.stack(b.conf)[-5:], self.conf_thr)
                lying = bool(np.nanmedian(ang) >= self.engine.cfg.lying_angle) if np.isfinite(ang).any() else None
        if not self.engine.pending(tid):
            b.floor = on_floor(b.hips, t, self.engine.cfg,
                               body=float(np.percentile(b.torso, 90)) if b.torso else 0.0)
        if b.floor:
            speed = drop_speed_px(np.stack(b.kp), np.stack(b.conf), np.array(b.t), self.conf_thr)
            speed = None if speed is None else speed / max(b.floor[1], 1.0)
        prop = was_holding and propped_up(np.stack(b.kp), np.stack(b.conf), float(np.percentile(b.torso, 90)) if b.torso else 0.0,
                                          self.engine.cfg, self.conf_thr)
        ev = self.engine.update(tid, t, p, unknown, up, lying, speed, down,
                                b.floor[0] if b.floor else 0.0, prop)
        if ev and self._replaced(tid, t):
            ev = None
            self.engine.drop_track(tid)
        if self.engine.holding(tid) and not was_holding:
            b.by_down = down and not lying
            h, _ = torso_height(np.stack(b.kp), np.stack(b.conf), self.conf_thr)
            b.ref_h = None if np.isnan(h).all() else float(np.nanpercentile(h, 90))
        if suspects is not None and before == "NORMAL" and self.engine.state_of(tid).value == "SUSPECT":
            suspects.append(SuspectEvent(tid, t, float(p)))
        return ev, (self.classifier.last_latency_ms or 0.0) if p is not None else 0.0

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        t0 = time.perf_counter()
        if self.tracker_kind == "iou":
            dets = self.pose(frame)
            t1 = time.perf_counter()
            assigned, removed = self.tracker.update(dets, t)
        else:
            pairs = self.pose.track(frame, f"{self.tracker_kind}.yaml")
            t1 = time.perf_counter()
            assigned, removed = self.tracker.update_ids(pairs, t)
        if self.min_move > 0:
            for tid, d in assigned:
                self.tracker.tracks[tid].note_motion(self.min_move, d.score)
        events: list[FallEvent] = []
        suspects: list[SuspectEvent] = []
        views: list[TrackView] = []
        cls_ms = 0.0
        for tid in removed:
            ev = self.engine.lost(tid, t)
            if ev and not self._replaced(tid, t):
                events.append(ev)
            self.buffers.pop(tid, None)
            self.engine.drop_track(tid)
        # Track còn sống nhưng frame này không thấy người → mẫu thiếu (giống offline: conf=0)
        seen = {tid for tid, _ in assigned}
        for tid in list(self.tracker.tracks):
            if tid not in seen and tid in self.buffers:
                nan_kp, zero_c = np.full((17, 2), np.nan, np.float32), np.zeros(17, np.float32)
                ev, ms = self._step(tid, nan_kp, zero_c, t, suspects)
                cls_ms += ms
                if ev:
                    events.append(ev)
                b = self.buffers[tid]
                if len(b.t) >= self.window:  # vẫn hiển thị người đang mất pose (bbox cuối)
                    views.append(TrackView(tid, self.tracker.tracks[tid].box, nan_kp, zero_c,
                                           self.engine.state_of(tid).value, b.last_p, len(b.t)))
        for tid, d in assigned:
            ev, ms = self._step(tid, d.kp, d.kp_conf, t, suspects)
            cls_ms += ms
            if ev:
                events.append(ev)
            b = self.buffers[tid]
            if b.first_box is None:
                b.first_t, b.first_box = t, d.box.copy()
            b.last_t, b.last_box = t, d.box.copy()
            if len(b.t) < self.window:
                state = "OBSERVING"
            elif b.last_unknown:
                state = "UNKNOWN" if self.engine.state_of(tid).value == "NORMAL" else self.engine.state_of(tid).value
            else:
                state = self.engine.state_of(tid).value
            views.append(TrackView(tid, d.box, d.kp, d.kp_conf, state, b.last_p, len(b.t)))
        t2 = time.perf_counter()
        return FrameResult(t, views, events, (t1 - t0) * 1000, cls_ms, (t2 - t0) * 1000, suspects)

    def reset(self) -> None:
        self.buffers.clear()
        self.tracker.tracks.clear()
        self.engine.tracks.clear()
        if self.tracker_kind != "iou" and hasattr(self.pose, "reset_tracker"):
            self.pose.reset_tracker()


def default_model_dir() -> Optional[Path]:
    from src.common.config import ROOT
    for d in (ROOT / "models" / "gru" / "latest", ROOT / "models" / "tcn" / "latest"):
        if (d / "model.pt").exists():
            return d
    return None
