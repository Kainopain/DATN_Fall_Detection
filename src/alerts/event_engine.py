"""Máy trạng thái xác nhận sự kiện té ngã (dùng chung cho realtime và đánh giá offline).

    NORMAL ──p≥θ──▶ SUSPECT ──(k lượt liên tiếp p≥θ)──▶ ALERT ──▶ COOLDOWN
       ▲               │ p<θ                              (phát đúng 1 FallEvent)
       └───────────────┘                                      │
       └────────── hết cooldown VÀ p<θ_reset ◀────────────────┘

- UNKNOWN (pose kém / thiếu frame): không tăng bộ đếm xác nhận, không tạo sự kiện.
- Mỗi track_id có trạng thái riêng.
- Bước xác nhận sau ngã (confirm_s > 0): đủ k lượt thì CHƯA báo, giữ SUSPECT thêm confirm_s giây.
  Thấy người đứng thẳng ở một lượt sau đó → hủy (về NORMAL); hết giờ chờ → ALERT.
  UNKNOWN hay p tụt dưới θ trong lúc chờ không hủy (người nằm sàn thường bị khuất / p dao động).
  confirm_s = 0 → hành vi y như cũ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class State(str, Enum):
    NORMAL = "NORMAL"
    SUSPECT = "SUSPECT"
    ALERT = "ALERT"
    COOLDOWN = "COOLDOWN"


@dataclass
class EngineConfig:
    threshold: float = 0.75     # θ
    confirm_k: int = 3          # số lượt suy luận liên tiếp ≥ θ
    cooldown_s: float = 10.0
    reset_threshold: float = 0.5  # p phải xuống dưới mức này mới được về NORMAL sau cooldown
    confirm_s: float = 0.0        # chờ xác nhận sau khi đủ k lượt (0 = tắt)
    upright_angle: float = 30.0   # "đứng thẳng": góc thân < ... (độ)
    upright_height: float = 2.5   #               và chiều cao bbox ≥ ... × chiều dài thân

    @classmethod
    def from_dict(cls, d: dict) -> "EngineConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FallEvent:
    track_id: int
    t_alert: float
    risk_score: float
    t_first_suspect: float
    camera_id: str = "cam0"


@dataclass
class _TrackState:
    state: State = State.NORMAL
    streak: int = 0
    t_first_suspect: Optional[float] = None
    peak: float = 0.0
    t_alert: Optional[float] = None
    last_p: float = 0.0
    t_trigger: Optional[float] = None   # đang chờ xác nhận từ lúc này


@dataclass
class EventEngine:
    cfg: EngineConfig = field(default_factory=EngineConfig)
    camera_id: str = "cam0"
    tracks: dict[int, _TrackState] = field(default_factory=dict)

    def state_of(self, track_id: int) -> State:
        return self.tracks.get(track_id, _TrackState()).state

    def drop_track(self, track_id: int) -> None:
        self.tracks.pop(track_id, None)

    def pending(self, track_id: int) -> bool:
        s = self.tracks.get(track_id)
        return s is not None and s.t_trigger is not None

    def _reset(self, s: _TrackState) -> None:
        s.state, s.streak, s.t_first_suspect, s.peak, s.t_trigger = State.NORMAL, 0, None, 0.0, None

    def _fire(self, track_id: int, s: _TrackState, t: float) -> FallEvent:
        s.state, s.t_alert, s.t_trigger = State.ALERT, t, None
        return FallEvent(track_id, t, s.peak, s.t_first_suspect, self.camera_id)

    def update(self, track_id: int, t: float, p: Optional[float],
               unknown: bool = False, upright: Optional[bool] = None) -> Optional[FallEvent]:
        """Cập nhật với một lượt suy luận. p=None hoặc unknown=True → UNKNOWN.
        upright: người đang đứng thẳng ở cuối window (chỉ dùng khi confirm_s > 0)."""
        s = self.tracks.setdefault(track_id, _TrackState())
        c = self.cfg

        # Thoát COOLDOWN trước, theo thời gian
        if s.state in (State.ALERT, State.COOLDOWN):
            s.state = State.COOLDOWN
            t_alert = s.t_alert if s.t_alert is not None else t
            if t - t_alert >= c.cooldown_s and not unknown and p is not None \
                    and p < c.reset_threshold:
                self._reset(s)
            else:
                s.last_p = p or 0.0
                return None

        # Đang chờ xác nhận sau ngã
        if s.t_trigger is not None:
            if not unknown and p is not None:
                s.last_p = p
                s.peak = max(s.peak, p)
                if upright:
                    self._reset(s)          # đã đứng dậy → không phải ngã cần báo
                    return None
            if t - s.t_trigger >= c.confirm_s:
                return self._fire(track_id, s, t)
            return None

        if unknown or p is None:
            # Giữ nguyên trạng thái, không đếm thêm
            return None
        s.last_p = p

        if p >= c.threshold:
            s.streak += 1
            s.peak = max(s.peak, p)
            if s.t_first_suspect is None:
                s.t_first_suspect = t
            s.state = State.SUSPECT
            if s.streak >= c.confirm_k:
                if c.confirm_s > 0:
                    s.t_trigger = t         # giữ SUSPECT, chờ xác nhận
                    return None
                return self._fire(track_id, s, t)
        else:
            self._reset(s)
        return None

    def flush(self, track_id: int, t: float) -> Optional[FallEvent]:
        """Hết dữ liệu khi đang chờ xác nhận (clip offline bị cắt): chưa thấy đứng dậy → coi là ALERT."""
        s = self.tracks.get(track_id)
        if s is not None and s.t_trigger is not None:
            return self._fire(track_id, s, t)
        return None


def run_engine(times, probs, unknown=None, cfg: EngineConfig | None = None,
               upright=None) -> list[FallEvent]:
    """Chạy máy trạng thái trên chuỗi dự đoán của MỘT track (đánh giá offline).
    Clip hết khi đang chờ xác nhận → ALERT ở mẫu cuối (xem EventEngine.flush)."""
    eng = EventEngine(cfg or EngineConfig())
    out: list[FallEvent] = []
    t = None
    for i, (t, p) in enumerate(zip(times, probs)):
        u = bool(unknown[i]) if unknown is not None else False
        up = bool(upright[i]) if upright is not None else None
        ev = eng.update(0, float(t), float(p), u, up)
        if ev:
            out.append(ev)
    if t is not None:
        ev = eng.flush(0, float(t))
        if ev:
            out.append(ev)
    return out


def is_upright(x: np.ndarray, cfg: EngineConfig, n_last: int = 3) -> np.ndarray:
    """x: [..., T, 62] đặc trưng thô (chưa chuẩn hóa) → [...] bool: người đứng thẳng ở cuối window
    (trung vị n_last frame hợp lệ cuối: góc thân < upright_angle và bbox_h ≥ upright_height × thân)."""
    from src.features.window import FEATURE_NAMES as F
    last = x[..., -n_last:, :]
    ok = last[..., F.index("frame_valid")] > 0.5
    ang = np.degrees(np.abs(np.arctan2(last[..., F.index("trunk_sin")], last[..., F.index("trunk_cos")])))
    h = last[..., F.index("bbox_h")]
    up = (ang < cfg.upright_angle) & (h >= cfg.upright_height)
    # đa số frame hợp lệ cuối đứng thẳng (tương đương trung vị); không có frame hợp lệ → không kết luận
    n_ok = ok.sum(-1)
    return (n_ok > 0) & ((up & ok).sum(-1) * 2 > n_ok)
