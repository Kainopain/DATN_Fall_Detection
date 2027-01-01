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
- Bước xác nhận tư thế nằm (lying_confirm_s > 0, bật trong configs/alerts.yaml): đủ k lượt mà thân đã nằm
  ngang → ALERT ngay. Chưa nằm → giữ SUSPECT và chờ; thấy nằm lúc nào báo lúc đó. Hết giờ chờ: thấy rõ thân
  còn thẳng (ngồi bệt, ngồi xổm) → về NORMAL; phần lớn thời gian mất pose → vẫn ALERT (thà báo nhầm hơn bỏ sót).
  lying_hold_s > 0: thấy nằm rồi còn phải nằm yên thêm lying_hold_s giây; ngồi/đứng lại trong lúc đó → về NORMAL.
  Đã ngồi bệt dưới sàn từ trước thì mốc "hạ nhanh" là floor_drop_speed (ngồi rồi ngả lưng nằm ≠ ngã).
  Nằm xuống TỪ TỪ (vai hạ chậm hơn min_drop_speed) → chưa báo; nằm yên quá slow_lying_s giây mới báo.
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
    lying_confirm_s: float = 0.0  # chờ thấy tư thế nằm trước khi báo (0 = tắt; đánh giá offline dùng 0)
    lying_angle: float = 40.0     # "nằm": góc thân so với phương thẳng đứng ≥ ... (độ)
    lying_shrink: float = 0.5     #        hoặc chiều cao thân còn ≤ ... lần lúc ngồi/đứng (ngã về phía/ra xa camera)
    shrink_drop_speed: float = 2.0  #      nhưng chỉ khi vai vừa hạ ≥ ... thân/giây (ngồi xổm chồm tới cũng làm thân ngắn lại)
    squat_knee: float = 0.0       # ngồi xổm nhìn từ phía trước: gối thấp hơn vai ≥ ... × chiều cao bộ xương → không coi là nằm (0 = tắt)
    squat_angle: float = 25.0     #        chỉ xét khi góc thân ≤ ... độ
    head_up: float = 0.0          # ngồi xổm/ngồi nghiêng: đầu cao hơn vai ≥ ... × chiều dài thân → không coi là nằm (0 = tắt)
    head_up_angle: float = 60.0   #        chỉ xét khi góc thân ≤ ... độ (nằm ngang hẳn thì bỏ qua luật này)
    down_threshold: float = 0.0   # đầu gục ngang/thấp hơn vai và người ở thấp (ngã từ thế xổm/ngồi): chỉ cần p ≥ ... (0 = tắt luật này)
    down_head: float = 0.05       #        đầu cao hơn vai không quá ... × chiều dài thân
    down_hip: float = 0.8         #        hông cao hơn cổ chân không quá ... × chiều dài thân lúc đứng (loại cúi người khi đang đứng)
    down_speed: float = 0.3       #        vai hạ ≥ ... thân/giây (quãng rơi ngắn nên mốc thấp hơn min_drop_speed)
    min_drop_speed: float = 0.0   # vai hạ ≥ ... thân/giây mới coi là ngã (0 = không xét tốc độ)
    lying_hold_s: float = 0.0     # thấy nằm rồi phải giữ nguyên thêm ... giây mới báo (0 = báo ngay)
    lost_drop_speed: float = 0.0  # mất khung xương lúc chờ: chỉ báo nếu ĐO ĐƯỢC vai vừa hạ ≥ ... thân/giây (0 = luôn báo)
    floor_drop_speed: float = 0.0 # TRƯỚC đó đã ngồi bệt dưới sàn: vai phải hạ ≥ ... thân/giây mới coi là ngã, chậm hơn → tự nằm xuống (0 = tắt)
    lying_drop_speed: float = 0.0 #        như trên nhưng trước đó đã NẰM sẵn (trở mình, cử động tay) (0 = tắt)
    floor_hip: float = 0.5        #        "ngồi sàn": hông cao hơn cổ chân không quá ... × chiều dài thân
    push_up: float = 0.0          # chống đẩy: tay chống sàn và vai nhấc lên lại ≥ ... × chiều dài thân → chờ tiếp, chưa báo (0 = tắt)
    slow_lying_s: float = 30.0    # nằm xuống từ từ rồi nằm quá ... giây thì vẫn báo (0 = không bao giờ)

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
    n_upright: int = 0                  # số lượt thấy thân thẳng / không rõ trong lúc chờ tư thế nằm
    n_unclear: int = 0
    v_max: Optional[float] = None       # tốc độ hạ vai lớn nhất đo được quanh lúc nghi ngã
    speeds: list = field(default_factory=list)   # tốc độ hạ vai của 2 window gần nhất
    t_down: Optional[float] = None      # đã thấy nằm sau cú hạ nhanh, đang chờ xem có nằm yên không
    floor: float = 0.0                  # lúc bắt đầu nghi ngã đã ở dưới sàn từ trước: tốc độ vai phải đạt (0 = không phải)
    t_slow: Optional[float] = None      # nằm xuống từ từ, tính từ lúc này


@dataclass
class EventEngine:
    cfg: EngineConfig = field(default_factory=EngineConfig)
    camera_id: str = "cam0"
    tracks: dict[int, _TrackState] = field(default_factory=dict)

    def state_of(self, track_id: int) -> State:
        return self.tracks.get(track_id, _TrackState()).state

    def drop_track(self, track_id: int) -> None:
        self.tracks.pop(track_id, None)

    def holding(self, track_id: int) -> bool:
        """Đã thấy nằm, đang chờ đủ lying_hold_s."""
        s = self.tracks.get(track_id)
        return s is not None and s.t_down is not None

    def pending(self, track_id: int) -> bool:
        s = self.tracks.get(track_id)
        return s is not None and s.t_trigger is not None

    def _reset(self, s: _TrackState) -> None:
        s.state, s.streak, s.t_first_suspect, s.peak, s.t_trigger = State.NORMAL, 0, None, 0.0, None
        s.n_upright = s.n_unclear = 0
        s.t_slow = s.t_down = s.v_max = None
        s.floor = 0.0

    def _fire(self, track_id: int, s: _TrackState, t: float) -> FallEvent:
        s.state, s.t_alert, s.t_trigger, s.t_slow, s.t_down = State.ALERT, t, None, None, None
        return FallEvent(track_id, t, s.peak, s.t_first_suspect, self.camera_id)

    def _fast(self, s: _TrackState, down: bool = False, recent: bool = False) -> bool:
        """Vai có hạ nhanh trong ~2 s vừa rồi không. Không đo được → coi là nhanh (thà báo nhầm hơn bỏ sót)."""
        known = [v for v in s.speeds if v is not None]
        if s.floor:             # ngồi sàn rồi ngả lưng: không đo được tốc độ thì coi là tự nằm xuống
            # recent: chỉ tính ~2 s vừa rồi, không dùng lại tốc độ của lần nằm xuống trước đó
            return max(known + [0.0 if recent else s.v_max or 0.0]) >= s.floor
        need = min(self.cfg.min_drop_speed, self.cfg.down_speed) if down else self.cfg.min_drop_speed
        return not known or max(known) >= need

    def _lost_ok(self, s: _TrackState) -> bool:
        """Không thấy rõ tư thế: có đủ bằng chứng là vừa ngã không."""
        return self.cfg.lost_drop_speed <= 0 or (s.v_max is not None and s.v_max >= self.cfg.lost_drop_speed)

    def _check_lying(self, track_id: int, s: _TrackState, t: float, lying: Optional[bool],
                     down: bool = False, prop: bool = False) -> Optional[FallEvent]:
        c = self.cfg
        known = [v for v in s.speeds + [s.v_max] if v is not None]
        s.v_max = max(known) if known else None
        if s.t_slow is not None:                # đã nằm xuống từ từ
            if lying is False:
                self._reset(s)                  # ngồi/đứng dậy
            elif (down or (s.floor and t - s.t_slow <= 1.5)) and c.lying_hold_s > 0 and self._fast(s, down, recent=True):
                # lúc đầu tưởng tự nằm xuống, giờ thấy đầu gục và vai vừa hạ → chờ xác nhận như một cú ngã
                s.t_slow, s.t_down, s.n_upright, s.n_unclear = None, t, 0, 0
            elif c.slow_lying_s > 0 and t - s.t_slow >= c.slow_lying_s:
                return self._fire(track_id, s, t)
            return None
        if s.t_down is not None:                # đã thấy nằm: đếm lượt còn nằm / mất pose so với lượt thân thẳng
            if prop:                            # đang chống tay nâng người: đếm lại từ đầu, nằm bẹp đủ lâu mới báo
                s.t_down, s.n_upright, s.n_unclear = t, 0, 0
                return None
            if lying is False:
                s.n_upright += 1
            else:
                s.n_unclear += 1
            if t - s.t_down >= c.lying_hold_s:
                if s.n_upright >= s.n_unclear:
                    self._reset(s)
                    return None
                return self._fire(track_id, s, t)
            return None
        if lying:
            if self._fast(s, down):
                if c.lying_hold_s > 0:
                    s.t_down, s.n_upright, s.n_unclear = t, 0, 0
                    return None
                return self._fire(track_id, s, t)
            s.t_slow = t
            return None
        if lying is None:
            s.n_unclear += 1
        else:
            s.n_upright += 1
        if t - s.t_trigger >= c.lying_confirm_s:
            if s.n_upright > s.n_unclear or not self._lost_ok(s):
                self._reset(s)
            elif self._fast(s):
                return self._fire(track_id, s, t)
            else:
                s.t_slow = t
        return None

    def lost(self, track_id: int, t: float) -> Optional[FallEvent]:
        """Track sắp bị xóa vì không còn thấy người. Đang chờ tư thế nằm mà mất dấu (ngã khuất sau đồ vật, ra mép
        khung) → vẫn báo, trừ khi trước đó chủ yếu thấy thân thẳng."""
        s = self.tracks.get(track_id)
        if s is None or s.t_trigger is None or self.cfg.lying_confirm_s <= 0 or s.n_upright > s.n_unclear \
                or s.t_slow is not None or not self._fast(s) or not self._lost_ok(s):
            return None
        return self._fire(track_id, s, t)

    def update(self, track_id: int, t: float, p: Optional[float],
               unknown: bool = False, upright: Optional[bool] = None,
               lying: Optional[bool] = None, drop_speed: Optional[float] = None,
               down: bool = False, floor: float = 0.0,
               prop: bool = False) -> Optional[FallEvent]:
        """Cập nhật với một lượt suy luận. p=None hoặc unknown=True → UNKNOWN.
        upright: người đang đứng thẳng ở cuối window (chỉ dùng khi confirm_s > 0).
        lying: True = thân nằm ngang, False = thân thẳng, None = không rõ; drop_speed: tốc độ hạ vai lớn nhất trong window
        (thân/giây, None = không đo được). Hai tham số này chỉ dùng khi lying_confirm_s > 0.
        down: đầu gục và người ở thấp (xem head_down) → coi là nằm, dùng ngưỡng down_threshold.
        floor: trước đó đã ở dưới sàn → tốc độ vai phải đạt (xem on_floor), chỉ xét ở lượt bắt đầu nghi ngã.
        prop: đang chống tay nâng người lên (xem propped_up) → chỉ xét khi đang chờ nằm yên."""
        s = self.tracks.setdefault(track_id, _TrackState())
        c = self.cfg
        s.speeds = (s.speeds + [drop_speed])[-2:]
        down = down and c.down_threshold > 0 and c.lying_confirm_s > 0
        lying = True if down else lying
        theta = min(c.threshold, c.down_threshold) if down else c.threshold

        # Thoát COOLDOWN trước, theo thời gian
        if s.state in (State.ALERT, State.COOLDOWN):
            s.state = State.COOLDOWN
            t_alert = s.t_alert if s.t_alert is not None else t
            if t - t_alert >= c.cooldown_s and not unknown and p is not None \
                    and (p < c.reset_threshold or (c.lying_confirm_s > 0 and lying is False)):
                # người ngồi sàn có p cao liên tục: thấy thân đã thẳng lại là đủ để theo dõi cú ngã tiếp theo
                self._reset(s)
            else:
                s.last_p = p or 0.0
                return None

        # Đang chờ thấy tư thế nằm
        if s.t_trigger is not None and c.lying_confirm_s > 0:
            if not unknown and p is not None:
                s.last_p = p
                s.peak = max(s.peak, p)
            return self._check_lying(track_id, s, t, lying, down, prop)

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

        if p >= theta:
            s.streak += 1
            s.peak = max(s.peak, p)
            if s.t_first_suspect is None:
                s.t_first_suspect = t
            s.state = State.SUSPECT
            if s.streak >= c.confirm_k:
                if c.lying_confirm_s > 0:
                    s.t_trigger, s.n_upright, s.n_unclear = t, 0, 0
                    s.floor = floor
                    return self._check_lying(track_id, s, t, lying, down)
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


def posture(x: np.ndarray, t: np.ndarray, cfg: EngineConfig, n_last: int = 5) -> tuple[Optional[bool], Optional[float]]:
    """x: [T, 62] đặc trưng thô của một window, t: [T] thời điểm thật (giây) → (đang nằm?, tốc độ hạ vai lớn nhất tính theo thân/giây).

    Đang nằm (n_last frame cuối): góc thân ≥ lying_angle, HOẶC khoảng cách dọc vai–hông còn ≤ lying_shrink lần chiều
    dài thân trong window VÀ vai vừa hạ nhanh ≥ shrink_drop_speed (ngã ngửa ra xa camera). None = không thấy vai/hông.
    """
    from src.features.window import FEATURE_NAMES as F
    c = {n: x[:, F.index(n)] for n in ("kp5_x", "kp5_y", "kp6_x", "kp6_y", "mask5", "mask6", "disp_y",
                                       "trunk_sin", "trunk_cos", "frame_valid")}
    valid = c["frame_valid"] > 0.5
    both = valid & (c["mask5"] > 0) & (c["mask6"] > 0)
    sx, sy = (c["kp5_x"] + c["kp6_x"]) / 2, (c["kp5_y"] + c["kp6_y"]) / 2     # vai-giữa so với hông-giữa
    torso = float(np.percentile(np.hypot(sx, sy)[both], 90)) if both.any() else 0.0
    speed = None
    if torso > 1e-3:
        # FPS thực tế thay đổi theo máy (chạy pin có thể còn 6) → chia cho thời gian thật, không giả định 10 FPS
        y = (sy + c["disp_y"]) / torso
        step = int(np.clip(round(0.3 / max(float(np.median(np.diff(t))), 1e-3)), 1, len(t) - 1))
        dt = np.maximum(t[step:] - t[:-step], 1e-3)
        pair = both[step:] & both[:-step]
        if pair.any():
            speed = float(((y[step:] - y[:-step]) / dt)[pair].max())
    v, b = valid[-n_last:], both[-n_last:]
    if not v.any():
        return None, speed
    ang = np.degrees(np.abs(np.arctan2(c["trunk_sin"], c["trunk_cos"])))[-n_last:][v]
    lying = bool(np.median(ang) >= cfg.lying_angle)
    if not lying and torso > 1e-3 and b.any() and speed is not None and speed >= cfg.shrink_drop_speed:
        lying = bool(np.median(-sy[-n_last:][b]) / torso <= cfg.lying_shrink)
    return lying, speed


def torso_height(kp: np.ndarray, conf: np.ndarray, conf_thr: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """kp: [T, 17, 2] pixel → (chiều cao dọc vai–hông, góc thân theo độ) mỗi frame; NaN khi không thấy đủ vai và hông."""
    ok = (conf[:, [5, 6]].max(1) >= conf_thr) & (conf[:, [11, 12]].max(1) >= conf_thr)
    def mid(i, j):
        w = (conf[:, [i, j]] >= conf_thr)[..., None].astype(float)
        return (np.nan_to_num(kp[:, [i, j]]) * w).sum(1) / np.maximum(w.sum(1), 1)
    d = mid(11, 12) - mid(5, 6)
    h, ang = d[:, 1].copy(), np.degrees(np.abs(np.arctan2(d[:, 0], d[:, 1])))
    h[~ok], ang[~ok] = np.nan, np.nan
    return h, ang


def still_down(kp: np.ndarray, conf: np.ndarray, ref_h: Optional[float], cfg: EngineConfig,
               conf_thr: float = 0.3, n_last: int = 5) -> Optional[bool]:
    """Còn nằm không, so với chiều cao thân TRƯỚC khi ngã (ref_h, pixel). Cần mốc riêng vì sau ~2 s cả window đều là
    lúc nằm, thân ngắn lại không còn gì để so (ngã về phía/ra xa camera). None = không thấy vai/hông."""
    h, ang = torso_height(kp[-n_last:], conf[-n_last:], conf_thr)
    if np.isnan(h).all():
        return None
    if np.nanmedian(ang) >= cfg.lying_angle:
        return True
    return bool(ref_h is not None and np.nanmedian(h) <= cfg.lying_shrink * ref_h)


def squatting(kp: np.ndarray, conf: np.ndarray, cfg: EngineConfig, conf_thr: float = 0.3, n_last: int = 5) -> bool:
    """Ngồi xổm/ngồi bệt quay mặt vào camera: thân ngắn lại trong ảnh giống ngã dọc hướng camera, nhưng thân vẫn thẳng
    đứng, hai vai dang rộng, đầu ở trên vai và gối nằm rõ dưới vai. Chỉ kết luận khi thấy đủ vai, hông, gối ở đa số frame cuối. kp: [T, 17, 2] pixel."""
    if cfg.squat_knee <= 0:
        return False
    k, c = kp[-n_last:], conf[-n_last:]
    ok = (c[:, [5, 6, 11, 12]] >= conf_thr).all(1) & (c[:, [13, 14]].max(1) >= conf_thr)
    hits = 0
    for q, w in zip(k[ok], c[ok]):
        sh, hip, knee = q[[5, 6]].mean(0), q[[11, 12]].mean(0), q[[13, 14]][w[[13, 14]] >= conf_thr].mean(0)
        ys = q[w >= conf_thr, 1]
        head = q[:5][w[:5] >= conf_thr]
        if len(head) and head[:, 1].mean() >= sh[1]:
            continue                        # đầu thấp hơn vai: nằm quay đầu về phía camera, không phải ngồi xổm
        if abs(q[5, 0] - q[6, 0]) < 0.5 * abs(hip[1] - sh[1]):
            continue                        # hai vai chồng lên nhau: không quay mặt vào camera (nằm nghiêng dọc hướng nhìn)
        ang = np.degrees(np.abs(np.arctan2(hip[0] - sh[0], hip[1] - sh[1])))
        hits += bool(ang <= cfg.squat_angle and knee[1] - sh[1] >= cfg.squat_knee * max(np.ptp(ys), 1e-3))
    return hits * 2 > len(k)


def head_raised(kp: np.ndarray, conf: np.ndarray, cfg: EngineConfig, conf_thr: float = 0.3, n_last: int = 5) -> bool:
    """Còn ngẩng đầu: đầu cao hơn vai rõ rệt trong khi thân chỉ nghiêng vừa phải (ngồi xổm nhìn từ bên hông, chồm tới).
    Người ngã nằm sàn thì đầu ngang hoặc thấp hơn vai. Cần thấy đầu, vai, hông ở đa số frame cuối. kp: [T, 17, 2] pixel."""
    if cfg.head_up <= 0:
        return False
    k, c = kp[-n_last:], conf[-n_last:]
    ok = (c[:, [5, 6, 11, 12]] >= conf_thr).all(1) & (c[:, :5].max(1) >= conf_thr)
    hits = 0
    for q, w in zip(k[ok], c[ok]):
        head, sh, hip = q[:5][w[:5] >= conf_thr].mean(0), q[[5, 6]].mean(0), q[[11, 12]].mean(0)
        ang = np.degrees(np.abs(np.arctan2(hip[0] - sh[0], hip[1] - sh[1])))
        hits += bool(ang <= cfg.head_up_angle and sh[1] - head[1] >= cfg.head_up * np.hypot(*(hip - sh)))
    return hits * 2 > len(k)


def torso_length(kp: np.ndarray, conf: np.ndarray, conf_thr: float = 0.3) -> Optional[float]:
    """kp: [17, 2] của một frame → khoảng cách vai–hông (pixel); None khi không thấy đủ."""
    if conf[[5, 6, 11, 12]].min() < conf_thr:
        return None
    return float(np.hypot(*(kp[[11, 12]].mean(0) - kp[[5, 6]].mean(0))))


def head_down(kp: np.ndarray, conf: np.ndarray, stand_len: Optional[float], cfg: EngineConfig,
              conf_thr: float = 0.3, n_last: int = 5) -> bool:
    """Đầu gục ngang/thấp hơn vai trong khi hông đã ở gần sàn: ngã từ thế xổm/ngồi, kể cả ngã ra xa camera (thân trong
    ảnh chỉ nghiêng 30–45°). Người ngồi xổm vẫn ngẩng đầu; người đứng cúi thì hông còn cao.
    stand_len: chiều dài thân lúc đứng (pixel) của chính người đó. kp: [T, 17, 2] pixel."""
    if cfg.down_threshold <= 0 or not stand_len:
        return False
    k, c = kp[-n_last:], conf[-n_last:]
    ok = (c[:, [5, 6, 11, 12]] >= conf_thr).all(1) & (c[:, :5].max(1) >= conf_thr) & (c[:, 15:].max(1) >= conf_thr)
    hits = 0
    for q, w in zip(k[ok], c[ok]):
        head, sh, hip = q[:5][w[:5] >= conf_thr].mean(0), q[[5, 6]].mean(0), q[[11, 12]].mean(0)
        ankle = q[15:][w[15:] >= conf_thr].mean(0)
        hits += bool(sh[1] - head[1] <= cfg.down_head * np.hypot(*(hip - sh))
                     and ankle[1] - hip[1] <= cfg.down_hip * stand_len)
    return hits * 2 > len(k)


def hip_ankle(kp: np.ndarray, conf: np.ndarray, conf_thr: float = 0.3) -> Optional[tuple[float, float, float]]:
    """kp: [17, 2] của một frame → (hông cao hơn cổ chân bao nhiêu pixel, chiều dài thân, góc thân theo độ); None khi không thấy đủ."""
    n = torso_length(kp, conf, conf_thr)
    ok = conf[15:] >= conf_thr
    if n is None or not ok.any():
        return None
    dx, dy = kp[[11, 12]].mean(0) - kp[[5, 6]].mean(0)
    return float(kp[15:][ok, 1].mean() - kp[[11, 12], 1].mean()), n, float(np.degrees(np.arctan2(abs(dx), dy)))


def on_floor(hist, t: float, cfg: EngineConfig, t_from: float = 4.0, t_to: float = 1.2,
             n_min: int = 5, body: float = 0.0) -> Optional[tuple[float, float]]:
    """Người đã ở dưới sàn TRƯỚC khi nghi ngã (xét t_from..t_to giây trước)? → (tốc độ vai phải đạt mới coi là ngã,
    chiều dài thân lúc đó tính bằng pixel), None = không phải hoặc không thấy đủ khớp (giữ luật cũ).
    - Ngồi bệt: hông luôn sát cổ chân và thân thẳng ≤ 45° ở giây cuối của khoảng → floor_drop_speed.
    - Đã nằm sẵn suốt khoảng đó → lying_drop_speed (trở mình, cử động tay không phải cú ngã mới).
    Dùng phân vị 75/25 chứ không dùng trung vị: vừa đứng trong khoảng đó thì không tính.
    body: chiều dài thân đã biết của người này (pixel). Khi đã nằm, thân trong ảnh có thể co ngắn nên phải dùng cỡ này.
    hist: các (thời điểm, hông–cổ chân, chiều dài thân, góc thân) từ hip_ankle."""
    a = np.array([h for h in hist if t_to <= t - h[0] <= t_from])
    if len(a) < n_min:
        return None
    size = float(np.percentile(a[:, 2], 75))
    if np.percentile(a[:, 1], 75) > cfg.floor_hip * np.median(a[:, 2]):
        return None
    late = a[t - a[:, 0] <= t_to + 1.0, 3]
    if cfg.floor_drop_speed > 0 and len(late) and np.median(late) <= 45:
        return cfg.floor_drop_speed, size
    if cfg.lying_drop_speed > 0 and t - a[0, 0] >= t_from - 1.0 and np.percentile(a[:, 3], 25) >= 60:
        return cfg.lying_drop_speed, max(size, body)
    return None


def drop_speed_px(kp: np.ndarray, conf: np.ndarray, t: np.ndarray, conf_thr: float = 0.3, min_dt: float = 0.3,
                  max_dt: float = 1.0) -> Optional[float]:
    """Tốc độ hạ vai lớn nhất trong window, pixel/giây. Khác posture(): không chia cho chiều dài thân trong window, vì
    nằm dọc hướng nhìn thì thân co ngắn và tốc độ bị thổi phồng. Mất khớp ở giữa thì lấy trung bình qua quãng trống."""
    ok = (conf[:, [5, 6]] >= conf_thr).all(1)
    y, s = kp[ok][:, [5, 6], 1].mean(1), np.asarray(t)[ok]
    v = []
    for i in range(len(s)):
        j = np.flatnonzero((s - s[i] >= min_dt - 1e-3) & (s - s[i] <= max_dt))
        if len(j):
            v.append((y[j[0]] - y[i]) / (s[j[0]] - s[i]))
    return float(max(v)) if v else None


def propped_up(kp: np.ndarray, conf: np.ndarray, body: float, cfg: EngineConfig, conf_thr: float = 0.3,
               n_last: int = 3) -> bool:
    """Chống đẩy: cổ tay ở mặt sàn (thấp hơn hông, không cao hơn cổ chân đáng kể), vai cao hơn cổ tay và vừa NHẤC LÊN
    rõ rệt so với điểm thấp nhất trong window. Cần có chuyển động nhấc lên vì người ngã sấp duỗi tay về phía camera
    cũng có cổ tay thấp hơn vai, nhưng nằm yên. body: chiều dài thân đã biết (pixel); kp: [T, 17, 2] pixel."""
    if cfg.push_up <= 0 or body <= 0:
        return False
    ok = (conf[:, [5, 6, 11, 12]] >= conf_thr).all(1)
    if not ok.any():
        return False
    low = kp[ok][:, [5, 6], 1].mean(1).max()
    for q, w, good in zip(kp[-n_last:], conf[-n_last:], ok[-n_last:]):
        wr, an = w[[9, 10]] >= conf_thr, w[[15, 16]] >= conf_thr
        if not good or not wr.any():
            continue
        sh, hip, wrist = q[[5, 6], 1].mean(), q[[11, 12], 1].mean(), q[[9, 10]][wr, 1].mean()
        if low - sh >= cfg.push_up * body and wrist - sh >= 0.4 * body and wrist - hip >= 0.1 * body \
                and (not an.any() or wrist >= q[[15, 16]][an, 1].mean() - 0.25 * body):
            return True
    return False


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
