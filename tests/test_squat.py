"""Lọc ngồi xổm quay mặt vào camera (squat_knee) và nhật ký khung xương."""
import json
from types import SimpleNamespace

import numpy as np

from app.pose_log import PoseLog
from src.alerts.event_engine import EngineConfig, EventEngine, head_down, head_raised, squatting

CFG = EngineConfig(squat_knee=0.4)


def body(head, sh, hip, knee, ankle, width=40):
    kp, c = np.zeros((5, 17, 2)), np.ones((5, 17))
    for idx, pt in ((range(5), head), ((5, 6), sh), ((11, 12), hip), ((13, 14), knee), ((15, 16), ankle)):
        kp[:, list(idx)] = pt
    kp[:, 5, 0] += width / 2
    kp[:, 6, 0] -= width / 2
    kp[:, 7:11] = sh
    return kp, c


def test_front_squat_is_filtered():
    k, c = body((0, 0), (0, 30), (0, 70), (0, 90), (0, 120))
    assert squatting(k, c, CFG)
    assert not squatting(k, c, EngineConfig())          # mặc định tắt
    assert not squatting(k, c * 0, CFG)                 # không thấy khớp → không kết luận


def test_lying_is_not_squat():
    assert not squatting(*body((0, 0), (30, 5), (100, 10), (130, 10), (170, 12)), CFG)   # nằm ngang
    assert not squatting(*body((0, 120), (0, 60), (0, 80), (0, 110), (0, 60)), CFG)      # đầu chúc về phía camera
    assert not squatting(*body((0, 0), (0, 30), (0, 70), (0, 90), (0, 120), width=4), CFG)   # nằm nghiêng, vai chồng nhau


def test_side_squat_keeps_head_up():
    cfg = EngineConfig(head_up=0.3)
    side = body((20, 0), (0, 26), (55, 78), (10, 90), (30, 130), width=20)     # xổm nhìn từ bên hông, thân nghiêng ~47°
    assert head_raised(*side, cfg)
    assert not head_raised(*side, EngineConfig())                               # mặc định tắt
    assert not head_raised(*body((0, 32), (0, 26), (55, 72), (10, 90), (30, 130), width=20), cfg)   # ngã: đầu ngang vai
    assert not head_raised(*body((-30, 0), (0, 30), (100, 40), (130, 40), (170, 42), width=20), cfg)  # nằm ngang hẳn


def test_head_down_on_floor_not_when_bending():
    cfg = EngineConfig(down_threshold=0.7)
    fallen = body((-30, 6), (0, 0), (40, 50), (0, 80), (10, 148), width=2)      # ngã ra xa camera, thân nghiêng ~39°
    assert head_down(*fallen, 150, cfg)
    assert not head_down(*fallen, 150, EngineConfig())                          # mặc định tắt
    assert not head_down(*fallen, None, cfg)                                    # chưa biết cỡ người lúc đứng
    assert not head_down(*body((-30, -25), (0, 0), (40, 50), (0, 80), (10, 100), width=2), 150, cfg)   # xổm, ngẩng đầu
    assert not head_down(*body((-30, 6), (0, 0), (100, 60), (90, 150), (90, 240), width=2), 150, cfg)  # đứng cúi: hông cao


def _down_run(down, p=0.8, speed=0.4):
    e = EventEngine(EngineConfig(threshold=0.99, confirm_k=1, lying_confirm_s=3.0, lying_hold_s=1.5, min_drop_speed=0.8,
                                 down_threshold=0.7))
    return [ev for i, d in enumerate(down) if (ev := e.update(1, i * 0.3, p, lying=False, drop_speed=speed, down=d))]


def test_head_down_uses_lower_threshold_and_needs_hold():
    assert len(_down_run([True] * 10)) == 1
    assert _down_run([True] + [False] * 9) == []        # cúi đầu thoáng qua
    assert _down_run([False] * 10) == []                # không gục đầu: vẫn cần p ≥ 0,99
    assert _down_run([True] * 10, p=0.5) == []
    assert _down_run([True] * 10, speed=0.1) == []      # nằm xuống rất chậm


def test_slow_lying_becomes_fall_when_head_drops():
    def run(down):
        e = EventEngine(EngineConfig(threshold=0.99, confirm_k=1, lying_confirm_s=3.0, lying_hold_s=1.5,
                                     min_drop_speed=0.8, down_threshold=0.7))
        out = [e.update(1, 0.0, 0.995, lying=True, drop_speed=0.4)]          # nằm, vai hạ chậm → chờ 30 s
        return [ev for ev in out + [e.update(1, 0.3 * i, 0.1, lying=True, drop_speed=0.4, down=down)
                                    for i in range(1, 12)] if ev]
    assert len(run(True)) == 1
    assert run(False) == []


def test_pose_log_roundtrip(tmp_path):
    log = PoseLog(tmp_path)
    k, c = body((0, 0), (0, 30), (0, 70), (0, 90), (0, 120))
    tv = SimpleNamespace(track_id=1, state="NORMAL", p=0.5, box=np.zeros(4), kp=k[0], kp_conf=c[0])
    res = SimpleNamespace(t=1.0, tracks=[tv], events=[])
    log.write(res)                                      # chưa mở → bỏ qua
    log.open()
    log.write(res)
    log.close()
    rows = [json.loads(x) for x in next(tmp_path.glob("pose_*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["tracks"][0]["kp"][5] == [20, 30]
