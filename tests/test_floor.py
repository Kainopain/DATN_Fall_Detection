"""Ngồi sàn rồi ngả lưng nằm (floor_drop_speed) và người đã đứng dậy dưới ID mới (_replaced)."""
from types import SimpleNamespace

import numpy as np

from src.alerts.event_engine import EngineConfig, EventEngine, drop_speed_px, hip_ankle, on_floor
from src.inference.pipeline import FallPipeline

CFG = EngineConfig(threshold=0.99, confirm_k=1, lying_confirm_s=3.0, lying_hold_s=1.5, min_drop_speed=0.8,
                   lost_drop_speed=2.0, floor_drop_speed=3.2, lying_drop_speed=2.0)


def run(speed, floor, n=8, cfg=CFG, lying=True):
    e = EventEngine(cfg)
    return [ev for i in range(n) if (ev := e.update(1, i * 0.3, 0.995, lying=lying, drop_speed=speed, floor=floor))]


def test_lying_down_from_floor_is_not_a_fall():
    assert run(2.5, floor=3.2) == []
    assert len(run(2.5, floor=0.0)) == 1              # cùng tốc độ nhưng từ thế đứng: vẫn báo
    assert len(run(5.0, floor=3.2)) == 1               # đang ngồi mà đổ xuống rất nhanh: vẫn báo


def test_lying_from_floor_still_alerts_after_30s():
    ev = run(2.5, floor=3.2, n=120)
    assert len(ev) == 1 and 30 <= ev[0].t_alert <= 31


def test_lost_pose_from_floor():
    assert run(2.5, floor=3.2, lying=None, n=15) == []
    assert len(run(5.0, floor=3.2, lying=None, n=15)) == 1


def test_on_floor_looks_before_the_fall():
    hist = lambda f, ang=10.0: [(i * 0.1, f(i * 0.1), 100.0, ang) for i in range(41)]
    assert on_floor(hist(lambda s: 40.0), 4.0, CFG) == (3.2, 100.0)
    assert on_floor(hist(lambda s: -40.0, ang=150.0), 4.0, CFG) == (2.0, 100.0)     # đã nằm sẵn
    assert on_floor(hist(lambda s: -40.0, ang=150.0), 4.0, CFG, body=250.0) == (2.0, 250.0)    # thân co ngắn khi nằm
    assert on_floor(hist(lambda s: 40.0), 4.0, CFG, body=250.0) == (3.2, 100.0)
    assert on_floor(hist(lambda s: 130.0), 4.0, CFG) is None
    assert on_floor(hist(lambda s: 130.0 if s < 1.5 else 20.0), 4.0, CFG) is None   # vừa đứng cách đây 2,5 s
    assert on_floor([], 4.0, CFG) is None                                            # không thấy cổ chân
    assert on_floor(hist(lambda s: 40.0), 4.0, EngineConfig()) is None               # mặc định tắt


def test_old_speed_is_not_reused_while_lying():
    """Nằm xuống xong mới vọt tốc độ một lần rồi nằm yên, đầu gục: không được báo (webcam 01/01/2027 12:13:55)."""
    e = EventEngine(CFG)
    out = [e.update(1, i * 0.3, 0.995, lying=True, drop_speed=5.0 if i == 8 else 1.0, down=i > 15, floor=3.2)
           for i in range(40)]
    assert not any(out)


def test_drop_speed_ignores_shrinking_torso():
    t = np.arange(20) * 0.1
    kp, c = np.zeros((20, 17, 2)), np.ones((20, 17))
    kp[:, [5, 6], 1] = np.clip(100 * t, 0, 100)[:, None]            # vai hạ 100 pixel/giây
    kp[:, [11, 12], 1] = 120
    assert abs(drop_speed_px(kp, c, t) - 100) < 1
    c[5:9] = 0                                                       # mất khớp giữa chừng: vẫn đo được qua quãng trống
    assert abs(drop_speed_px(kp, c, t) - 100) < 1
    assert drop_speed_px(kp, c * 0, t) is None


def person(top, hip, ankle, x=100.0):
    kp, c = np.zeros((17, 2), np.float32), np.ones(17, np.float32)
    kp[:, 0] = x
    kp[:5, 1], kp[5:11, 1], kp[11:13, 1], kp[13:15, 1], kp[15:, 1] = top - 30, top, hip, (hip + ankle) / 2, ankle
    return kp, c


def replaced(kp, c, box, born=1.0):
    clf = SimpleNamespace(window=20, fps=10, stride=3)
    p = FallPipeline(clf, None, EventEngine(CFG))
    old = np.array([50, 200, 150, 400.0])
    for tid, t0, n, b, (k, w) in ((1, 0.0, 11, old, person(250, 350, 380)), (2, born, 11, np.array(box, float), (kp, c))):
        for i in range(n):
            p._push(tid, k, w, t0 + i * 0.1)
        q = p.buffers[tid]
        q.first_t, q.first_box, q.last_t, q.last_box = t0, b, t0 + (n - 1) * 0.1, b
    return p._replaced(1, born + 1.1)


def test_same_person_standing_under_new_id():
    near = [60, 180, 150, 400]
    assert replaced(*person(100, 250, 400), near)
    assert not replaced(*person(330, 350, 370), near)                       # ID mới vẫn nằm/ngồi sàn
    assert not replaced(*person(100, 250, 400), [400, 50, 500, 400])        # người khác đứng chỗ khác
    assert not replaced(*person(100, 250, 400), near, born=4.0)             # người khác đến sau


def test_hip_ankle_needs_joints():
    k, c = person(100, 250, 400)
    assert hip_ankle(k, c) == (150.0, 150.0, 0.0)
    c[15:] = 0
    assert hip_ankle(k, c) is None
