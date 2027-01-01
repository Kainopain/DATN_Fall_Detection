"""Chống đẩy không phải ngã (push_up)."""
import numpy as np

from src.alerts.event_engine import EngineConfig, EventEngine, propped_up

CFG = EngineConfig(threshold=0.99, confirm_k=1, lying_confirm_s=3.0, lying_hold_s=1.5, min_drop_speed=0.8, push_up=0.3)


def pose(sh, wrist=410.0, hip=340.0, ankle=384.0):
    sh = np.asarray(sh, float)
    kp, c = np.zeros((len(sh), 17, 2)), np.ones((len(sh), 17))
    kp[:, [5, 6], 1] = sh[:, None]
    kp[:, [9, 10], 1], kp[:, [11, 12], 1], kp[:, [15, 16], 1] = wrist, hip, ankle
    return kp, c


def test_push_up_is_detected():
    up = [300, 340, 395, 395, 350, 320, 317, 317]               # webcam 01/01/2027 12:35:08
    assert propped_up(*pose(up), 130, CFG)
    assert not propped_up(*pose(up), 130, EngineConfig())       # mặc định tắt
    assert not propped_up(*pose([395] * 8), 130, CFG)           # nằm bẹp
    assert not propped_up(*pose([317] * 8), 130, CFG)           # ngã sấp duỗi tay về phía camera, nằm yên
    assert not propped_up(*pose(up, wrist=320), 130, CFG)       # tay không chống sàn


def run(prop):
    e = EventEngine(CFG)
    return [ev.t_alert for i, v in enumerate(prop)
            if (ev := e.update(1, i * 0.3, 0.995, lying=True, drop_speed=3.0, prop=v))]


def test_push_up_delays_but_does_not_cancel():
    assert run([False, False, True] * 6) == []                  # đang chống đẩy
    assert len(run([False] * 8)) == 1                           # ngã rồi nằm yên
    late = run([False, False, True] + [False] * 8)              # chống tay gượng dậy rồi gục xuống: vẫn báo
    assert len(late) == 1 and late[0] >= 2.1
