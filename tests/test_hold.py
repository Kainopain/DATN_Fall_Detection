"""Nằm yên mới báo (lying_hold_s) và luật mất khung xương (lost_drop_speed)."""
import numpy as np

from src.alerts.event_engine import EngineConfig, EventEngine, State, still_down


def engine(**kw):
    return EventEngine(EngineConfig(**{"threshold": 0.9, "confirm_k": 1, "lying_confirm_s": 3.0, "lying_hold_s": 1.5,
                                       "min_drop_speed": 1.25, "lost_drop_speed": 2.0, **kw}))


def feed(e, lying, speed=3.0, p=0.99, dt=0.3):
    return [ev for i, v in enumerate(lying) if (ev := e.update(1, i * dt, p, lying=v, drop_speed=speed))]


def test_brief_lean_does_not_alert():
    e = engine()
    assert feed(e, [True] + [False] * 6) == []


def test_staying_down_alerts_once_after_hold():
    ev = feed(engine(), [True] * 20)
    assert len(ev) == 1 and 1.5 <= ev[0].t_alert <= 1.9


def test_hold_survives_lost_pose():
    assert len(feed(engine(), [True] + [None] * 8)) == 1


def test_lost_pose_needs_measured_drop():
    assert feed(engine(), [None] * 15, speed=None) == []
    assert feed(engine(), [None] * 15, speed=1.5) == []
    assert len(feed(engine(), [None] * 15, speed=2.5)) == 1


def test_track_lost_during_hold_alerts():
    e = engine()
    feed(e, [True, True])
    assert e.holding(1) and e.lost(1, 1.0) is not None


def test_returns_to_normal_after_cancel():
    e = engine()
    feed(e, [True] + [False] * 5)
    e.update(1, 2.0, 0.1, lying=False, drop_speed=0.0)
    assert e.state_of(1) == State.NORMAL


def _pose(sh, hip):
    kp, c = np.zeros((5, 17, 2)), np.ones((5, 17))
    kp[:, [5, 6]], kp[:, [11, 12]] = sh, hip
    return kp, c


def test_still_down_uses_height_before_fall():
    cfg = EngineConfig(lying_angle=50, lying_shrink=0.5)
    assert still_down(*_pose((0, 0), (0, 100)), 100, cfg) is False
    assert still_down(*_pose((0, 60), (0, 100)), 100, cfg) is True      # ngã ra xa camera: thân ngắn lại
    assert still_down(*_pose((0, 95), (100, 100)), 100, cfg) is True    # nằm ngang
    kp, c = _pose((0, 0), (0, 100))
    assert still_down(kp, c * 0, 100, cfg) is None
