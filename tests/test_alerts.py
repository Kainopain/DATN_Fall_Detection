"""Máy trạng thái: xác nhận k lượt, cooldown, UNKNOWN, tách theo track; DB sự kiện."""
from src.alerts.event_engine import EngineConfig, EventEngine, State, run_engine


def cfg(**kw):
    return EngineConfig(**{"threshold": 0.75, "confirm_k": 3, "cooldown_s": 10, "reset_threshold": 0.5, **kw})


def test_requires_k_consecutive():
    e = EventEngine(cfg())
    assert e.update(1, 0.0, 0.9) is None and e.state_of(1) == State.SUSPECT
    assert e.update(1, 0.3, 0.9) is None
    ev = e.update(1, 0.6, 0.95)
    assert ev is not None and ev.t_alert == 0.6 and ev.t_first_suspect == 0.0 and ev.risk_score == 0.95


def test_dip_resets_streak():
    e = EventEngine(cfg())
    e.update(1, 0.0, 0.9)
    e.update(1, 0.3, 0.9)
    e.update(1, 0.6, 0.2)
    assert e.state_of(1) == State.NORMAL
    assert e.update(1, 0.9, 0.9) is None


def test_cooldown_prevents_duplicates_and_rearms():
    evs = run_engine([i * 0.3 for i in range(100)], [0.9] * 100, cfg=cfg())
    assert len(evs) == 1                            # p cao liên tục → chỉ 1 cảnh báo
    probs = [0.9] * 5 + [0.1] * 40 + [0.9] * 5      # bình thường lại sau cooldown → cho phép sự kiện mới
    evs = run_engine([i * 0.3 for i in range(len(probs))], probs, cfg=cfg())
    assert len(evs) == 2


def test_no_rearm_while_still_high_after_cooldown():
    probs = [0.9] * 60   # 18s p cao liên tục: sau cooldown vẫn cao → không được báo lại
    assert len(run_engine([i * 0.3 for i in range(60)], probs, cfg=cfg())) == 1


def test_unknown_does_not_count():
    e = EventEngine(cfg())
    e.update(1, 0.0, 0.9)
    e.update(1, 0.3, 0.9)
    assert e.update(1, 0.6, None, unknown=True) is None
    assert e.update(1, 0.9, 0.9, unknown=True) is None
    assert e.state_of(1) == State.SUSPECT
    assert e.update(1, 1.2, 0.9) is not None


def test_tracks_independent():
    e = EventEngine(cfg(confirm_k=2))
    e.update(1, 0.0, 0.9)
    e.update(2, 0.0, 0.1)
    assert e.update(1, 0.3, 0.9) is not None
    assert e.state_of(2) == State.NORMAL


def test_confirm_gate_waits_then_alerts():
    e = EventEngine(cfg(confirm_k=1, confirm_s=1.0))
    assert e.update(1, 0.0, 0.9, upright=True) is None       # lượt kích hoạt: không xét đứng thẳng
    assert e.state_of(1) == State.SUSPECT and e.pending(1)
    assert e.update(1, 0.3, 0.2, upright=False) is None      # p tụt không hủy
    assert e.update(1, 0.6, None, unknown=True) is None      # mất pose không hủy
    ev = e.update(1, 1.0, 0.8, upright=False)
    assert ev is not None and ev.t_alert == 1.0 and ev.t_first_suspect == 0.0 and ev.risk_score == 0.9


def test_confirm_gate_cancels_when_standing_up():
    e = EventEngine(cfg(confirm_k=1, confirm_s=1.5))
    e.update(1, 0.0, 0.9)
    assert e.update(1, 0.3, 0.9, upright=True) is None
    assert e.state_of(1) == State.NORMAL and not e.pending(1)
    assert e.update(1, 2.0, 0.1, upright=False) is None     # đã hủy → không báo muộn


def test_confirm_gate_off_is_unchanged_and_flush():
    probs = [0.1, 0.9, 0.9, 0.95, 0.2, 0.1]
    times = [i * 0.3 for i in range(len(probs))]
    up = [True] * len(probs)
    a = run_engine(times, probs, cfg=cfg())
    b = run_engine(times, probs, cfg=cfg(), upright=up)      # confirm_s = 0 → bỏ qua upright
    assert [x.t_alert for x in a] == [x.t_alert for x in b] and [round(x.t_alert, 2) for x in a] == [0.9]
    # clip hết khi đang chờ → ALERT ở mẫu cuối
    c = run_engine(times, probs, cfg=cfg(confirm_k=1, confirm_s=5.0), upright=[False] * len(probs))
    assert [round(x.t_alert, 2) for x in c] == [1.5]


def test_is_upright():
    import numpy as np
    from src.alerts.event_engine import is_upright
    from src.features.window import FEATURE_NAMES as F
    x = np.zeros((2, 20, 62), np.float32)
    x[..., F.index("frame_valid")] = 1
    x[0, :, F.index("trunk_cos")], x[0, :, F.index("bbox_h")] = 1.0, 3.2           # đứng
    x[1, :, F.index("trunk_sin")], x[1, :, F.index("bbox_h")] = 1.0, 1.0           # nằm ngang
    assert is_upright(x, EngineConfig()).tolist() == [True, False]
    x[0, -3:, F.index("frame_valid")] = 0                                          # không frame hợp lệ
    assert not is_upright(x[0], EngineConfig())


def test_db_events_and_auth(tmp_path):
    from app.db import Database
    db = Database(tmp_path / "t.db")
    eid = db.add_event(camera_id="cam0", track_id=1, detected_at="2020-01-01T10:00:00", risk_score=0.9)
    rows, total = db.list_events()
    assert total == 1 and rows[0]["status"] == "NEW"
    db.update_event(eid, status="ACKNOWLEDGED", acknowledged_by="admin")
    assert db.get_event(eid)["acknowledged_by"] == "admin"
    db.ensure_user("admin", "admin", "secret123")
    assert db.check_login("admin", "wrong") is None
    tok = db.check_login("admin", "secret123")
    assert db.session_user(tok)["role"] == "admin"
    assert len(db.purge_older_than(1)) == 1  # sự kiện cũ bị xóa theo thời hạn lưu
