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


# ---------- xác nhận tư thế nằm (lying_confirm_s) + lọc vật đứng yên
def _lying_engine():
    from src.alerts.event_engine import EngineConfig, EventEngine
    return EventEngine(EngineConfig(threshold=0.9, confirm_k=1, lying_confirm_s=3.0))


def _feed(eng, seq):
    """seq: [(p, lying)] mỗi 0,3 s → thời điểm báo."""
    return [round(i * 0.3, 1) for i, (p, ly) in enumerate(seq) if eng.update(1, i * 0.3, p, p is None, None, ly)]


def test_sitting_upright_never_alerts_but_lying_alerts_at_once():
    assert _feed(_lying_engine(), [(0.99, False)] * 40) == []
    assert _feed(_lying_engine(), [(0.1, False), (0.99, True)]) == [0.3]
    assert _feed(_lying_engine(), [(0.99, False), (0.99, False), (0.5, True)]) == [0.6]


def test_pose_lost_after_trigger_still_alerts():
    assert _feed(_lying_engine(), [(0.99, None)] + [(None, None)] * 11) != []
    e = _lying_engine()
    e.update(1, 0.0, 0.99, False, None, None)
    assert e.lost(1, 2.0) is not None          # biến mất khỏi khung khi đang chờ
    e = _lying_engine()
    e.update(1, 0.0, 0.99, False, None, False)
    assert e.lost(1, 2.0) is None              # đang ngồi thẳng rồi đi khỏi khung


def test_slow_lying_waits_and_fast_drop_alerts():
    from src.alerts.event_engine import EngineConfig, EventEngine

    def run(seq, slow_s=30.0):
        """seq: [(số lượt, p, lying, tốc độ)]"""
        e = EventEngine(EngineConfig(threshold=0.9, confirm_k=1, lying_confirm_s=3.0, min_drop_speed=1.25,
                                     slow_lying_s=slow_s))
        i, out = 0, []
        for n, p, ly, v in seq:
            for _ in range(n):
                if e.update(1, i * 0.3, p, False, None, ly, v):
                    out.append(round(i * 0.3, 1))
                i += 1
        return out

    sit = (20, 0.99, False, 0.1)
    assert run([sit, (1, 0.99, True, 2.5)]) == [6.0]                               # ngồi rồi ngã ngửa → báo ngay
    assert run([sit, (50, 0.99, True, 0.6), (20, 0.99, False, 0.1)]) == []         # nằm từ từ 15 s rồi dậy
    assert len(run([sit, (120, 0.99, True, 0.6)])) == 1                            # nằm từ từ quá 30 s
    assert run([sit, (120, 0.99, True, 0.6)], slow_s=0) == []
    # p luôn cao vì ngồi sàn: sau cảnh báo đầu vẫn phải bắt được cú ngã thứ hai
    assert len(run([(1, 0.99, True, 3.0), (60, 0.99, False, 0.1), (1, 0.99, True, 3.0)])) == 2


def test_posture_sees_fall_away_from_camera():
    import numpy as np
    from src.alerts.event_engine import EngineConfig, posture
    from src.features.window import window_features

    def seq(drop_s, end, fps=10):
        """Ngồi thẳng rồi vai hạ dần; end = chiều cao thân còn lại trong ảnh (1 = vẫn ngồi thẳng)."""
        kp = np.zeros((20, 17, 2), np.float32)
        for i in range(20):
            h = 100 * (1 - (1 - end) * np.clip((i / fps - 0.5) / drop_s, 0, 1))
            for j in range(17):
                kp[i, j] = (300 + 10 * (j % 2), 300 - h if j < 11 else 300 + 5 * (j - 11))
        t = np.arange(20) / fps
        return posture(window_features(kp, np.ones((20, 17)), t).x, t, EngineConfig())

    for fps in (10, 6):                                # máy chạy pin chậm lại vẫn phải cho cùng kết luận
        assert seq(0.3, 1.0, fps)[0] is False          # ngồi yên
        lying, speed = seq(0.3, 0.2, fps)              # ngã ngửa ra xa camera
        assert lying is True and speed > 2.0
        lying, speed = seq(0.8, 0.3, fps)              # ngồi xổm, chồm tới trước
        assert lying is False and speed < 1.25


def test_static_object_is_not_a_moving_person():
    import numpy as np
    from src.pose.estimator import PoseDetection
    from src.pose.tracker import IoUTracker

    def run(boxes, score=0.9):
        trk = IoUTracker(new_conf=0.5)
        for i, b in enumerate(boxes):
            d = PoseDetection(np.array(b, np.float32), score, np.zeros((17, 2)), np.zeros(17))
            for tid, _ in trk.update([d], i * 0.1)[0]:
                trk.tracks[tid].note_motion(0.25, score)
        return [t.moved for t in trk.tracks.values()]

    rng = np.random.default_rng(0)
    assert run([np.array([300, 100, 360, 300]) + rng.normal(0, 4, 4) for _ in range(300)]) == [False]  # áo treo
    assert run([[100 + 5 * i, 100, 160 + 5 * i, 300] for i in range(30)]) == [True]                    # người đi
    assert run([[100, 100 + 6 * i, 160, 300] for i in range(25)]) == [True]                            # ngã tại chỗ
    from src.pose.tracker import Track
    assert Track(1, None, 0.0, scores=[0.8] * 5).is_person(0.6)          # đứng yên nhưng chắc chắn là người
    assert not Track(1, None, 0.0, scores=[0.45] * 5).is_person(0.6)
    assert run([[300, 100, 360, 300]] * 20, score=0.4) == []                                           # tin cậy thấp
