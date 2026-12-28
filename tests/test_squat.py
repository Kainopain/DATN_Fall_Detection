"""Lọc ngồi xổm quay mặt vào camera (squat_knee) và nhật ký khung xương."""
import json
from types import SimpleNamespace

import numpy as np

from app.pose_log import PoseLog
from src.alerts.event_engine import EngineConfig, squatting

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
