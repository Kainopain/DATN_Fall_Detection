"""Ghi clip thử nghiệm (app/recorder.py) và augment rớt frame/thiếu sáng (degrade_sequence)."""
import json

import cv2
import numpy as np
import pytest

import app.recorder as R
from src.dataset.windows import degrade_sequence, sequence_windows
from src.features.sequence import PoseSequence


def test_recorder_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REC_DIR", tmp_path)
    rec = R.Recorder()
    with pytest.raises(ValueError):
        rec.start("khong_co", "", "0", 0, "cam0")
    s = rec.start("nga_truoc", "thử", "0", 90, "cam0")
    assert s["recording"] and s["label"] == "FALL"
    with pytest.raises(RuntimeError):
        rec.start("cui_nhat", "", "0", 0, "cam0")
    t0 = 1000.0
    for i in range(20):
        f = np.full((48, 64, 3), i * 10, np.uint8)
        rec.push(t0 + i / 15, f)          # 15 FPS thật
        if i == 10:
            rec.mark("alert", t0 + i / 15, 1, 0.91)
    out = rec.stop()
    assert not rec.active and rec.stop() is None
    stem = out["stem"]
    assert out["n_frames"] == 20 and abs(out["duration_s"] - 19 / 15) < 1e-3
    assert out["alerts_live"] == [{"t": round(10 / 15, 3), "track_id": 1, "p": 0.91}]
    cap = cv2.VideoCapture(str(tmp_path / f"{stem}.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
    cap.release()
    times = (tmp_path / f"{stem}.times.csv").read_text(encoding="utf-8").splitlines()
    assert times[0] == "frame,t" and len(times) == 21
    meta = json.loads((tmp_path / f"{stem}.json").read_text(encoding="utf-8"))
    assert meta["label"] == "FALL" and meta["rotate"] == 90 and meta["consent"] is True
    assert [m["stem"] for m in R.list_recordings()] == [stem]
    assert not R.delete_recording("../x")
    assert R.delete_recording(stem) and not list(tmp_path.iterdir())


def test_recorder_empty_clip_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REC_DIR", tmp_path)
    rec = R.Recorder()
    rec.start("sinh_hoat", "", "0", 0, "cam0")
    assert rec.stop()["empty"] is True
    assert not list(tmp_path.iterdir())


def _seq(n=90, fps=30.0):
    rng = np.random.default_rng(0)
    kp = (rng.random((n, 17, 2)) * [200, 400] + [100, 50]).astype(np.float32)
    return PoseSequence("clip_x", kp, np.full((n, 17), 0.9, np.float32), np.arange(n) / fps, 640, 480)


def test_degrade_sequence_keeps_window_grid():
    s = _seq()
    d = degrade_sequence(s, 42)
    assert d.t[0] == s.t[0] and d.t[-1] == s.t[-1]          # giữ đầu/cuối → cùng lưới 10 FPS
    assert np.array_equal(d.kp, degrade_sequence(s, 42).kp, equal_nan=True)  # tái lập được
    X, *_ = sequence_windows(s, 10, 20, 3, 0.3, 3)
    Xd, *_ = sequence_windows(d, 10, 20, 3, 0.3, 3)
    assert Xd.shape == X.shape and not np.allclose(Xd, X)
    assert len(d.t) <= len(s.t) and d.conf.max() <= 0.9 + 1e-6
