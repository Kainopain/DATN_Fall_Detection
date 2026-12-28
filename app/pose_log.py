"""Nhật ký khung xương: mỗi lần chạy camera ghi một tệp JSONL (tọa độ khớp, trạng thái, cảnh báo), KHÔNG có hình ảnh.

Dùng để phát lại đúng những gì hệ thống đã thấy khi báo nhầm hoặc bỏ sót: python scripts/replay_pose_log.py
"""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
from pathlib import Path

import numpy as np


class PoseLog:
    def __init__(self, folder: Path, retention_days: int = 7):
        self.folder, self.days = Path(folder), retention_days
        self._f = None
        self._lock = threading.Lock()

    def open(self) -> None:
        self.close()
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            for p in self.folder.glob("pose_*.jsonl"):      # quá hạn lưu → xóa
                if self.days > 0 and time.time() - p.stat().st_mtime > self.days * 86400:
                    p.unlink(missing_ok=True)
            self._f = open(self.folder / f"pose_{dt.datetime.now():%Y%m%d_%H%M%S}.jsonl", "w", encoding="utf-8",
                           buffering=1)     # ghi ngay từng dòng: tắt đột ngột vẫn còn dữ liệu
        except OSError:
            self._f = None      # không ghi được nhật ký thì camera vẫn chạy

    def write(self, res) -> None:
        with self._lock:
            if self._f is None:
                return
            row = {"t": round(res.t, 3), "at": dt.datetime.now().isoformat(timespec="milliseconds"),
                   "tracks": [{"id": v.track_id, "state": v.state, "p": None if v.p is None else round(v.p, 3),
                               "box": np.round(v.box, 1).tolist(),
                               "kp": np.round(np.nan_to_num(v.kp), 1).tolist(),
                               "conf": np.round(v.kp_conf, 2).tolist()} for v in res.tracks],
                   "alerts": [e.track_id for e in res.events]}
            try:
                self._f.write(json.dumps(row) + "\n")
            except OSError:
                self._f = None

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None
