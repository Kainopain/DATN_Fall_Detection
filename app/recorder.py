"""Ghi clip thử nghiệm từ camera đang chạy (mục 19 "demo với cảnh fall và non-fall", mục 3.2 "báo động giả/giờ").

Mỗi lượt ghi tạo 3 tệp trong data/recordings/:
    <stem>.mp4         khung hình GỐC (đã xoay, chưa vẽ skeleton) — dùng để đánh giá lại offline
    <stem>.times.csv   frame,t — timestamp thật từng frame (camera có thể rớt FPS)
    <stem>.json        kịch bản, nhãn (FALL / ADL / NORMAL), thời lượng, cảnh báo trực tiếp lúc ghi
Đánh giá: python scripts/eval_recordings.py

Video có hình người là dữ liệu riêng tư (mục 7.3, 16.3): chỉ ghi khi người trong hình đồng ý,
lưu cục bộ, không tải lên kho công khai.
"""
from __future__ import annotations

import datetime as dt
import json
import queue
import re
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.common.config import ROOT

REC_DIR = ROOT / "data" / "recordings"

# Kịch bản quay (docs/kich_ban_quay.md). label: FALL = có đúng 1 cú ngã; ADL = động tác dễ nhầm, không ngã;
# NORMAL = sinh hoạt bình thường kéo dài (đo báo động giả/giờ).
SCENARIOS = [
    {"id": "nga_truoc", "label": "FALL", "name": "Ngã về phía trước (lên nệm)"},
    {"id": "nga_ngua", "label": "FALL", "name": "Ngã ngửa ra sau (lên nệm)"},
    {"id": "nga_nghieng", "label": "FALL", "name": "Ngã nghiêng sang bên"},
    {"id": "nga_tu_ghe", "label": "FALL", "name": "Ngã khi đứng dậy / ngồi xuống ghế"},
    {"id": "truot_chan", "label": "FALL", "name": "Trượt chân khi đang đi"},
    {"id": "sup_xuong", "label": "FALL", "name": "Sụp xuống từ từ (mô phỏng ngất)"},
    {"id": "ngoi_phich", "label": "ADL", "name": "Ngồi phịch xuống ghế / sofa"},
    {"id": "nam_giuong", "label": "ADL", "name": "Chủ động nằm xuống giường / nệm"},
    {"id": "nam_san", "label": "ADL", "name": "Chủ động nằm xuống sàn"},
    {"id": "cui_nhat", "label": "ADL", "name": "Cúi nhặt đồ dưới sàn"},
    {"id": "buoc_giay", "label": "ADL", "name": "Ngồi xổm / buộc dây giày"},
    {"id": "tap_the_duc", "label": "ADL", "name": "Tập thể dục (gập bụng, chống đẩy)"},
    {"id": "quy", "label": "ADL", "name": "Quỳ xuống rồi đứng lên"},
    {"id": "sinh_hoat", "label": "NORMAL", "name": "Sinh hoạt bình thường (dài 10–30 phút)"},
]
_SC = {s["id"]: s for s in SCENARIOS}
MAX_SECONDS = 45 * 60


def list_recordings() -> list[dict]:
    out = []
    if not REC_DIR.exists():
        return out
    for j in sorted(REC_DIR.glob("*.json"), reverse=True):
        try:
            m = json.loads(j.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        m["stem"] = j.stem
        m["has_video"] = (REC_DIR / f"{j.stem}.mp4").exists()
        out.append(m)
    return out


def delete_recording(stem: str) -> bool:
    if not re.fullmatch(r"[\w\-]+", stem):
        return False
    hit = False
    for suf in (".mp4", ".times.csv", ".json"):
        p = REC_DIR / f"{stem}{suf}"
        if p.exists():
            p.unlink()
            hit = True
    return hit


class Recorder:
    """Ghi frame gốc ở luồng riêng (hàng đợi giới hạn: quá tải thì bỏ frame, ghi số frame bị bỏ)."""

    def __init__(self) -> None:
        self.meta: Optional[dict] = None
        self._q: queue.Queue = queue.Queue(maxsize=120)
        self._thread: Optional[threading.Thread] = None
        self._t0: Optional[float] = None
        self._lock = threading.Lock()
        self.dropped = 0

    @property
    def active(self) -> bool:
        return self.meta is not None

    def start(self, scenario: str, note: str, source: str, rotate: int, camera_id: str) -> dict:
        if self.active:
            raise RuntimeError("Đang ghi một clip khác")
        sc = _SC.get(scenario)
        if sc is None:
            raise ValueError(f"Kịch bản không hợp lệ: {scenario}")
        REC_DIR.mkdir(parents=True, exist_ok=True)
        stem = dt.datetime.now().strftime("%Y%m%d_%H%M%S_") + sc["id"]
        self.meta = {"stem": stem, "scenario": sc["id"], "scenario_name": sc["name"], "label": sc["label"],
                     "note": note[:300], "camera_id": camera_id, "source": source, "rotate": rotate,
                     "started_at": dt.datetime.now().isoformat(timespec="seconds"), "consent": True,
                     "alerts_live": [], "suspects_live": []}
        self._t0 = None
        self.dropped = 0
        self._q = queue.Queue(maxsize=120)
        self._thread = threading.Thread(target=self._writer, args=(stem,), daemon=True)
        self._thread.start()
        return self.status()

    def push(self, t: float, frame: np.ndarray) -> None:
        """Gọi cho MỌI frame camera nhận được (trước bước giới hạn tần số xử lý)."""
        if not self.active:
            return
        if self._t0 is None:
            self._t0 = t
        if t - self._t0 > MAX_SECONDS:
            self.stop()
            return
        try:
            self._q.put_nowait((t - self._t0, frame))
        except queue.Full:
            self.dropped += 1

    def mark(self, kind: str, t: float, track_id: int, p: float) -> None:
        """Ghi cảnh báo trực tiếp (kết quả realtime lúc quay) theo giây kể từ đầu clip."""
        with self._lock:
            if self.active and self._t0 is not None:
                key = "alerts_live" if kind == "alert" else "suspects_live"
                self.meta[key].append({"t": round(t - self._t0, 3), "track_id": track_id, "p": round(p, 3)})

    def status(self) -> dict:
        if not self.active:
            return {"recording": False}
        m = self.meta
        return {"recording": True, "stem": m["stem"], "scenario": m["scenario"], "scenario_name": m["scenario_name"],
                "label": m["label"], "frames": m.get("_frames", 0),
                "seconds": round(m.get("_last_t", 0.0), 1), "dropped": self.dropped}

    def stop(self) -> Optional[dict]:
        with self._lock:
            if not self.active:
                return None
            m = self.meta
        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=30)
        m["n_frames"] = m.pop("_frames", 0)
        m["duration_s"] = round(m.pop("_last_t", 0.0), 3)
        m["fps_est"] = round(m["n_frames"] / m["duration_s"], 2) if m["duration_s"] > 0 else 0
        m["dropped_frames"] = self.dropped
        m["ended_at"] = dt.datetime.now().isoformat(timespec="seconds")
        m.pop("_size", None)
        stem = m.pop("stem")
        if m["n_frames"] == 0:
            for suf in (".mp4", ".times.csv"):
                (REC_DIR / f"{stem}{suf}").unlink(missing_ok=True)
            with self._lock:
                self.meta = None
            return {"stem": stem, "empty": True}
        (REC_DIR / f"{stem}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        with self._lock:
            self.meta = None
        return {"stem": stem, **m}

    def _writer(self, stem: str) -> None:
        wr = None
        times = open(REC_DIR / f"{stem}.times.csv", "w", encoding="utf-8")
        times.write("frame,t\n")
        n = 0
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                t, frame = item
                if wr is None:
                    h, w = frame.shape[:2]
                    self.meta["_size"] = (w, h)
                    # FPS danh nghĩa 30; timestamp thật nằm trong .times.csv (đánh giá dùng tệp này)
                    wr = cv2.VideoWriter(str(REC_DIR / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                if (frame.shape[1], frame.shape[0]) != self.meta["_size"]:
                    frame = cv2.resize(frame, self.meta["_size"])  # đổi xoay giữa chừng → giữ kích thước
                wr.write(frame)
                times.write(f"{n},{t:.4f}\n")
                n += 1
                self.meta["_frames"] = n
                self.meta["_last_t"] = t
        finally:
            if wr is not None:
                wr.release()
            times.close()
