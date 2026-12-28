"""Luồng xử lý một camera: đọc frame mới nhất → pipeline → vẽ → JPEG cho stream,
sự kiện → DB + thumbnail làm mờ mặt (+ clip nếu bật) + push WebSocket (+ Telegram tùy chọn)."""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from app.db import Database, now_iso
from app.pose_log import PoseLog
from app.recorder import Recorder
from src.common.draw import blur_faces, draw_pose, draw_track, text_scale
from src.inference.capture import VideoSource
from src.inference.pipeline import FallPipeline


@dataclass
class CameraStatus:
    camera_id: str
    source: str = ""
    running: bool = False
    state: str = "STOPPED"        # STOPPED | RUNNING | SYSTEM_ERROR | ENDED
    error: Optional[str] = None
    fps: float = 0.0
    pose_ms: float = 0.0
    cls_ms: float = 0.0
    e2e_ms: float = 0.0
    queue_ms: float = 0.0          # frame chờ từ lúc đọc tới lúc bắt đầu xử lý (mục 15.1.5)
    tracks: list = field(default_factory=list)
    frames: int = 0
    started_at: Optional[str] = None
    rotate: int = 0


class CameraWorker:
    def __init__(self, camera_id: str, pipeline_factory: Callable[[], FallPipeline], db: Database,
                 media_dir: Path, privacy: dict, alerts_cfg: dict, target_fps: float, max_width: int,
                 on_message: Callable[[dict], None]):
        self.camera_id = camera_id
        self.factory = pipeline_factory
        self.db = db
        self.media_dir = media_dir
        self.privacy = privacy
        self.alerts_cfg = alerts_cfg
        self.target_fps = target_fps
        self.max_width = max_width
        self.on_message = on_message
        self.status = CameraStatus(camera_id)
        self._jpeg: Optional[bytes] = None
        self._jpeg_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._src: Optional[VideoSource] = None
        self.pipeline: Optional[FallPipeline] = None
        self._ring: collections.deque = collections.deque()
        self.recorder = Recorder()
        self.pose_log = PoseLog(media_dir.parent / "pose_log", int(privacy.get("retention_days", 7))) \
            if privacy.get("log_pose") else None
        # PyTorch giữ một nhóm luồng cho MỖI luồng gọi nó → dùng chung một luồng suy luận khi đổi nguồn nhiều lần
        self._infer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")

    # ---------- điều khiển
    def start(self, source: str, loop: bool = True, rotate: int = 0) -> None:
        self.stop()
        self.status = CameraStatus(self.camera_id, source=str(source), rotate=int(rotate or 0) % 360)
        try:
            if self.pipeline is None:
                self.pipeline = self.factory()
            self.pipeline.reset()
            self._src = VideoSource(source, loop=loop, realtime=True, max_width=self.max_width,
                                    rotate=rotate)
            self._src.on_frame = lambda pkt: self.recorder.push(pkt.t, pkt.frame)
            self._src.start()
        except Exception as e:  # noqa: BLE001
            self._error(f"Không khởi động được nguồn: {e}")
            return
        if self.pose_log is not None:
            self.pose_log.open()
        self._stop.clear()
        self.status.running = True
        self.status.state = "RUNNING"
        self.status.started_at = now_iso()
        self.db.log(self.camera_id, "INFO", f"Bắt đầu nguồn {source}")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self.recorder.active:   # dừng nguồn → lưu clip đang ghi
            r = self.recorder.stop()
            if r and not r.get("empty"):
                self.db.log(self.camera_id, "INFO", f"Lưu clip thử nghiệm {r['stem']}")
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)
        if self.pose_log is not None:
            self.pose_log.close()
        if self._src:
            self._src.stop()
            self._src = None
        if self.status.running:
            self.db.log(self.camera_id, "INFO", "Dừng nguồn")
        self.status.running = False
        if self.status.state == "RUNNING":
            self.status.state = "STOPPED"

    def reload_pipeline(self) -> None:
        self.pipeline = None

    def set_rotate(self, rotate: int) -> None:
        """Đổi chiều xoay ngay khi đang chạy (không cần kết nối lại). Đặt lại pipeline vì tọa độ khớp đổi hệ."""
        rotate = int(rotate) % 360
        if self._src is not None:
            self._src.rotate = rotate
        if self.pipeline is not None:
            self.pipeline.reset()
        self.status.rotate = rotate
        self.db.log(self.camera_id, "INFO", f"Xoay khung hình {rotate}°")

    def latest_frame(self) -> Optional[np.ndarray]:
        """Frame gốc mới nhất (đã xoay theo cấu hình hiện tại), dùng cho xem trước khi đang chạy."""
        if self._src is None:
            return None
        pkt = self._src.read_latest(-1, timeout=1.0)
        return None if pkt is None else pkt.frame

    def latest_jpeg(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._jpeg

    def _error(self, msg: str) -> None:
        self.status.state = "SYSTEM_ERROR"
        self.status.error = msg
        self.db.log(self.camera_id, "ERROR", msg)
        self.on_message({"type": "system", "camera_id": self.camera_id, "state": "SYSTEM_ERROR",
                         "message": msg, "at": now_iso()})
        self._placeholder(msg)

    def _placeholder(self, msg: str) -> None:
        img = np.full((360, 640, 3), 40, np.uint8)
        cv2.putText(img, "SYSTEM_ERROR", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 230), 2)
        cv2.putText(img, msg[:60], (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        with self._jpeg_lock:
            self._jpeg = cv2.imencode(".jpg", img)[1].tobytes()

    # ---------- vòng lặp
    def _run(self) -> None:
        last_idx = -1
        period = 1.0 / self.target_fps
        last_proc = -1e9
        proc_times: collections.deque = collections.deque(maxlen=30)
        last_status = 0.0
        clip_s = float(self.privacy.get("clip_seconds", 6))
        while not self._stop.is_set():
            pkt = self._src.read_latest(last_idx, timeout=2.0)
            if pkt is None:
                if self._src.ended:
                    if self.recorder.active:   # hết video → lưu clip đang ghi
                        r = self.recorder.stop()
                        if r and not r.get("empty"):
                            self.db.log(self.camera_id, "INFO", f"Lưu clip thử nghiệm {r['stem']} (hết video)")
                    self.status.state = "ENDED"
                    self.status.running = False
                    self.on_message({"type": "system", "camera_id": self.camera_id, "state": "ENDED",
                                     "message": "Hết video", "at": now_iso()})
                    break
                if self.status.state != "SYSTEM_ERROR":
                    self._error(self._src.error or "Không nhận được frame (camera bị che/ngắt?)")
                continue
            if self.status.state == "SYSTEM_ERROR":
                self.status.state, self.status.error = "RUNNING", None
                self.db.log(self.camera_id, "INFO", "Nguồn video hoạt động lại")
                self.on_message({"type": "system", "camera_id": self.camera_id, "state": "RUNNING",
                                 "message": "Đã khôi phục", "at": now_iso()})
            last_idx = pkt.index
            # giới hạn tần số xử lý ~ target_fps (theo timestamp của frame)
            if pkt.t - last_proc < period * 0.8:
                continue
            last_proc = pkt.t
            queue_ms = (time.monotonic() - pkt.t_capture) * 1000
            try:
                res = self._infer.submit(self.pipeline.process, pkt.frame, pkt.t).result()
            except Exception as e:  # noqa: BLE001
                self._error(f"Lỗi suy luận: {e}")
                time.sleep(0.5)
                continue
            if self.pose_log is not None:
                self.pose_log.write(res)
            vis = pkt.frame.copy()
            for tv in res.tracks:
                draw_pose(vis, tv.kp, tv.kp_conf)
                draw_track(vis, tv.box, tv.track_id, tv.state, tv.p)
            e2e = (time.monotonic() - pkt.t_capture) * 1000
            proc_times.append(time.monotonic())
            fps = (len(proc_times) - 1) / max(proc_times[-1] - proc_times[0], 1e-6) \
                if len(proc_times) > 1 else 0.0
            fs = text_scale(vis)
            cv2.putText(vis, f"{self.camera_id}  {fps:.1f} FPS  e2e {e2e:.0f} ms",
                        (8, int(8 + 26 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
            with self._jpeg_lock:
                self._jpeg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            if self.privacy.get("save_clip"):
                self._ring.append((pkt.t, pkt.frame))
                while self._ring and pkt.t - self._ring[0][0] > clip_s:
                    self._ring.popleft()
            s = self.status
            s.frames += 1
            s.fps = round(fps, 2)
            s.pose_ms, s.cls_ms, s.e2e_ms = round(res.pose_ms, 1), round(res.cls_ms, 2), round(e2e, 1)
            s.queue_ms = round(queue_ms, 1)
            s.tracks = [{"track_id": tv.track_id, "state": tv.state, "level": tv.level,
                         "p": None if tv.p is None else round(tv.p, 3), "samples": tv.samples}
                        for tv in res.tracks]
            for sp in res.suspects:
                self._handle_suspect(sp)
            for ev in res.events:
                self._handle_event(ev, pkt.frame, res)
            if time.monotonic() - last_status > 0.5:
                last_status = time.monotonic()
                self.on_message({"type": "status", **self.status_dict()})

    def status_dict(self) -> dict:
        return {**self.status.__dict__, "recording": self.recorder.status()}

    def _handle_suspect(self, sp) -> None:
        """Mục 16.1 SUSPECT: hiển thị vàng, chưa gửi tin nhắn, không âm thanh, không lưu ảnh/clip.
        Ghi một dòng mức SUSPECT (để rà soát ca suýt báo) — mỗi lần track vào SUSPECT."""
        self.recorder.mark("suspect", sp.t, sp.track_id, sp.p)
        eid = self.db.add_event(camera_id=self.camera_id, track_id=sp.track_id, detected_at=now_iso(),
                                risk_score=round(sp.p, 4), level="SUSPECT", status="AUTO",
                                notes="nghi ngã, chưa đủ điều kiện để báo")
        self.on_message({"type": "suspect", "id": eid, "camera_id": self.camera_id, "track_id": sp.track_id,
                         "p": round(sp.p, 3), "at": now_iso()})

    def _handle_event(self, ev, frame: np.ndarray, res) -> None:
        self.recorder.mark("alert", ev.t_alert, ev.track_id, ev.risk_score)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        img_path = clip_path = None
        self.media_dir.mkdir(parents=True, exist_ok=True)
        if self.privacy.get("save_thumbnail", True):
            img = frame
            if self.privacy.get("blur_faces", True):
                img = blur_faces(frame, [t.kp for t in res.tracks], [t.kp_conf for t in res.tracks])
            img = img.copy()
            box = next((tv.box for tv in res.tracks if tv.track_id == ev.track_id), None)
            if box is None and ev.track_id in self.pipeline.tracker.tracks:
                box = self.pipeline.tracker.tracks[ev.track_id].box  # bbox cuối cùng còn theo dõi
            if box is not None:
                draw_track(img, box, ev.track_id, "ALERT", ev.risk_score)
            h, w = img.shape[:2]
            img = cv2.resize(img, (480, int(h * 480 / w)))
            p = self.media_dir / f"{self.camera_id}_{stamp}.jpg"
            cv2.imwrite(str(p), img)
            img_path = p.name
        if self.privacy.get("save_clip") and self._ring:
            p = self.media_dir / f"{self.camera_id}_{stamp}.mp4"
            h, w = self._ring[0][1].shape[:2]
            wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), self.target_fps, (w, h))
            for _, f in self._ring:
                wr.write(f)
            wr.release()
            clip_path = p.name
        delay = ev.t_alert - ev.t_first_suspect
        now = dt.datetime.now()
        onset = (now - dt.timedelta(seconds=max(delay, 0) + 1.0)).isoformat(timespec="milliseconds")
        eid = self.db.add_event(camera_id=self.camera_id, track_id=ev.track_id, detected_at=now_iso(),
                                risk_score=round(ev.risk_score, 4), onset_estimated_at=onset,
                                level="ALERT", status="NEW", image_path=img_path, clip_path=clip_path)
        msg = {"type": "alert", "id": eid, "camera_id": self.camera_id, "track_id": ev.track_id,
               "risk_score": round(ev.risk_score, 3), "detected_at": now_iso(),
               "image": f"/api/events/{eid}/thumbnail" if img_path else None}
        self.on_message(msg)
        self._notify_external(msg)

    def _notify_external(self, msg: dict) -> None:
        tg = self.alerts_cfg.get("telegram", {})
        if not tg.get("enabled"):
            return
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat = os.environ.get(tg.get("chat_id_env", "TELEGRAM_CHAT_ID"))
        if not token or not chat:
            self.db.log(self.camera_id, "WARN", "Telegram bật nhưng thiếu token/chat_id")
            return

        def _send():  # gửi văn bản; KHÔNG đính kèm ảnh/video cá nhân
            import requests
            try:
                requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=10, data={
                    "chat_id": chat,
                    "text": f"[CẢNH BÁO TÉ NGÃ] {msg['camera_id']} • người #{msg['track_id']} • "
                            f"p={msg['risk_score']} • {msg['detected_at']} • sự kiện #{msg['id']}"})
            except Exception as e:  # noqa: BLE001
                self.db.log(self.camera_id, "WARN", f"Gửi Telegram lỗi: {e}")
        threading.Thread(target=_send, daemon=True).start()
