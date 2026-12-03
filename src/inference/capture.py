"""Nguồn video: webcam / file MP4 / RTSP / HTTP MJPEG (DroidCam), đọc ở luồng riêng, chỉ giữ frame MỚI NHẤT.

Khi xử lý chậm hơn tốc độ camera, frame cũ bị bỏ (không dồn độ trễ) nhưng mỗi frame
giữ đúng timestamp của nó:
  * webcam/RTSP: thời điểm chụp (monotonic, giây)
  * file: thời gian trong video (CAP_PROP_POS_MSEC), phát theo nhịp thời gian thực
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Optional, Union

import cv2
import numpy as np


DROIDCAM_PORT = 4747
_NET_PREFIXES = ("rtsp://", "http://", "https://")
_HOST_RE = re.compile(r"^[A-Za-z0-9.\-]+$")
_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def resolve_source(source: Union[int, str]) -> Union[int, str]:
    """Chuẩn hóa chuỗi nguồn người dùng nhập.

    * "0", "1"…                  → chỉ số webcam (DroidCam Client trên Windows cũng tạo một webcam ảo)
    * "droidcam:192.168.1.5"     → http://192.168.1.5:4747/video  (app DroidCam trên điện thoại, cùng Wi-Fi)
    * "droidcam:192.168.1.5:4848"→ đổi cổng
    * rtsp:// http:// https:// hoặc đường dẫn tệp → giữ nguyên
    """
    if isinstance(source, int):
        return source
    s = str(source).strip()
    if s.isdigit():
        return int(s)
    low = s.lower()
    if low.startswith("droidcam:"):
        rest = s.split(":", 1)[1].lstrip("/")
        host, _, port = rest.partition(":")
        port = port or str(DROIDCAM_PORT)
        if not host or not _HOST_RE.match(host) or not port.isdigit():
            raise ValueError(f"Địa chỉ DroidCam không hợp lệ: {s} (ví dụ đúng: droidcam:192.168.1.5)")
        return f"http://{host}:{int(port)}/video"
    return s


@dataclass
class FramePacket:
    frame: np.ndarray
    t: float           # timestamp dùng cho mô hình (giây)
    t_capture: float   # monotonic lúc đọc (đo độ trễ end-to-end)
    index: int


class VideoSource:
    def __init__(self, source: Union[int, str], loop: bool = False, realtime: bool = True,
                 max_width: int = 960, reconnect_s: float = 2.0, rotate: int = 0):
        """rotate: xoay khung hình theo chiều kim đồng hồ 0 / 90 / 180 / 270 độ."""
        self.source = resolve_source(source)
        self.rotate = int(rotate or 0) % 360
        if self.rotate not in _ROTATIONS and self.rotate != 0:
            raise ValueError(f"rotate phải là 0, 90, 180 hoặc 270 (nhận {rotate})")
        self.is_file = isinstance(self.source, str) and not self.source.lower().startswith(_NET_PREFIXES)
        self.loop, self.realtime, self.max_width = loop, realtime, max_width
        self.reconnect_s = reconnect_s
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest: Optional[FramePacket] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        self.ended = False
        self.fps_src = 0.0
        self._idx = 0
        self.on_frame = None  # Optional[Callable[[FramePacket], None]]

    def _open(self) -> bool:
        if isinstance(self.source, str) and self.source.lower().startswith(_NET_PREFIXES):
            # mặc định OpenCV chờ ~30 s khi RTSP không tới được → giới hạn 5 s mở / 5 s đọc
            urls = [self.source]
            if self.source.endswith(f":{DROIDCAM_PORT}/video"):     # DroidCam bản cũ dùng /mjpegfeed
                urls.append(self.source[:-len("/video")] + "/mjpegfeed")
            for url in urls:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
                if cap.isOpened():
                    break
        else:
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            hint = ""
            if isinstance(self.source, str) and f":{DROIDCAM_PORT}/" in self.source:
                hint = (" — kiểm tra: điện thoại và máy tính cùng Wi-Fi, app DroidCam đang mở, đúng IP, "
                        "và không có client nào khác (DroidCam Client/trình duyệt) đang chiếm luồng")
            self.error = f"Không mở được nguồn video: {self.source}{hint}"
            return False
        self._cap = cap
        self.fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.error = None
        return True

    def start(self) -> "VideoSource":
        if not self._open():
            raise IOError(self.error)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _resize(self, img: np.ndarray) -> np.ndarray:
        if self.rotate:   # điện thoại dựng dọc nhưng luồng phát ngang (DroidCam) → xoay về đúng chiều
            img = cv2.rotate(img, _ROTATIONS[self.rotate])
        h, w = img.shape[:2]
        if self.max_width and w > self.max_width:
            s = self.max_width / w
            img = cv2.resize(img, (self.max_width, int(h * s)))
        return img

    def _run(self) -> None:
        t_start = time.monotonic()
        offset = 0.0  # cộng dồn khi lặp file
        last_t = 0.0
        n_in_pass = 0  # số frame trong lượt phát hiện tại
        while not self._stop.is_set():
            ok, img = self._cap.read() if self._cap is not None else (False, None)
            now = time.monotonic()
            if not ok:
                if self.is_file and self.loop and n_in_pass > 0:
                    offset = last_t + 1.0 / max(self.fps_src, 1)
                    # mở lại thay vì tua: một số backend trả POS_MSEC cũ sau khi set(POS_FRAMES, 0)
                    self._cap.release()
                    self._open()
                    n_in_pass = 0
                    t_start = time.monotonic() - offset
                    continue
                if self.is_file:
                    self.ended = True
                    break
                self.error = "Mất tín hiệu camera — đang kết nối lại"
                if self._cap is not None:
                    self._cap.release()
                time.sleep(self.reconnect_s)
                self._open()
                continue
            if self.is_file:
                # thời gian trong video theo chỉ số frame (CFR) — ổn định hơn POS_MSEC
                t = offset + n_in_pass / max(self.fps_src, 1)
                n_in_pass += 1
                if self.realtime:
                    wait = (t_start + t) - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
            else:
                t = now
            last_t = t
            self._idx += 1
            pkt = FramePacket(self._resize(img), t, time.monotonic(), self._idx)
            with self._lock:
                self._latest = pkt
            cb = self.on_frame
            if cb is not None:   # vd. ghi clip: nhận MỌI frame, kể cả frame mà vòng xử lý bỏ qua
                try:
                    cb(pkt)
                except Exception:  # noqa: BLE001 — lỗi ghi không được làm dừng camera
                    pass

    def read_latest(self, after_index: int = -1, timeout: float = 1.0) -> Optional[FramePacket]:
        """Chờ frame mới hơn `after_index` (bỏ qua frame cũ)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._lock:
                p = self._latest
            if p is not None and p.index > after_index:
                return p
            if self.ended:
                return None
            time.sleep(0.003)
        return None

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
