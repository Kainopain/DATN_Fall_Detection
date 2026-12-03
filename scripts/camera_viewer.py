"""Xem luồng camera IP (iPhone qua RTSP), webcam hoặc file — ổn định, tự kết nối lại khi rớt mạng.

    python scripts/camera_viewer.py rtsp://<IP-iPhone>:<cổng>/<đường-dẫn>
    python scripts/camera_viewer.py droidcam:192.168.1.5  # điện thoại chạy app DroidCam (cùng Wi-Fi)
    python scripts/camera_viewer.py 0                     # webcam
    python scripts/camera_viewer.py rtsp://... --pose     # vẽ thêm skeleton YOLO để kiểm tra

Nhấn Q hoặc Esc để thoát. Cửa sổ hiển thị FPS nhận được, độ phân giải và trạng thái kết nối.
Dùng chung lớp VideoSource của hệ thống (luồng đọc riêng, chỉ giữ frame mới nhất, timeout 5 s, reconnect)
nên nếu xem ổn định ở đây thì app chính (python -m app.main --source rtsp://...) cũng nhận được.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.capture import VideoSource  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="rtsp://..., http://..., chỉ số webcam (0) hoặc đường dẫn video")
    ap.add_argument("--pose", action="store_true", help="chạy YOLO Pose và vẽ skeleton")
    ap.add_argument("--width", type=int, default=960, help="thu nhỏ khung hình về độ rộng này")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="xoay khung hình theo chiều kim đồng hồ (điện thoại dựng dọc: 90)")
    a = ap.parse_args()

    src = VideoSource(a.source, loop=False, realtime=True, max_width=a.width, rotate=a.rotate)
    try:
        src.start()
    except IOError as e:
        sys.exit(f"Không mở được nguồn: {e}\nKiểm tra: iPhone và máy tính cùng mạng Wi-Fi, app đang phát, "
                 f"đúng IP/cổng/đường dẫn, tường lửa Windows cho phép.")
    est = None
    if a.pose:
        from src.common.config import load_yaml
        from src.common.draw import draw_pose
        from src.pose.estimator import PoseEstimator
        pc = load_yaml("dataset")["pose"]
        est = PoseEstimator(pc["weights"], pc["imgsz"], pc["conf"], pc["device"])

    win = "Camera viewer (Q de thoat)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    stamps: deque = deque(maxlen=30)
    last_idx = -1
    print(f"Đang nhận: {a.source}")
    while True:
        pkt = src.read_latest(last_idx, timeout=1.0)
        if pkt is None:
            if src.ended:
                print("Hết video.")
                break
            img = np.full((360, 640, 3), 30, np.uint8)
            cv2.putText(img, "MAT TIN HIEU - dang ket noi lai...", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (80, 80, 255), 2)
            if src.error:
                cv2.putText(img, src.error[:70], (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            cv2.imshow(win, img)
        else:
            last_idx = pkt.index
            stamps.append(time.monotonic())
            fps = (len(stamps) - 1) / max(stamps[-1] - stamps[0], 1e-6) if len(stamps) > 1 else 0.0
            img = pkt.frame.copy()
            if est is not None:
                for d in est(img):
                    draw_pose(img, d.kp, d.kp_conf)
            h, w = img.shape[:2]
            cv2.putText(img, f"{fps:5.1f} FPS  {w}x{h}  OK", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, img)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    src.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
