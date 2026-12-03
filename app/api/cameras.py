"""/api/health, /api/cameras, /api/stream/{id}."""
from __future__ import annotations

import asyncio
import base64
import json
from typing import Optional

import cv2
import numpy as np

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.deps import admin_user, current_user
from app.db import now_iso
from app.state import VIDEO_DIRS, state
from src.common.config import ROOT, resolve
from src.inference.capture import VideoSource, resolve_source

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    st = state()
    md = st.model_dir
    model_cfg = {}
    if (md / "config.json").exists():
        c = json.loads((md / "config.json").read_text(encoding="utf-8"))
        model_cfg = {"model": c.get("model"), "feature_set": c.get("feature_set"),
                     "data": c.get("data"), "created": c.get("created"), "engine": c.get("engine")}
    return {"status": "ok", "time": now_iso(), "model_dir": str(md), "model_loaded": (md / "model.pt").exists(),
            "model": model_cfg, "pose_model": st.pose_cfg["weights"], "camera": st.camera.status_dict()}


def _videos() -> list[dict]:
    out = []
    for d in VIDEO_DIRS:
        if d.exists():
            for p in sorted(x for x in d.iterdir() if x.suffix.lower() in (".mp4", ".mkv", ".avi")):
                out.append({"name": p.name, "path": str(p.relative_to(ROOT)).replace("\\", "/")})
    return out


@router.get("/cameras")
def cameras(u: dict = Depends(current_user)) -> dict:
    st = state()
    return {"cameras": [st.camera.status_dict()], "videos": _videos(), "default_source": st.cfg.get("source", 0),
            "prefs": st.load_prefs()}


class CameraBody(BaseModel):
    action: str = "start"          # start | stop | rotate
    source: Optional[str] = None   # "0" webcam, đường dẫn mp4/mkv, rtsp://, http://, droidcam:<IP>
    loop: bool = True
    rotate: Optional[int] = None   # xoay 0/90/180/270 độ (None = theo configs/alerts.yaml)
    autoconnect: Optional[bool] = None   # ghi nhớ để tự kết nối khi mở app lần sau


def _check_rotate(rot: int) -> int:
    if int(rot) % 360 not in (0, 90, 180, 270):
        raise HTTPException(400, "rotate phải là 0, 90, 180 hoặc 270")
    return int(rot) % 360


def _resolve_input(src: str) -> str:
    try:
        src = str(resolve_source(src))      # droidcam:<IP> → http://<IP>:4747/video
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not src.isdigit() and "://" not in src:
        p = resolve(src)
        if not p.exists():
            raise HTTPException(400, f"Không thấy file {src}")
        src = str(p)
    return src


@router.post("/cameras")
def camera_control(body: CameraBody, u: dict = Depends(admin_user)) -> dict:
    st = state()
    if body.action == "stop":
        st.camera.stop()
    elif body.action == "rotate":
        if st.camera.recorder.active:
            raise HTTPException(409, "Đang ghi clip — dừng ghi rồi mới xoay (clip phải giữ một kích thước)")
        rot = _check_rotate(body.rotate or 0)
        st.camera.set_rotate(rot)
        st.save_prefs(rotate=rot)
    else:
        raw = body.source if body.source not in (None, "") else str(st.cfg.get("source", 0))
        src = _resolve_input(raw)
        rot = _check_rotate(body.rotate if body.rotate is not None else int(st.cfg.get("rotate", 0) or 0))
        st.camera.start(src, loop=body.loop, rotate=rot)
        if st.camera.status.running:   # chỉ ghi nhớ nguồn đã kết nối được
            extra = {"droid_ip": raw.split(":", 1)[1]} if raw.lower().startswith("droidcam:") else {}
            st.save_prefs(source=raw, rotate=rot, loop=body.loop, autoconnect=body.autoconnect, **extra)
    return st.camera.status_dict()


class ProbeBody(BaseModel):
    source: str


def _rot(img: np.ndarray, deg: int) -> np.ndarray:
    m = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, m[deg]) if deg in m else img


@router.post("/cameras/probe")
def camera_probe(body: ProbeBody, u: dict = Depends(admin_user)) -> dict:
    """Kiểm tra nguồn: lấy 1 frame, chạy pose ở 4 chiều xoay → gợi ý chiều đứng thẳng + ảnh xem trước (chưa xoay)."""
    st = state()
    src = _resolve_input(body.source)
    frame = None
    cur = st.camera.status
    if cur.running and str(cur.source) == src:
        # đang chạy đúng nguồn này: DroidCam chỉ cho 1 kết nối → lấy frame từ luồng hiện tại, bỏ xoay
        f = st.camera.latest_frame()
        if f is not None:
            frame = _rot(f, (360 - cur.rotate) % 360)
    if frame is None:
        vs = VideoSource(src, loop=False, realtime=False, max_width=960)
        if not vs._open():
            return {"ok": False, "error": vs.error}
        try:
            for _ in range(15):      # bỏ vài frame đầu (camera đang chỉnh sáng)
                ok, img = vs._cap.read()
                if ok:
                    frame = img
                    if vs.is_file:
                        break
        finally:
            vs._cap.release()
        if frame is None:
            return {"ok": False, "error": "Kết nối được nhưng không nhận được hình (camera đang bị chiếm hoặc bị che?)"}
        frame = vs._resize(frame)
    est = st.probe_pose()
    scores = {}
    for deg in (0, 90, 180, 270):
        dets = est(_rot(frame, deg))
        scores[deg] = round(max((float(d.kp_conf.mean()) * d.score for d in dets), default=0.0), 3)
    best = max(scores, key=scores.get)
    suggested = best if scores[best] >= 0.05 else None
    jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    h, w = frame.shape[:2]
    return {"ok": True, "source": src, "width": w, "height": h, "scores": scores, "suggested_rotate": suggested,
            "preview": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}


# ---------------------------------------------------------------- ghi clip thử nghiệm
class RecordBody(BaseModel):
    action: str = "start"            # start | stop
    scenario: Optional[str] = None
    note: str = ""
    consent: bool = False            # người trong hình đã đồng ý (mục 7.3)


@router.get("/recordings")
def recordings(u: dict = Depends(current_user)) -> dict:
    from app.recorder import SCENARIOS, list_recordings
    return {"scenarios": SCENARIOS, "recordings": list_recordings(),
            "current": state().camera.recorder.status()}


@router.post("/recordings")
def record_control(body: RecordBody, u: dict = Depends(admin_user)) -> dict:
    st = state()
    rec = st.camera.recorder
    if body.action == "stop":
        r = rec.stop()
        if r is None:
            raise HTTPException(409, "Không có clip nào đang ghi")
        if not r.get("empty"):
            st.db.log(st.camera.camera_id, "INFO", f"Lưu clip thử nghiệm {r['stem']} ({r['duration_s']} s)")
        return {"saved": r}
    if not body.consent:
        raise HTTPException(400, "Cần xác nhận người trong hình đã đồng ý được ghi hình")
    if not st.camera.status.running:
        raise HTTPException(409, "Camera chưa chạy — kết nối camera trước khi ghi")
    try:
        s = rec.start(body.scenario or "", body.note, st.camera.status.source, st.camera.status.rotate,
                      st.camera.camera_id)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))
    st.db.log(st.camera.camera_id, "INFO", f"Bắt đầu ghi clip {s['stem']}")
    return s


@router.get("/recordings/eval")
def record_eval(u: dict = Depends(current_user)) -> dict:
    p = ROOT / "reports" / "metrics" / "recordings_eval.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@router.delete("/recordings/{stem}")
def record_delete(stem: str, u: dict = Depends(admin_user)) -> dict:
    from app.recorder import delete_recording
    cur = state().camera.recorder.status()
    if cur.get("recording") and cur.get("stem") == stem:
        raise HTTPException(409, "Clip đang ghi")
    if not delete_recording(stem):
        raise HTTPException(404, "Không có clip này")
    return {"deleted": stem}


@router.get("/stream/{camera_id}")
async def stream(camera_id: str, request: Request) -> StreamingResponse:
    current_user(request)
    st = state()
    if camera_id != st.camera.camera_id:
        raise HTTPException(404, "Không có camera")

    async def gen():
        last = None
        while True:
            if await request.is_disconnected():
                break
            j = st.camera.latest_jpeg()
            if j is not None and j is not last:
                last = j
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            await asyncio.sleep(0.04)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/logs")
def logs(u: dict = Depends(current_user)) -> list[dict]:
    return state().db.recent_logs(50)
