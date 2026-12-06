"""/api/settings — ngưỡng θ, k, cooldown, FPS mục tiêu, quyền riêng tư, preset điểm vận hành."""
from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.api.deps import admin_user, current_user
from app.state import state

router = APIRouter(prefix="/api")


class SettingsBody(BaseModel):
    threshold: Optional[float] = None
    confirm_k: Optional[int] = None
    cooldown_s: Optional[float] = None
    target_fps: Optional[float] = None
    save_clip: Optional[bool] = None
    blur_faces: Optional[bool] = None
    sound: Optional[bool] = None


@router.get("/settings")
def get_settings(u: dict = Depends(current_user)) -> dict:
    st = state()
    pipe = st.camera.pipeline
    presets = {}
    mc = st.model_dir / "config.json"
    model_cfg = json.loads(mc.read_text(encoding="utf-8")) if mc.exists() else {}
    # Camera chưa chạy: hiển thị đúng thứ tự ưu tiên của pipeline (alerts.yaml < ngưỡng của model < chỉnh tay)
    eng = pipe.engine.cfg.__dict__ if pipe else {**st.cfg.get("engine", {}), **model_cfg.get("engine", {}),
                                                 **st.cfg.get("engine_override", {})}
    if model_cfg:
        ops = model_cfg.get("operating_points") or {}
        presets = {k: {"threshold": v["threshold"], "confirm_k": v["confirm_k"], "mo_ta": v.get("mo_ta", "")}
                   for k, v in ops.items()}
    return {"engine": eng, "target_fps": st.camera.target_fps, "privacy": st.cfg.get("privacy", {}),
            "sound": st.cfg.get("alerts", {}).get("sound", True), "presets": presets}


@router.put("/settings")
def put_settings(body: SettingsBody, u: dict = Depends(admin_user)) -> dict:
    st = state()
    ov = st.cfg.setdefault("engine_override", {})
    for k in ("threshold", "confirm_k", "cooldown_s"):
        v = getattr(body, k)
        if v is not None:
            if k == "threshold" and not 0 < v < 1:
                raise HTTPException(400, "threshold phải trong (0,1)")
            ov[k] = v
            if st.camera.pipeline:
                setattr(st.camera.pipeline.engine.cfg, k, v)
    if body.target_fps:
        st.camera.target_fps = max(1.0, min(30.0, body.target_fps))
    pv = st.cfg.setdefault("privacy", {})
    for k in ("save_clip", "blur_faces"):
        v = getattr(body, k)
        if v is not None:
            pv[k] = v
    if body.sound is not None:
        st.cfg.setdefault("alerts", {})["sound"] = body.sound
    st.db.log(st.camera.camera_id, "INFO", f"{u['username']} cập nhật cấu hình: {body.model_dump(exclude_none=True)}")
    return get_settings(u)
