"""Trạng thái dùng chung của ứng dụng: cấu hình, CSDL, camera worker, kết nối WebSocket."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import WebSocket

from app.camera import CameraWorker
from app.db import Database, default_password
from src.common.config import ROOT, load_yaml, resolve
from src.inference.pipeline import FallPipeline, default_model_dir

APP_DIR = Path(__file__).parent
STATIC = APP_DIR / "static"
TEMPLATES = APP_DIR / "templates"
VIDEO_DIRS = [ROOT / "data" / "interim" / "urfall" / "videos", ROOT / "data" / "app" / "videos",
              ROOT / "data" / "recordings"]   # clip tự quay (nút "Ghi clip") — phát lại được như video mẫu


class AppState:
    def __init__(self) -> None:
        self.cfg = load_yaml("alerts")
        self.pose_cfg = load_yaml("dataset")["pose"]
        model_dir = resolve(self.cfg["model_dir"])
        if not (model_dir / "model.pt").exists():
            d = default_model_dir()
            if d is not None:
                self.cfg["model_dir"] = str(d)
        self.db = Database(resolve(self.cfg["storage"]["db"]))
        self.media = resolve(self.cfg["storage"]["media_dir"])
        auth = self.cfg.get("auth", {})
        self.db.ensure_user("admin", "admin", default_password(auth, "admin"))
        self.db.ensure_user("viewer", "viewer", default_password(auth, "viewer"))
        self.clients: set[WebSocket] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.camera = CameraWorker(
            self.cfg.get("camera_id", "cam0"), self._make_pipeline, self.db, self.media,
            self.cfg.get("privacy", {}), self.cfg.get("alerts", {}), float(self.cfg.get("target_fps", 10)),
            int(self.cfg.get("max_width", 960)), self.broadcast)

        self.prefs_path = resolve(self.cfg["storage"]["db"]).parent / "camera_prefs.json"
        self._probe_pose = None

    # ---------- ghi nhớ nguồn camera gần nhất (để lần sau mở app tự kết nối lại)
    def load_prefs(self) -> dict:
        try:
            return json.loads(self.prefs_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def save_prefs(self, **kw) -> dict:
        p = {**self.load_prefs(), **{k: v for k, v in kw.items() if v is not None}}
        self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
        self.prefs_path.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
        return p

    def probe_pose(self):
        """YOLO Pose riêng cho 'Kiểm tra camera' — không dùng chung với luồng camera (không an toàn đa luồng)."""
        if self._probe_pose is None:
            from src.pose.estimator import PoseEstimator
            pc = self.pose_cfg
            self._probe_pose = PoseEstimator(pc["weights"], pc["imgsz"], pc["conf"], pc["device"])
        return self._probe_pose

    @property
    def model_dir(self) -> Path:
        return resolve(self.cfg["model_dir"])

    def _make_pipeline(self) -> FallPipeline:
        return FallPipeline.from_config(self.cfg, self.pose_cfg)

    def broadcast(self, msg: dict) -> None:
        """Gọi từ luồng camera → đẩy sang event loop của FastAPI."""
        if self.loop is None:
            return
        data = json.dumps(msg, default=str)
        for ws in list(self.clients):
            asyncio.run_coroutine_threadsafe(self._send(ws, data), self.loop)

    async def _send(self, ws: WebSocket, data: str) -> None:
        try:
            await ws.send_text(data)
        except Exception:  # noqa: BLE001
            self.clients.discard(ws)

    def purge(self) -> int:
        days = int(self.cfg.get("privacy", {}).get("retention_days", 7))
        old = self.db.purge_older_than(days)
        for ev in old:
            for k in ("image_path", "clip_path"):
                if ev.get(k):
                    (self.media / ev[k]).unlink(missing_ok=True)
        return len(old)


_S: Optional[AppState] = None


def state() -> AppState:
    global _S
    if _S is None:
        _S = AppState()
    return _S
