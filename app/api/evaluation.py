"""Trang Đánh giá (mục 17.2, F07): kết quả đã chạy + CHẠY ĐÁNH GIÁ OFFLINE trên tập test được chọn."""
from __future__ import annotations

import csv
import json
import threading
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.deps import current_user
from app.state import state
from src.common.config import ROOT
from src.evaluation import offline

router = APIRouter(prefix="/api")
_RUN_LOCK = threading.Lock()  # một lượt đánh giá tại một thời điểm (CPU)


@router.get("/evaluation")
def evaluation(u: dict = Depends(current_user)) -> dict:
    rep = ROOT / "reports"
    rows = []
    # Bản pose YOLO26 (reports/y26/, đang dùng) trước, bản keypoint YOLOv7 (FPS giả định 30) sau
    for path, pose in ((rep / "y26" / "experiments.csv", "YOLO26"), (rep / "experiments.csv", "YOLOv7")):
        if path.exists():
            with open(path, encoding="utf-8") as f:
                rows += [{"pose": pose, **r} for r in csv.DictReader(f)]
    figs = sorted(str(p.relative_to(rep / "figures")).replace("\\", "/")
                  for p in (rep / "figures").glob("*.png")) if (rep / "figures").exists() else []
    md = state().model_dir
    final = json.loads((md / "config.json").read_text(encoding="utf-8")).get("metrics") \
        if (md / "config.json").exists() else None
    failures = []
    fp = rep / "error_analysis.csv"
    if fp.exists():
        with open(fp, encoding="utf-8") as f:
            failures = list(csv.DictReader(f))
    return {"experiments": rows, "figures": figs, "final_model": final, "failures": failures}


@router.get("/evaluation/options")
def options(u: dict = Depends(current_user)) -> dict:
    return offline.available(state().model_dir)


class RunBody(BaseModel):
    dataset: str
    split: str = "test"
    preset: Optional[str] = None
    threshold: Optional[float] = None
    confirm_k: Optional[int] = None


@router.post("/evaluation/run")
def run(body: RunBody, u: dict = Depends(current_user)) -> dict:
    if body.dataset not in ("fallvision", "urfall") or body.split not in ("test", "val", "train", "all"):
        raise HTTPException(400, "dataset/split không hợp lệ")
    if not _RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Đang có một lượt đánh giá khác chạy")
    try:
        r = offline.run(body.dataset, body.split, body.threshold, body.confirm_k,
                        None if body.preset in (None, "", "mac_dinh") else body.preset,
                        str(state().model_dir))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    finally:
        _RUN_LOCK.release()
    state().db.log("system", "INFO", f"{u['username']} chạy đánh giá offline {body.dataset}/{body.split}")
    return r


@router.get("/figures/{name:path}")
def figure(name: str, u: dict = Depends(current_user)) -> FileResponse:
    base = (ROOT / "reports" / "figures").resolve()
    p = (base / name).resolve()
    if base not in p.parents or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)
