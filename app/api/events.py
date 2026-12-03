"""/api/events (lịch sử, lọc ngày/trạng thái/mức độ), /api/events/{id}/ack, thumbnail."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.deps import current_user
from app.db import now_iso
from app.state import state

router = APIRouter(prefix="/api")


@router.get("/events")
def events(page: int = 1, size: int = 20, date_from: str | None = None, date_to: str | None = None,
           status: str | None = None, level: str | None = None, u: dict = Depends(current_user)) -> dict:
    rows, total = state().db.list_events(page, min(size, 100), date_from, date_to, status, level)
    for r in rows:
        r["thumbnail"] = f"/api/events/{r['id']}/thumbnail" if r.get("image_path") else None
    return {"items": rows, "total": total, "page": page, "size": size}


class AckBody(BaseModel):
    notes: str = ""
    false_alarm: bool = False


@router.post("/events/{event_id}/ack")
def ack(event_id: int, body: AckBody, u: dict = Depends(current_user)) -> dict:
    st = state()
    ev = st.db.get_event(event_id)
    if ev is None:
        raise HTTPException(404, "Không có sự kiện")
    st.db.update_event(event_id, status="FALSE_ALARM" if body.false_alarm else "ACKNOWLEDGED",
                       acknowledged_at=now_iso(), acknowledged_by=u["username"], notes=body.notes)
    st.broadcast({"type": "ack", "id": event_id, "by": u["username"]})
    return st.db.get_event(event_id)


@router.get("/events/{event_id}/thumbnail")
def thumbnail(event_id: int, u: dict = Depends(current_user)) -> FileResponse:
    st = state()
    ev = st.db.get_event(event_id)
    if not ev or not ev.get("image_path"):
        raise HTTPException(404)
    p = (st.media / ev["image_path"]).resolve()
    if st.media.resolve() not in p.parents or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")
