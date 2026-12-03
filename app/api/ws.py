"""/ws/alerts — đẩy trạng thái camera, cảnh báo ALERT, SUSPECT, xác nhận, lỗi hệ thống."""
from __future__ import annotations

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.state import state

router = APIRouter()


@router.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket) -> None:
    st = state()
    if st.db.session_user(ws.cookies.get("session")) is None:
        await ws.close(code=4401)
        return
    await ws.accept()
    st.clients.add(ws)
    await ws.send_text(json.dumps({"type": "status", **st.camera.status_dict()}, default=str))
    try:
        while True:
            await ws.receive_text()  # giữ kết nối (ping từ client)
    except WebSocketDisconnect:
        pass
    finally:
        st.clients.discard(ws)
