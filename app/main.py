"""Web demo FastAPI (mục 17) — cấu trúc app/{main.py, api, static, templates} (mục 18.1).

    python -m app.main                       # http://127.0.0.1:8000
    python -m app.main --source 0 --autostart
    python -m app.main --source data/interim/urfall/videos/fall-01.mkv --autostart

API (app/api/): /api/health, /api/cameras, /api/stream/{id}, /api/events, /api/events/{id}/ack,
/api/events/{id}/thumbnail, /api/settings, /api/evaluation, /api/evaluation/options,
/api/evaluation/run (F07), /api/logs, /ws/alerts
"""
from __future__ import annotations

import argparse
import asyncio
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api import ROUTERS
from app.state import STATIC, TEMPLATES, state
from src.common.config import load_yaml, resolve
from src.inference.capture import resolve_source


@asynccontextmanager
async def lifespan(app_: FastAPI):
    st = state()
    st.loop = asyncio.get_running_loop()
    n = st.purge()
    if n:
        st.db.log("system", "INFO", f"Xóa {n} sự kiện quá hạn lưu trữ")

    def _hourly():
        while True:
            time.sleep(3600)
            st.purge()
    threading.Thread(target=_hourly, daemon=True).start()
    if getattr(app_.state, "autostart", None) is not None:
        rot = getattr(app_.state, "rotate", None)
        st.camera.start(app_.state.autostart, loop=True,
                        rotate=rot if rot is not None else int(st.cfg.get("rotate", 0) or 0))
    else:
        # nguồn đã kết nối thành công lần trước + người dùng chọn "tự kết nối khi mở app"
        p = st.load_prefs()
        if p.get("autoconnect") and p.get("source") not in (None, ""):
            def _auto():
                try:
                    src = str(resolve_source(p["source"]))
                    if not src.isdigit() and "://" not in src:
                        src = str(resolve(src))
                    st.camera.start(src, loop=bool(p.get("loop", True)), rotate=int(p.get("rotate", 0) or 0))
                except Exception as e:  # noqa: BLE001
                    st.db.log("system", "WARN", f"Tự kết nối {p['source']} lỗi: {e}")
            threading.Thread(target=_auto, daemon=True).start()   # không chặn khởi động server
    yield
    st.camera.stop()


app = FastAPI(title="Fall Detection Demo", version="1.1", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
for r in ROUTERS:
    app.include_router(r)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    # gắn phiên bản theo thời điểm sửa tệp → trình duyệt không dùng app.js/style.css cũ trong cache
    html = (TEMPLATES / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "style.css"):
        v = int((STATIC / name).stat().st_mtime)
        html = html.replace(f"/static/{name}\"", f"/static/{name}?v={v}\"")
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


def _probe(host: str, port: int) -> str:
    """'free' = cổng trống, 'app' = chính app này đang chạy ở đó, 'busy' = chương trình khác chiếm."""
    import json
    import socket
    import urllib.request
    h = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        if s.connect_ex((h, port)) != 0:
            return "free"
    try:
        with urllib.request.urlopen(f"http://{h}:{port}/api/health", timeout=3) as r:
            return "app" if "model_loaded" in json.loads(r.read()) else "busy"
    except Exception:  # noqa: BLE001
        return "busy"


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--source", help="0 = webcam, đường dẫn video, rtsp://, http:// hoặc droidcam:<IP điện thoại>")
    ap.add_argument("--autostart", action="store_true")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270],
                    help="xoay khung hình theo chiều kim đồng hồ (điện thoại dựng dọc qua DroidCam: thường 90)")
    ap.add_argument("--open", action="store_true", help="tự mở trình duyệt khi server sẵn sàng")
    a = ap.parse_args()
    for port in range(a.port, a.port + 10):
        st = _probe(a.host, port)
        if st == "app":      # bấm đúp .bat lần hai → mở lại trang đang chạy thay vì báo lỗi trùng cổng
            url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{port}"
            print(f"Hệ thống đang chạy sẵn tại {url}")
            if a.open:
                import webbrowser
                webbrowser.open(url)
            return
        if st == "free":
            if port != a.port:
                print(f"Cổng {a.port} đang bị chương trình khác dùng, chuyển sang {port}")
            a.port = port
            break
    else:
        raise SystemExit(f"Các cổng {a.port}-{a.port + 9} đều bận. Chọn cổng khác bằng --port")
    app.state.rotate = a.rotate
    if a.open:
        def _open_browser():
            import urllib.request
            import webbrowser
            url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}"
            for _ in range(120):
                try:
                    urllib.request.urlopen(url + "/api/health", timeout=1)
                    webbrowser.open(url)
                    return
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
        threading.Thread(target=_open_browser, daemon=True).start()
    if a.autostart:
        src = a.source if a.source is not None else str(load_yaml("alerts").get("source", 0))
        src = str(resolve_source(src))          # droidcam:<IP> → http://<IP>:4747/video
        if not src.isdigit() and "://" not in src:
            src = str(resolve(src))
        app.state.autostart = src
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
