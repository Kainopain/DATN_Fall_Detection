"""Chụp ảnh giao diện web app (Edge/Chrome headless qua DevTools Protocol) — dùng cho báo cáo/slide.

    python scripts/ui_screenshot.py --url http://127.0.0.1:8000 --tabs dashboard settings evaluation
→ reports/figures/ui/<tab>.png   (đăng nhập bằng tài khoản admin qua API trước)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


def login(base: str, user: str, pw: str) -> str:
    req = urllib.request.Request(base + "/api/login", data=json.dumps({"username": user, "password": pw}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.headers["set-cookie"].split(";")[0].split("=", 1)[1]


async def shoot(base: str, tabs: list[str], out: Path, user: str, pw: str, wait: float,
                js: str = "", js_wait: float = 10.0, height: int = 900) -> None:
    import websockets
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if exe is None:
        sys.exit("Không tìm thấy Edge/Chrome")
    token = login(base, user, pw)
    profile = tempfile.mkdtemp(prefix="ui_shot_")
    proc = subprocess.Popen([exe, "--headless=new", "--remote-debugging-port=9333", "--window-size=1400,900",
                             f"--user-data-dir={profile}", "about:blank"])
    try:
        pages = []
        for _ in range(60):
            try:
                with urllib.request.urlopen("http://127.0.0.1:9333/json") as r:
                    pages = [p for p in json.load(r) if p["type"] == "page"]
                if pages:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.3)
        async with websockets.connect(pages[0]["webSocketDebuggerUrl"], max_size=50_000_000) as ws:
            n = 0

            async def call(method, **params):
                nonlocal n
                n += 1
                await ws.send(json.dumps({"id": n, "method": method, "params": params}))
                while True:
                    m = json.loads(await ws.recv())
                    if m.get("id") == n:
                        return m.get("result", {})
            host = base.split("//")[1].split(":")[0]
            await call("Network.enable")
            await call("Network.setCookie", name="session", value=token, domain=host, path="/")
            await call("Network.disable")  # luồng MJPEG sinh rất nhiều sự kiện mạng
            await call("Emulation.setDeviceMetricsOverride", width=1400, height=height, deviceScaleFactor=1,
                       mobile=False)
            await call("Page.navigate", url=base + "/")
            await asyncio.sleep(wait)
            out.mkdir(parents=True, exist_ok=True)
            for tab in tabs:
                await call("Runtime.evaluate",
                           expression=f"document.querySelector('nav button[data-tab=\"{tab}\"]').click()")
                await asyncio.sleep(wait)
                if js and tab == tabs[-1]:
                    await call("Runtime.evaluate", expression=js)
                    await asyncio.sleep(js_wait)
                shot = await call("Page.captureScreenshot", format="png")
                (out / f"{tab}.png").write_bytes(base64.b64decode(shot["data"]))
                print("→", (out / f"{tab}.png").relative_to(ROOT))
    finally:
        proc.terminate()
        time.sleep(1)
        shutil.rmtree(profile, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--tabs", nargs="*", default=["dashboard", "history", "settings", "evaluation"])
    ap.add_argument("--out", default="reports/figures/ui")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin123")
    ap.add_argument("--wait", type=float, default=5.0)
    ap.add_argument("--js", default="", help="JS chạy sau khi mở tab cuối (vd. bấm nút chạy đánh giá)")
    ap.add_argument("--js-wait", type=float, default=10.0)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--name", default="", help="tên file cho tab cuối (mặc định = tên tab)")
    a = ap.parse_args()
    asyncio.run(shoot(a.url, a.tabs, ROOT / a.out, a.user, a.password, a.wait, a.js, a.js_wait, a.height))
    if a.name:
        src = ROOT / a.out / f"{a.tabs[-1]}.png"
        src.replace(ROOT / a.out / f"{a.name}.png")


if __name__ == "__main__":
    main()
