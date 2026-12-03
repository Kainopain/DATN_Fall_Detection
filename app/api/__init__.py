"""REST/WebSocket API (mục 17.3) — mỗi nhóm endpoint một module."""
from app.api import auth, cameras, evaluation, events, settings, ws

ROUTERS = [auth.router, cameras.router, events.router, settings.router, evaluation.router, ws.router]
