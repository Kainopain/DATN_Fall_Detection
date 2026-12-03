"""Phụ thuộc dùng chung: xác thực phiên đăng nhập và phân quyền admin/viewer (mục 16.3)."""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from app.state import state


def current_user(request: Request) -> dict:
    u = state().db.session_user(request.cookies.get("session"))
    if u is None:
        raise HTTPException(401, "Chưa đăng nhập")
    return u


def admin_user(u: dict = Depends(current_user)) -> dict:
    if u["role"] != "admin":
        raise HTTPException(403, "Chỉ admin")
    return u
