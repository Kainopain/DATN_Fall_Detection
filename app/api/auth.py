"""Đăng nhập / đăng xuất / đổi mật khẩu."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from app.api.deps import current_user
from app.state import state

router = APIRouter(prefix="/api")


class LoginBody(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(body: LoginBody, response: Response) -> dict:
    token = state().db.check_login(body.username, body.password)
    if not token:
        raise HTTPException(401, "Sai tài khoản hoặc mật khẩu")
    response.set_cookie("session", token, httponly=True, samesite="strict", max_age=12 * 3600)
    return {"username": body.username, "role": state().db.session_user(token)["role"]}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict:
    t = request.cookies.get("session")
    if t:
        state().db.logout(t)
    response.delete_cookie("session")
    return {"ok": True}


@router.get("/me")
def me(u: dict = Depends(current_user)) -> dict:
    return u


class PasswordBody(BaseModel):
    username: str
    password: str


@router.post("/users/password")
def change_password(body: PasswordBody, u: dict = Depends(current_user)) -> dict:
    if u["role"] != "admin" and body.username != u["username"]:
        raise HTTPException(403, "Không được đổi mật khẩu người khác")
    if len(body.password) < 8:
        raise HTTPException(400, "Mật khẩu tối thiểu 8 ký tự")
    state().db.set_password(body.username, body.password)
    return {"ok": True}
