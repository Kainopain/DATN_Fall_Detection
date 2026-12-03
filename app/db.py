"""SQLite: sự kiện, người dùng, phiên đăng nhập. Không lưu blob video — chỉ đường dẫn."""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import secrets
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS fall_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    track_id INTEGER,
    detected_at TEXT NOT NULL,
    risk_score REAL,
    onset_estimated_at TEXT,
    level TEXT NOT NULL DEFAULT 'ALERT',
    status TEXT NOT NULL DEFAULT 'NEW',          -- NEW | ACKNOWLEDGED | FALSE_ALARM
    image_path TEXT,
    clip_path TEXT,
    notes TEXT,
    acknowledged_at TEXT,
    acknowledged_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_time ON fall_events(detected_at);
CREATE TABLE IF NOT EXISTS system_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL, camera_id TEXT, level TEXT, message TEXT
);
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, role TEXT NOT NULL, salt TEXT NOT NULL, pw_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, username TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="milliseconds")


def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur

    def _all(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    # ---- events
    def add_event(self, **kw: Any) -> int:
        cols = ", ".join(kw)
        q = ", ".join("?" for _ in kw)
        return int(self._exec(f"INSERT INTO fall_events ({cols}) VALUES ({q})", tuple(kw.values())).lastrowid)

    def update_event(self, event_id: int, **kw: Any) -> None:
        sets = ", ".join(f"{k}=?" for k in kw)
        self._exec(f"UPDATE fall_events SET {sets} WHERE id=?", (*kw.values(), event_id))

    def get_event(self, event_id: int) -> Optional[dict]:
        r = self._all("SELECT * FROM fall_events WHERE id=?", (event_id,))
        return r[0] if r else None

    def list_events(self, page: int = 1, size: int = 20, date_from: str | None = None,
                    date_to: str | None = None, status: str | None = None,
                    level: str | None = None) -> tuple[list[dict], int]:
        where, args = [], []
        if date_from:
            where.append("detected_at >= ?")
            args.append(date_from)
        if date_to:
            where.append("detected_at < ?")
            args.append(date_to + "T99")
        if status:
            where.append("status = ?")
            args.append(status)
        if level:
            where.append("level = ?")
            args.append(level)
        w = ("WHERE " + " AND ".join(where)) if where else ""
        total = self._all(f"SELECT COUNT(*) n FROM fall_events {w}", tuple(args))[0]["n"]
        rows = self._all(f"SELECT * FROM fall_events {w} ORDER BY detected_at DESC LIMIT ? OFFSET ?",
                         (*args, size, (page - 1) * size))
        return rows, int(total)

    def purge_older_than(self, days: int) -> list[dict]:
        cutoff = (dt.datetime.now() - dt.timedelta(days=days)).isoformat()
        old = self._all("SELECT * FROM fall_events WHERE detected_at < ?", (cutoff,))
        self._exec("DELETE FROM fall_events WHERE detected_at < ?", (cutoff,))
        self._exec("DELETE FROM system_log WHERE at < ?", (cutoff,))
        return old

    def log(self, camera_id: str, level: str, message: str) -> None:
        self._exec("INSERT INTO system_log (at, camera_id, level, message) VALUES (?,?,?,?)",
                   (now_iso(), camera_id, level, message))

    def recent_logs(self, n: int = 50) -> list[dict]:
        return self._all("SELECT * FROM system_log ORDER BY id DESC LIMIT ?", (n,))

    # ---- users / sessions
    def ensure_user(self, username: str, role: str, password: str) -> None:
        if self._all("SELECT 1 FROM users WHERE username=?", (username,)):
            return
        self.set_password(username, password, role)

    def set_password(self, username: str, password: str, role: Optional[str] = None) -> None:
        salt = secrets.token_hex(16)
        if role is None:
            role = self._all("SELECT role FROM users WHERE username=?", (username,))[0]["role"]
        self._exec("INSERT OR REPLACE INTO users (username, role, salt, pw_hash) VALUES (?,?,?,?)",
                   (username, role, salt, _hash(password, salt)))

    def check_login(self, username: str, password: str) -> Optional[str]:
        r = self._all("SELECT * FROM users WHERE username=?", (username,))
        if not r or not secrets.compare_digest(r[0]["pw_hash"], _hash(password, r[0]["salt"])):
            return None
        token = secrets.token_urlsafe(32)
        self._exec("INSERT INTO sessions (token, username, created_at) VALUES (?,?,?)",
                   (token, username, now_iso()))
        return token

    def session_user(self, token: str | None, max_age_h: float = 12) -> Optional[dict]:
        if not token:
            return None
        r = self._all("SELECT u.username, u.role, s.created_at FROM sessions s JOIN users u "
                      "ON u.username=s.username WHERE s.token=?", (token,))
        if not r:
            return None
        age = dt.datetime.now() - dt.datetime.fromisoformat(r[0]["created_at"])
        if age > dt.timedelta(hours=max_age_h):
            self.logout(token)
            return None
        return {"username": r[0]["username"], "role": r[0]["role"]}

    def logout(self, token: str) -> None:
        self._exec("DELETE FROM sessions WHERE token=?", (token,))


def default_password(cfg_auth: dict, role: str) -> str:
    env = cfg_auth.get(f"{role}_password_env")
    return os.environ.get(env or "", "") or cfg_auth.get(f"default_{role}_password", role)
