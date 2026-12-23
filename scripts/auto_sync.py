"""Tự động commit + push lên GitHub khi có chỉnh sửa (VS Code tự chạy khi mở thư mục, xem .vscode/tasks.json).

    python scripts/auto_sync.py            # theo dõi liên tục, Ctrl+C để dừng
    python scripts/auto_sync.py --once     # đồng bộ một lần rồi thoát
    python scripts/auto_sync.py --dry-run  # chỉ liệt kê, không commit/push

Đợi đến khi các tệp ngừng thay đổi --quiet giây rồi mới commit. Kho là CÔNG KHAI nên các tệp sau bị giữ lại:
tệp mới không phải mã nguồn/văn bản (ảnh, video, model…), tệp quá lớn, tệp có vẻ chứa mật khẩu/token.
Muốn đưa chúng lên thì tự `git add` + `git commit`. Không bao giờ force-push.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW_FILE_EXT = {".py", ".md", ".yaml", ".yml", ".json", ".js", ".html", ".css", ".ps1", ".bat", ".txt", ".toml",
                ".csv"}
NEW_FILE_NAMES = {".gitignore", ".gitattributes"}
MAX_NEW_MB, MAX_MB = 5, 50
MAX_DELETE = 20
SECRET_NAME = re.compile(r"(^|/)(\.env(\..*)?|.*\.(pem|key|pfx|p12)|credentials\.json|id_(rsa|ed25519).*)$", re.I)
SECRET_TEXT = re.compile(
    rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_\-]{30,}"
    rb"|\b\d{8,10}:[A-Za-z0-9_\-]{35}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----")


def find_git() -> str:
    for c in (shutil.which("git"), r"C:\Program Files\Git\cmd\git.exe"):
        if c and Path(c).exists():
            return c
    sys.exit("Không tìm thấy Git. Cài: winget install Git.Git")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Sync:
    def __init__(self, root: Path, branch: str = "main", dry: bool = False):
        self.root, self.branch, self.dry, self.git_exe = root, branch, dry, find_git()
        self.env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
        self._last_held: dict[str, str] = {}

    def git(self, *a: str) -> subprocess.CompletedProcess:
        return subprocess.run([self.git_exe, *a], cwd=self.root, env=self.env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=300)

    def blocked(self) -> str | None:
        """Lý do chưa nên đụng vào kho (đang merge/rebase, sai nhánh…)."""
        gd = self.root / ".git"
        for n in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply", "index.lock"):
            if (gd / n).exists():
                return f"Git đang bận ({n})"
        b = self.git("branch", "--show-current").stdout.strip()
        return None if b == self.branch else f"đang ở nhánh '{b}', chỉ tự đồng bộ nhánh '{self.branch}'"

    def changes(self) -> tuple[list[str], dict[str, str]]:
        """(tệp sẽ đồng bộ, {tệp bị giữ lại: lý do})."""
        r = self.git("status", "--porcelain=v1", "-z", "-uall", "--no-renames")
        if r.returncode:
            raise RuntimeError(r.stderr.strip())
        ok, held, deleted = [], {}, []
        for item in filter(None, r.stdout.split("\0")):
            code, path = item[:2], item[3:]
            p = self.root / path
            if not p.exists():
                deleted.append(path)
                continue
            why = self._why_hold(path, p, new=code == "??" or "A" in code)
            if why:
                held[path] = why
            else:
                ok.append(path)
        if len(deleted) > MAX_DELETE:
            held.update({d: f"xóa hàng loạt {len(deleted)} tệp, cần tự commit" for d in deleted})
        else:
            ok += deleted
        return ok, held

    @staticmethod
    def _why_hold(path: str, p: Path, new: bool) -> str | None:
        if SECRET_NAME.search(path):
            return "tên tệp giống tệp bí mật"
        mb = p.stat().st_size / 1e6
        if mb > MAX_MB:
            return f"quá lớn ({mb:.0f} MB)"
        if new and p.suffix.lower() not in NEW_FILE_EXT and p.name not in NEW_FILE_NAMES:
            return "tệp mới không phải mã nguồn/văn bản"
        if new and mb > MAX_NEW_MB:
            return f"tệp mới quá lớn ({mb:.0f} MB)"
        if SECRET_TEXT.search(p.read_bytes()):
            return "nội dung có vẻ chứa token/khóa bí mật"
        return None

    def signature(self, paths: list[str]) -> tuple:
        out = []
        for x in paths:
            p = self.root / x
            st = p.stat() if p.exists() else None
            out.append((x, st and (st.st_mtime_ns, st.st_size)))
        return tuple(out)

    def report_held(self, held: dict[str, str]) -> None:
        if held != self._last_held:
            for x, why in list(held.items())[:10]:
                log(f"GIỮ LẠI, không đẩy: {x} ({why})")
            self._last_held = dict(held)

    def commit(self, paths: list[str]) -> bool:
        names = ", ".join(Path(x).name for x in paths[:3]) + (f" (+{len(paths) - 3})" if len(paths) > 3 else "")
        if self.dry:
            log(f"[dry-run] sẽ commit {len(paths)} tệp: {names}")
            return False
        for i in range(0, len(paths), 50):
            r = self.git("add", "-A", "--", *(f":(literal){x}" for x in paths[i:i + 50]))
            if r.returncode:
                log(f"git add lỗi: {r.stderr.strip()}")
                return False
        # những tệp khác mà người dùng tự 'git add' cũng nằm trong index → chỉ commit đúng danh sách đã kiểm tra
        spec = self.root / ".git" / "auto_sync_paths"
        spec.write_bytes(b"\0".join(f":(literal){x}".encode() for x in paths))
        r = self.git("commit", "-m", f"Tu dong dong bo: {names}", "--only",
                     f"--pathspec-from-file={spec}", "--pathspec-file-nul")
        spec.unlink(missing_ok=True)
        if r.returncode:
            log(f"commit lỗi: {(r.stderr or r.stdout).strip()}")
            return False
        log(f"Đã commit {len(paths)} tệp: {names}")
        return True

    def ahead(self) -> int:
        r = self.git("rev-list", "--count", f"origin/{self.branch}..{self.branch}")
        return int(r.stdout.strip() or 0) if r.returncode == 0 else 0

    def push(self) -> bool:
        r = self.git("push", "origin", self.branch)
        if r.returncode and ("fetch first" in r.stderr or "non-fast-forward" in r.stderr):
            log("GitHub có commit mới hơn, đang ghép vào...")
            r = self.git("pull", "--rebase", "origin", self.branch)
            if r.returncode:
                if (self.root / ".git" / "rebase-merge").exists():
                    self.git("rebase", "--abort")
                log(f"KHÔNG GHÉP ĐƯỢC, cần xử lý tay (chưa mất gì, commit vẫn ở máy): {r.stderr.strip()[-300:]}")
                return False
            r = self.git("push", "origin", self.branch)
        if r.returncode:
            log(f"Push lỗi, sẽ thử lại: {r.stderr.strip()[-300:]}")
            return False
        log("Đã đẩy lên GitHub")
        return True


def single_instance(root: Path):
    """Khóa tệp: mở nhiều cửa sổ VS Code cũng chỉ có một bộ đồng bộ chạy."""
    f = open(root / ".git" / "auto_sync.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", type=float, default=60, help="số giây không có thay đổi mới trước khi commit")
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    s = Sync(ROOT, dry=a.dry_run)
    if a.dry_run or a.once:
        why = s.blocked()
        if why:
            log(why)
            return 1
        ok, held = s.changes()
        s.report_held(held)
        if ok and not s.commit(ok) and not a.dry_run:
            return 1
        if a.dry_run:
            return 0
        return 0 if not s.ahead() or s.push() else 1
    lock = single_instance(ROOT)
    if lock is None:
        log("Bộ đồng bộ đã chạy ở cửa sổ khác.")
        return 0
    log(f"Đang theo dõi {ROOT}. Tự đẩy lên GitHub sau {a.quiet:.0f} s không sửa gì thêm. Ctrl+C để dừng.")
    sig, since, retry_at, last_block = None, time.monotonic(), 0.0, None
    try:
        while True:
            try:
                why = s.blocked()
                if why != last_block:
                    log(f"Tạm dừng: {why}" if why else "Tiếp tục theo dõi")
                    last_block = why
                if not why:
                    ok, held = s.changes()
                    s.report_held(held)
                    now, cur = time.monotonic(), s.signature(ok)
                    if cur != sig:
                        sig, since = cur, now
                    elif ok and now - since >= a.quiet:
                        s.commit(ok)
                        sig, since = None, now
                    if time.monotonic() >= retry_at and s.ahead():
                        retry_at = 0.0 if s.push() else time.monotonic() + 60
            except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                log(f"Lỗi tạm thời, sẽ thử lại: {e}")
            time.sleep(a.interval)
    except KeyboardInterrupt:
        log("Đã dừng.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
