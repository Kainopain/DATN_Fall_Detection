"""Bộ tự đồng bộ GitHub (scripts/auto_sync.py): dùng kho tạm + remote giả, không chạm GitHub thật."""
import importlib.util
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("auto_sync", Path(__file__).parents[1] / "scripts" / "auto_sync.py")
auto_sync = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auto_sync)
GIT = auto_sync.find_git()


def git(cwd, *a):
    return subprocess.run([GIT, *a], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def clone(remote, dst):
    git(dst.parent, "clone", "-q", str(remote), dst.name)
    git(dst, "config", "user.name", "t")
    git(dst, "config", "user.email", "t@example.com")
    return dst


@pytest.fixture
def repo(tmp_path):
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    w = clone(remote, tmp_path / "work")
    git(w, "checkout", "-q", "-B", "main")
    (w / "a.py").write_text("x = 1\n")
    (w / "b.py").write_text("y = 1\n")
    git(w, "add", ".")
    git(w, "commit", "-qm", "init")
    git(w, "push", "-q", "-u", "origin", "main")
    return remote, w


def test_edit_add_delete_unicode_reach_remote(repo):
    remote, w = repo
    (w / "a.py").write_text("x = 2\n")
    (w / "b.py").unlink()
    (w / "ghi chú [1].md").write_text("xin chào", encoding="utf-8")
    s = auto_sync.Sync(w)
    ok, held = s.changes()
    assert not held and s.commit(ok) and s.push()
    assert git(remote, "show", "main:a.py") == "x = 2\n"
    names = git(remote, "-c", "core.quotepath=off", "ls-tree", "--name-only", "main").splitlines()
    assert names == ["a.py", "ghi chú [1].md"]
    assert s.changes() == ([], {}) and s.ahead() == 0


def test_private_files_are_held(repo):
    _, w = repo
    (w / "clip.mp4").write_bytes(b"0")
    (w / "face.jpg").write_bytes(b"0")
    (w / ".env").write_text("A=1")
    (w / "a.py").write_text("TOKEN = '" + "ghp_" + "a" * 36 + "'\n")
    ok, held = auto_sync.Sync(w).changes()
    assert ok == [] and set(held) == {"clip.mp4", "face.jpg", ".env", "a.py"}


def test_staged_private_file_not_committed(repo):
    remote, w = repo
    (w / "clip.mp4").write_bytes(b"0")
    git(w, "add", "clip.mp4")
    (w / "a.py").write_text("x = 3\n")
    s = auto_sync.Sync(w)
    ok, held = s.changes()
    assert ok == ["a.py"] and "clip.mp4" in held
    assert s.commit(ok) and s.push()
    assert "clip.mp4" not in git(remote, "ls-tree", "--name-only", "main")


def test_remote_ahead_is_merged_and_conflict_is_safe(repo, tmp_path):
    remote, w = repo
    other = clone(remote, tmp_path / "other")
    s = auto_sync.Sync(w)

    def edit(where, name, text, push=False):
        (where / name).write_text(text)
        if push:
            git(where, "commit", "-qam", "other")
            git(where, "push", "-q", "origin", "main")

    edit(other, "b.py", "y = 2\n", push=True)
    edit(w, "a.py", "x = 2\n")
    assert s.commit(s.changes()[0]) and s.push()
    assert git(remote, "show", "main:b.py") == "y = 2\n" and git(remote, "show", "main:a.py") == "x = 2\n"

    git(other, "pull", "-q", "--rebase", "origin", "main")
    edit(other, "a.py", "x = 'other'\n", push=True)
    edit(w, "a.py", "x = 'mine'\n")
    assert s.commit(s.changes()[0]) and not s.push()
    assert (w / "a.py").read_text() == "x = 'mine'\n" and s.blocked() is None      # không mất sửa đổi
    assert git(remote, "show", "main:a.py") == "x = 'other'\n"                     # không ghi đè GitHub


def test_mass_delete_and_other_branch_blocked(repo):
    _, w = repo
    for i in range(25):
        (w / f"f{i}.py").write_text("1")
    s = auto_sync.Sync(w)
    assert s.commit(s.changes()[0])
    for i in range(25):
        (w / f"f{i}.py").unlink()
    ok, held = s.changes()
    assert ok == [] and len(held) == 25
    git(w, "checkout", "-q", "-b", "thu")
    assert "thu" in s.blocked()
