# //// Neoffice — added file (no upstream equivalent): a real launched interpreter, read and thrown away (neoffice-maintenance#3574).
"""End to end with a real ``python -m agent.managed_worker`` launched ahead: the owner's own reader gets its hello (the first step of
the owner's identity check), and a launch thrown away leaves nothing: no process, no file written under the Hermes home, the board
untouched."""
import hashlib
import os
import sys
import threading
from pathlib import Path

import pytest

from gateway import neoffice_worker_head_start as head

ROOT = Path(__file__).resolve().parents[2]


def _snapshot(root):
    """Every file under ``root``: its relative path, size and digest."""
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(root))] = (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
    return out


def _read_hello(process, timeout=90):
    from agent.managed_worker import read_frame
    box = {}

    def read():
        try:
            box["frame"] = read_frame(process.stdout)
        except Exception as exc:
            box["error"] = exc

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout)
    assert "frame" in box, box.get("error", "no hello in time")
    return box["frame"]


@pytest.fixture
def real_pole(tmp_path, monkeypatch):
    hermes = tmp_path / "hermes"
    home = (hermes / "profiles" / "ventes").resolve()
    home.mkdir(parents=True)
    # //// Neoffice — 16.12.2026: a pole's config with no flag, none is read any more (rule N4 of the Nora chantier)
    (home / "config.yaml").write_text("model: {default: nora}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(hermes))
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="a card of before", assignee="ventes", created_by="nora-chat-router", workspace_kind="scratch")
    env = {k: v for k, v in os.environ.items() if k != head.PRELOAD_ENV}
    env["HERMES_HOME"] = str(home)
    monkeypatch.setattr(head, "_pole_home", lambda name: home)
    monkeypatch.setattr(head, "_owner_spawn_spec", lambda h: ([sys.executable, "-m", "agent.managed_worker"], ROOT, env, False))
    head._launched.clear()
    yield hermes
    head.close_all()


def _gone(process):
    """Reaped (a return code), and no process of that pid is left as our child, zombie or not."""
    import psutil
    if process.poll() is None:
        return False
    try:
        left = psutil.Process(process.pid)
    except psutil.NoSuchProcess:
        return True
    return left.ppid() != os.getpid()  # the pid was given to an unrelated process since


def _wait_gone(process, seconds=30):
    import time
    deadline = time.monotonic() + seconds
    while not _gone(process) and time.monotonic() < deadline:
        time.sleep(0.1)
    return _gone(process)


def test_a_real_launch_says_hello_to_the_owners_reader(real_pole):
    process = head.launch("ventes")
    assert process is not None
    frame = _read_hello(process)
    assert frame["type"] == "hello" and frame["pid"] == process.pid
    head.discard("ventes")
    assert _wait_gone(process)


def test_a_real_launch_thrown_away_leaves_nothing(real_pole):
    before = _snapshot(real_pole)
    process = head.launch("ventes")
    _read_hello(process)  # it has preloaded and waits for its frame, as it would when the fast path answers
    head.discard("ventes")
    assert _wait_gone(process), "the launched interpreter is still there"
    assert head._launched == {}
    assert _snapshot(real_pole) == before  # no file written: the board (kanban.db) and the home are byte for byte the same


def test_a_real_launch_nobody_takes_is_gone_after_its_lifetime(real_pole, monkeypatch):
    import time
    monkeypatch.setattr(head, "LIFETIME_S", 1.0)
    before = _snapshot(real_pole)
    process = head.launch("ventes")
    assert _wait_gone(process) and head._launched == {}
    assert _snapshot(real_pole) == before
