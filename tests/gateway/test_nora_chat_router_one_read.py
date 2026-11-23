# //// Neoffice — added file (no upstream equivalent): a task is marked as one read on nora's word only, asked once it is made (#3081).
"""A task is marked as one read only on nora's word, asked once the task is made, on a thread of its own.

When the router makes a task for a pole whose profile names reads that may close a card with their own answer
(kanban.neoffice_final_read_tools), it asks nora whether the message is ONE read (nora.api.final_answer.one_read_gateway) while
the worker is being built, and writes the task's event the worker's receiver reads when the read has answered. A pole with no
such list asks nothing; nora's silence or any other word writes nothing. The router reads no site key and no word of the message.
"""
import contextlib
import json
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest

from agent.neoffice_kanban_breaker import NEOFFICE_ANSWER_SHAPE_EVENT
from gateway import nora_chat_router as R

CID = "nora-0123456789abcdef"
RID = f"{CID}:1793791466639"
_CB = "https://erp.example.test/api/method/nora.api.v2.hermes_callback.deliver"
_EXTRA = {"callback_url": _CB, "callback_token": "tok", "conversation_id": CID}
READ = "mcp__neoffice_compta__frappe_outstanding_receivables"


@pytest.fixture(autouse=True)
def fresh_state():
    dicts = (R._LAST_ROUTE, R._PENDING_SPACE, R._PENDING_NOTE, R._CONV_HISTORY, R._SPACE_ASKED, R._CANCELLED_REQUESTS)
    for d in dicts:
        d.clear()
    R._CURRENT_REQUEST.set("")
    yield
    for d in dicts:
        d.clear()
    R._CURRENT_REQUEST.set("")


class _Resp:
    status = 200

    def __init__(self, body=b"{}"):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self._body


def _fake_kanban(monkeypatch):
    made = {"created": [], "events": []}

    def create_task(conn, **kw):
        made["created"].append(kw)
        return "t_new"

    @contextlib.contextmanager
    def write_txn(conn, allow_nested=False):
        yield conn

    def append_event(conn, task_id, kind, payload=None, *, run_id=None):
        made["events"].append((task_id, kind, payload, run_id))

    kanban_db = types.SimpleNamespace(
        create_task=create_task, archive_task=lambda conn, tid: True, write_txn=write_txn, _append_event=append_event
    )
    connect = types.SimpleNamespace(connect=lambda board=None: SimpleNamespace(
        close=lambda: None, execute=lambda *a: SimpleNamespace(fetchall=list)))
    notify = types.SimpleNamespace(add_notify_sub=lambda conn, **kw: None)
    pkg = sys.modules.get("hermes_cli") or types.ModuleType("hermes_cli")
    monkeypatch.setitem(sys.modules, "hermes_cli", pkg)
    for name, mod in (("kanban_db", kanban_db), ("kanban_db_connect", connect), ("kanban_db_notify", notify)):
        monkeypatch.setattr(pkg, name, mod, raising=False)
        monkeypatch.setitem(sys.modules, f"hermes_cli.{name}", mod)
    return made


def _route(monkeypatch, tmp_path, nora_says, reads=(READ,), language="fr"):
    """« Combien nous doivent nos clients ? » routed to compta, whose profile names `reads`; nora answering `nora_says`."""
    import urllib.request

    import hermes_cli.profiles as profiles

    (tmp_path / "compta").mkdir(exist_ok=True)
    (tmp_path / "compta" / "config.yaml").write_text(
        "model: nora\n" + ("kanban:\n  neoffice_final_read_tools:\n" + "".join(f"    - {r}\n" for r in reads) if reads else ""),
        encoding="utf-8",
    )
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: tmp_path / name)
    getattr(R, "_FINAL_READS", {}).clear()
    made = _fake_kanban(monkeypatch)
    made["asked"] = []

    def urlopen(req, timeout=None):
        url = getattr(req, "full_url", str(req))
        if "nora.api.final_answer.one_read_gateway" in url:
            made["asked"].append(json.loads(req.data.decode()))
            return _Resp(json.dumps({"message": nora_says}).encode())
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(R, "_asks_fast_answer", lambda *a, **k: False)
    monkeypatch.setattr(R, "_question_waiting", lambda conversation_id, board=None: None)
    monkeypatch.setattr(R, "classify", lambda message, **kw: "compta")
    out = R.route_chat_message(
        message="Combien nous doivent nos clients ?", session_chat_id="webhook:nora_chat:test", conversation_id=CID,
        thread_id=None, user_id="u", notifier_profile="default", idempotency_key=RID,
        call_llm_fn=lambda **kw: None, main_runtime=None, deliver_extra=dict(_EXTRA),
        chat_user="staff@example.test", language=language, page_context=None, nora_spoke=True)
    made["out"] = out
    for thread in threading.enumerate():  # nora is asked on a thread of its own: wait for it here
        if thread.name.startswith("neoffice-one-read-"):
            thread.join(5)
    return made


def test_a_task_nora_says_is_one_read_is_marked(monkeypatch, tmp_path):
    made = _route(monkeypatch, tmp_path, {"shape": "one_read"})
    assert made["created"] and made["created"][0]["assignee"] == "compta"
    assert made["asked"] and made["asked"][0]["task"] == "t_new" and made["asked"][0]["user"] == "staff@example.test"
    assert made["asked"][0]["message"] == "Combien nous doivent nos clients ?" and made["asked"][0]["language"] == "fr"
    assert made["events"] == [("t_new", NEOFFICE_ANSWER_SHAPE_EVENT, {"shape": "one_read", "set_by": "router"}, None)]


@pytest.mark.parametrize("nora_says", [{}, {"shape": "two_reads"}, {"shape": None}])
def test_without_nora_s_word_nothing_is_marked(monkeypatch, tmp_path, nora_says):
    made = _route(monkeypatch, tmp_path, nora_says)
    assert made["created"] and made["asked"] and made["events"] == []


def test_a_pole_whose_profile_names_no_read_asks_nothing(monkeypatch, tmp_path):
    made = _route(monkeypatch, tmp_path, {"shape": "one_read"}, reads=())
    assert made["created"] and made["asked"] == [] and made["events"] == []


def test_nora_is_asked_on_a_thread_of_its_own_and_the_router_does_not_wait(monkeypatch):
    asked = threading.Event()

    def slow(*args):
        time.sleep(0.5)
        asked.set()
        return None

    monkeypatch.setattr(R, "_final_read_tools_of", lambda pole: frozenset({READ}))
    monkeypatch.setattr(R, "_shape_from_nora", slow)
    began = time.monotonic()
    thread = R._ask_the_shape_later("compta", "m", "u@example.test", dict(_EXTRA), "", "t_new")
    assert time.monotonic() - began < 0.2 and thread is not None and thread.daemon
    thread.join(5)
    assert asked.is_set()


def test_the_reads_of_a_pole_are_its_profile_s(monkeypatch, tmp_path):
    (tmp_path / "compta").mkdir()
    (tmp_path / "compta" / "config.yaml").write_text(f"kanban:\n  neoffice_final_read_tools:\n    - {READ}\n", encoding="utf-8")
    (tmp_path / "ventes").mkdir()
    (tmp_path / "ventes" / "config.yaml").write_text("model: nora\n", encoding="utf-8")
    import hermes_cli.profiles as profiles

    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: tmp_path / name)
    R._FINAL_READS.clear()
    assert R._final_read_tools_of("compta") == frozenset({READ})
    assert R._final_read_tools_of("ventes") == frozenset()
    assert R._final_read_tools_of("nobody") == frozenset()


def test_nora_is_told_the_language_the_worker_is_told(monkeypatch, tmp_path):
    made = _route(monkeypatch, tmp_path, {"shape": "one_read"}, language="de-CH")
    assert made["asked"][0]["language"] == "de"


def test_a_thread_that_cannot_start_never_routes_the_message_again(monkeypatch, tmp_path):
    """The task is made: a failure of the shape's thread must not reach the router's DIRECT fallback (the message carried out twice)."""

    def cannot_start(*args, **kwargs):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(R, "_ask_the_shape_later", cannot_start)
    made = _route(monkeypatch, tmp_path, {"shape": "one_read"})
    assert len(made["created"]) == 1 and made["out"].get("task_id") == "t_new", made["out"]
    assert made["out"].get("category") == "compta", made["out"]


def test_the_profile_is_read_again_only_when_its_file_changes(monkeypatch, tmp_path):
    import os

    import hermes_cli.profiles as profiles

    (tmp_path / "compta").mkdir()
    config = tmp_path / "compta" / "config.yaml"
    config.write_text(f"kanban:\n  neoffice_final_read_tools:\n    - {READ}\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: tmp_path / name)
    R._FINAL_READS.clear()
    read = []
    import yaml

    real = yaml.safe_load
    monkeypatch.setattr(yaml, "safe_load", lambda text: read.append(1) or real(text))
    assert R._final_read_tools_of("compta") == frozenset({READ})
    assert R._final_read_tools_of("compta") == frozenset({READ})
    assert read == [1]
    config.write_text("model: nora\n", encoding="utf-8")
    stat = config.stat()
    os.utime(config, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert R._final_read_tools_of("compta") == frozenset() and read == [1, 1]
    # a file restored with the old mtime but another content: its size differs, and it is read again
    before = config.stat().st_mtime_ns
    config.write_text(f"kanban:\n  neoffice_final_read_tools:\n    - {READ}\n", encoding="utf-8")
    os.utime(config, ns=(config.stat().st_atime_ns, before))
    assert R._final_read_tools_of("compta") == frozenset({READ}) and read == [1, 1, 1]


# -- the writer and the reader, on a real board ---------------------------------------------------------------------------------


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A real kanban board in a temporary home, as test_nora_chat_router_cancel.py makes it."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    yield kb, conn
    conn.close()


def test_the_mark_the_router_writes_is_the_one_the_receiver_reads(board, monkeypatch):
    from agent.neoffice_kanban_breaker import neoffice_task_reads_once

    kb, conn = board
    tid = kb.create_task(conn, title="Combien nous doivent nos clients ?", assignee="compta", initial_status="running")
    assert not neoffice_task_reads_once(tid)
    monkeypatch.setattr(R, "_shape_from_nora", lambda *args: "one_read")
    R._shape_then_mark("Combien nous doivent nos clients ?", "u@example.test", dict(_EXTRA), "", tid, None, "fr")
    assert neoffice_task_reads_once(tid)


def test_without_nora_s_word_the_receiver_reads_no_mark(board, monkeypatch):
    from agent.neoffice_kanban_breaker import neoffice_task_reads_once

    kb, conn = board
    tid = kb.create_task(conn, title="Combien nous doivent nos clients ?", assignee="compta", initial_status="running")
    monkeypatch.setattr(R, "_shape_from_nora", lambda *args: None)
    R._shape_then_mark("Combien nous doivent nos clients ?", "u@example.test", dict(_EXTRA), "", tid, None, "fr")
    assert not neoffice_task_reads_once(tid)
