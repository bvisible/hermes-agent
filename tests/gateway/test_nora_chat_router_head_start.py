# //// Neoffice — added file (no upstream equivalent): the router launches the pole's worker at its choice (neoffice-maintenance#3574).
"""The chat router calls the head start of a pole's worker (gateway/neoffice_worker_head_start.py) as soon as the pole is chosen,
BEFORE it waits for the fast path, and throws it away when the fast path answers. A turn that stays DIRECT launches nothing.
The harness is the one of test_nora_chat_router_where_to_find.py."""
import io
import json
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from gateway import neoffice_worker_head_start as head
from gateway import nora_chat_router as R

_CB = "https://erp.example.test/api/method/nora.api.v2.hermes_callback.deliver"
_EXTRA = {"callback_url": _CB, "callback_token": "tok", "conversation_id": "conv-head"}


@pytest.fixture(autouse=True)
def fresh_state():
    for d in (R._LAST_ROUTE, R._PENDING_SPACE, R._PENDING_NOTE, R._CONV_HISTORY, R._SPACE_ASKED):
        d.clear()
    yield
    for d in (R._LAST_ROUTE, R._PENDING_SPACE, R._PENDING_NOTE, R._CONV_HISTORY, R._SPACE_ASKED):
        d.clear()


class _Resp:
    def __init__(self, buf):
        self._buf = buf

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self._buf.getvalue()


def _fake_kanban(monkeypatch):
    created = []
    kanban_db = types.SimpleNamespace(create_task=lambda conn, **kw: created.append(kw) or "t_head")
    connect = types.SimpleNamespace(connect=lambda board=None: SimpleNamespace(close=lambda: None))
    notify = types.SimpleNamespace(add_notify_sub=lambda *a, **kw: None)
    pkg = sys.modules.get("hermes_cli") or types.ModuleType("hermes_cli")
    monkeypatch.setitem(sys.modules, "hermes_cli", pkg)
    for name, mod in (("kanban_db", kanban_db), ("kanban_db_connect", connect), ("kanban_db_notify", notify)):
        monkeypatch.setattr(pkg, name, mod, raising=False)
        monkeypatch.setitem(sys.modules, f"hermes_cli.{name}", mod)
    return created


def _route(monkeypatch, verdict, fast_text, expect_launch=True, keep_discard=False):
    """Route a data question with the classifier saying ``verdict`` and the fast path answering ``fast_text`` (None: it declines).
    The fake fast path waits for the launch: if the router waited for it first, it would time out and the test would see it."""
    import urllib.request

    events = []
    launched = threading.Event()

    def launch(pole):
        events.append(("launch", pole))
        launched.set()

    def discard(pole):
        events.append(("discard", pole))

    def fast_answer(message, chat_user, deliver_extra, film):
        events.append(("fast path waits for the launch", launched.wait(5)))
        return fast_text

    monkeypatch.setattr(head, "launch", launch)
    if not keep_discard:
        monkeypatch.setattr(head, "discard", discard)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(io.BytesIO(json.dumps({"message": "ok"}).encode())))
    monkeypatch.setattr(R, "_asks_fast_answer", lambda *a, **k: True)
    monkeypatch.setattr(R, "_fast_answer", fast_answer)
    monkeypatch.setattr(R, "classify", lambda message, **kw: verdict)
    if verdict == "DIRECT" or not expect_launch:
        launched.set()  # nothing will launch: do not make the fake fast path wait for nothing
    decision = R.route_chat_message(
        message="Combien de devis sont ouverts ?", session_chat_id="webhook:nora_chat:test", conversation_id="conv-head",
        thread_id=None, user_id="u", notifier_profile="default", idempotency_key="k",
        call_llm_fn=lambda **_kw: None, main_runtime=None, deliver_extra=dict(_EXTRA),
        chat_user="staff@example.test", language="fr", nora_spoke=True,
    )
    return decision, events


def test_the_pole_is_launched_before_the_fast_path_is_waited_for_and_kept_for_its_task(monkeypatch):
    created = _fake_kanban(monkeypatch)
    decision, events = _route(monkeypatch, "ventes", None)
    assert decision["category"] == "ventes" and created[-1]["assignee"] == "ventes"
    assert ("launch", "ventes") in events
    assert ("fast path waits for the launch", True) in events  # launched before the join, not after
    assert not [e for e in events if e[0] == "discard"]  # the task will take it


def test_the_fast_path_answered_the_launch_is_thrown_away(monkeypatch):
    created = _fake_kanban(monkeypatch)
    decision, events = _route(monkeypatch, "ventes", "Vous avez 3 devis ouverts.")
    assert decision.get("fast") is True and created == []
    assert events.index(("launch", "ventes")) < events.index(("discard", "ventes"))


def test_a_direct_turn_launches_nothing(monkeypatch):
    _fake_kanban(monkeypatch)
    _decision, events = _route(monkeypatch, "DIRECT", None)
    assert not [e for e in events if e[0] in ("launch", "discard")]


@pytest.mark.parametrize("fast_text", [None, "Vous avez 3 devis ouverts."])
def test_a_head_start_that_cannot_be_imported_costs_the_turn_nothing(monkeypatch, fast_text):
    import gateway
    created = _fake_kanban(monkeypatch)
    monkeypatch.delattr(gateway, "neoffice_worker_head_start", raising=False)
    monkeypatch.setitem(sys.modules, "gateway.neoffice_worker_head_start", None)  # the import fails
    decision, events = _route(monkeypatch, "ventes", fast_text, expect_launch=False)
    if fast_text:
        assert decision.get("fast") is True and created == []
    else:
        assert decision["category"] == "ventes" and created[-1]["assignee"] == "ventes"  # the turn goes on as before
    assert not [e for e in events if e[0] in ("launch", "discard")]


def test_a_throw_away_that_fails_never_gives_a_second_answer(monkeypatch, tmp_path):
    created = _fake_kanban(monkeypatch)
    home = tmp_path / "ventes"
    monkeypatch.setattr(head, "_pole_home", lambda name: home)
    launch = head._Launch(SimpleNamespace(pid=1, poll=lambda: None), "spec", "ventes")
    monkeypatch.setitem(head._launched, head._key(home), launch)

    def broken(started):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(head, "_dispose", broken)
    decision, _events = _route(monkeypatch, "ventes", "Vous avez 3 devis ouverts.", keep_discard=True)
    assert decision.get("fast") is True and created == []  # one answer, the fast one: nothing raised to the webhook
    assert head._launched == {}
