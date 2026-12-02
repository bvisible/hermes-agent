# //// Neoffice — added file (no upstream equivalent). The routing index keeps one
# //// route per conversation; the hourly prune (prune_old_entries) drops a route idle
# //// longer than session_store_max_age_days, which a busy install lowers to a few days
# //// (neoffice-maintenance#3616). A conversation is reopened days later (a thread of
# //// NORA's chat from its page, a pole task from its receipt): these tests pin what
# //// its next message finds once the route is gone, and what the route took along.
"""A conversation reopened after the index dropped its route (#3616).

What the next message finds once the prune dropped the route, next to the same message
with the route kept:

* a webhook thread still open, or ended for a recoverable reason (a reaped worker),
  comes back as the SAME session, with its whole transcript;
* a webhook thread ended at an explicit boundary (the day-idle close,
  ``webhook_thread_idle``) gives a new session either way: the prune changes nothing;
* a local session (a pole task) comes back from its receipt as the SAME session, with
  its whole transcript, open or ended, in the same process or after a restart.

The dropped route takes along every field its recovery does not rebuild. A webhook
route is rebuilt from its session row (id, timestamps, origin, platform, transport
profile), a local route from the creation copy in its receipt. Both lose the pinned
prompt (``prompt_pin``), the last prompt size (``last_prompt_tokens``), a model
override, a ``/yolo`` toggle, the metadata and the token counters.
"""

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore

THREAD = "webhook:nora_chat:thread:nora-0123456789abcdef:user:alice@example.test"
ASKED = "Which invoices are overdue?"
ANSWERED = "Three invoices are overdue."

# What a turn may have left on a route, and what a route rebuilt without it holds.
SET_ON_THE_ROUTE = {
    "prompt_pin": {"version": 1, "context_key": "k", "context_prompt": "Page: Invoice"},
    "last_prompt_tokens": 16386,
    "model_override": {"model": "another-model"},
    "yolo": True,
    "metadata": {"note": "kept by the route"},
    "input_tokens": 1200,
    "total_tokens": 1500,
}
REBUILT_WITHOUT_IT = {
    "prompt_pin": None,
    "last_prompt_tokens": 0,
    "model_override": None,
    "yolo": None,
    "metadata": {},
    "input_tokens": 0,
    "total_tokens": 0,
}


def _source() -> SessionSource:
    return SessionSource(
        platform=Platform.WEBHOOK,
        chat_id=THREAD,
        chat_type="webhook",
        user_id="alice@example.test",
    )


@pytest.fixture()
def store(tmp_path, monkeypatch):
    import hermes_state

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", tmp_path / "state.db")
    made = SessionStore(
        sessions_dir=tmp_path / "sessions",
        config=GatewayConfig(session_store_max_age_days=3),
    )
    yield made
    if made._db is not None:
        made._db.close()


def _a_thread_idle_for(store: SessionStore, days: float):
    """Route a thread, write two turns, and leave its route idle for *days*."""
    entry = store.get_or_create_session(_source())
    store.append_to_transcript(entry.session_id, {"role": "user", "content": ASKED})
    store.append_to_transcript(
        entry.session_id, {"role": "assistant", "content": ANSWERED}
    )
    with store._lock:
        store._entries[entry.session_key].updated_at = datetime.now() - timedelta(
            days=days
        )
    return entry


def _turns(store: SessionStore, session_id: str) -> list:
    return [
        m["content"]
        for m in store._db.get_messages(session_id)
        if m["role"] in ("user", "assistant")
    ]


def _fields(entry) -> dict:
    return {name: getattr(entry, name) for name in SET_ON_THE_ROUTE}


# --- a webhook thread -----------------------------------------------------------------


@pytest.mark.parametrize("pruned", [False, True], ids=["route kept", "route pruned"])
def test_an_open_thread_comes_back_as_the_same_session_with_its_turns(store, pruned):
    first = _a_thread_idle_for(store, days=4)
    if pruned:
        assert store.prune_old_entries(3) == 1
        assert first.session_key not in store._entries

    again = store.get_or_create_session(_source())

    assert again.session_id == first.session_id
    assert _turns(store, again.session_id) == [ASKED, ANSWERED]


@pytest.mark.parametrize(
    "reason", ["ws_orphan_reap", "startup_orphan_reap", "agent_close"]
)
def test_a_session_ended_for_a_recoverable_reason_comes_back_after_the_prune(
    store, reason
):
    first = _a_thread_idle_for(store, days=4)
    store._db.end_session(first.session_id, reason)
    assert store.prune_old_entries(3) == 1

    again = store.get_or_create_session(_source())

    assert again.session_id == first.session_id
    assert _turns(store, again.session_id) == [ASKED, ANSWERED]


@pytest.mark.parametrize("pruned", [False, True], ids=["route kept", "route pruned"])
def test_a_thread_closed_after_a_day_idle_starts_a_new_session_with_or_without_its_route(
    store, pruned
):
    first = _a_thread_idle_for(store, days=4)
    store._db.end_session(first.session_id, "webhook_thread_idle")
    if pruned:
        assert store.prune_old_entries(3) == 1

    again = store.get_or_create_session(_source())

    assert again.session_id != first.session_id
    assert again.prev_session_id is None and not again.was_auto_reset
    assert _turns(store, again.session_id) == []
    assert _turns(store, first.session_id) == [ASKED, ANSWERED]  # still in state.db


@pytest.mark.parametrize("pruned", [False, True], ids=["route kept", "route pruned"])
def test_a_pruned_thread_route_loses_what_its_session_row_does_not_hold(store, pruned):
    first = _a_thread_idle_for(store, days=4)
    with store._lock:
        for name, value in SET_ON_THE_ROUTE.items():
            setattr(store._entries[first.session_key], name, value)
    if pruned:
        assert store.prune_old_entries(3) == 1

    again = store.get_or_create_session(_source())

    assert again.session_id == first.session_id
    assert _turns(store, again.session_id) == [ASKED, ANSWERED]
    assert _fields(again) == (REBUILT_WITHOUT_IT if pruned else SET_ON_THE_ROUTE)


def test_a_route_younger_than_the_limit_is_not_pruned(store):
    first = _a_thread_idle_for(store, days=2)

    assert store.prune_old_entries(3) == 0
    assert store._entries[first.session_key].session_id == first.session_id


# --- a local session (a pole task) ----------------------------------------------------


async def _local_gateway(tmp_path, monkeypatch, instance: str):
    from gateway import run
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setattr(
        run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}}
    )
    store = SessionStore(
        tmp_path / "sessions", GatewayConfig(session_store_max_age_days=3)
    )
    runner = SimpleNamespace(
        session_store=store, _session_db=store._db, adapters={}, _draining=False
    )
    authority = await initialize_session_authority(
        runner, profile_id="fixture", instance_id=instance
    )
    return store, authority


async def _a_local_session_idle_for(tmp_path, monkeypatch, days: float):
    """Create a local session as a pole task does, write two turns, age its route."""
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session

    store, authority = await _local_gateway(tmp_path, monkeypatch, "first")
    actor = SessionActor(
        "owner", "fixture", frozenset({"session:create", "session:read"}), "socket"
    )
    ref = create_local_session(
        authority,
        actor,
        {
            "request_id": "pole-task",
            "source": "gui",
            "cwd": str(tmp_path),
            "model": "frozen",
            "toolsets": [],
        },
    )
    store._db.append_message(ref.session_id, "user", ASKED)
    store._db.append_message(ref.session_id, "assistant", ANSWERED)
    route = authority.sessions[ref.session_id].route
    with store._lock:
        store._entries[route].updated_at -= timedelta(days=days)
    return store, authority, ref.session_id, route


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", [None, "cli_close", "agent_close"])
@pytest.mark.parametrize("restart", [False, True], ids=["same process", "restart"])
async def test_a_local_session_comes_back_from_its_receipt_after_the_prune(
    tmp_path, monkeypatch, ended, restart
):
    from gateway.session_local_recovery import restore_local_session

    store, authority, sid, route = await _a_local_session_idle_for(
        tmp_path, monkeypatch, days=4
    )
    if ended:
        store._db.end_session(sid, ended)
    assert store.prune_old_entries(3) == 1
    assert route not in store._entries
    if restart:  # the start itself rebuilds the route of a session still open
        store._db.close()
        store, authority = await _local_gateway(tmp_path, monkeypatch, "second")

    ref = restore_local_session(authority, sid)

    assert ref.session_id == sid
    assert store._entries[route].session_id == sid
    assert _turns(store, sid) == [ASKED, ANSWERED]


@pytest.mark.asyncio
@pytest.mark.parametrize("pruned", [False, True], ids=["route kept", "route pruned"])
async def test_a_pruned_local_route_loses_what_its_receipt_does_not_hold(
    tmp_path, monkeypatch, pruned
):
    from gateway.session_local_recovery import restore_local_session

    store, authority, sid, route = await _a_local_session_idle_for(
        tmp_path, monkeypatch, days=4
    )
    with store._lock:
        for name, value in SET_ON_THE_ROUTE.items():
            setattr(store._entries[route], name, value)
    if pruned:
        assert store.prune_old_entries(3) == 1

    restore_local_session(authority, sid)

    again = store._entries[route]
    assert again.session_id == sid
    assert _fields(again) == (REBUILT_WITHOUT_IT if pruned else SET_ON_THE_ROUTE)
