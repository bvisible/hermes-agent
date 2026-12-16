# //// Neoffice — added file (no upstream equivalent). Upstream saves the whole routing index
# //// (every row of gateway_routing, then the sessions.json mirror) each time a conversation
# //// opens. On an install whose index holds 18 000 routes and whose disk is busy, that held
# //// the first answer back 8 s in the median and 206 s at worst (neoffice-maintenance#3616).
"""Opening a conversation writes its own route, and a full save only what changed (#3616)."""

import json
import threading

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore


def _source(name: str) -> SessionSource:
    return SessionSource(
        platform=Platform.WEBHOOK,
        chat_id=f"webhook:nora_chat:thread:{name}",
        chat_type="webhook",
        user_id="alice@example.test",
    )


@pytest.fixture()
def open_store(tmp_path, monkeypatch):
    import hermes_constants
    import hermes_state

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", tmp_path / "state.db")
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: str(tmp_path))
    opened = []

    def _open() -> SessionStore:
        store = SessionStore(
            sessions_dir=tmp_path / "sessions",
            config=GatewayConfig(session_store_max_age_days=3),
        )
        opened.append(store)
        return store

    yield _open
    for store in opened:
        if store._db is not None:
            store._db.close()


def _stamp_every_row(store: SessionStore, stamp: float) -> None:
    """Give every durable route the same write time, so a later write shows."""
    store._db._execute_write(
        lambda conn: conn.execute("UPDATE gateway_routing SET updated_at = ?", (stamp,))
    )


def _rewritten(store: SessionStore, stamp: float) -> set:
    rows = store._db._read_all(
        "SELECT session_key FROM gateway_routing WHERE scope = ? AND updated_at != ?",
        (store._routing_scope(), stamp),
    )
    return {row["session_key"] for row in rows}


def _durable(store: SessionStore) -> dict:
    rows = store._db.load_gateway_routing_entries(scope=store._routing_scope())
    return {key: json.loads(entry) for key, entry in rows.items()}


# --- opening a conversation ------------------------------------------------------------


def test_a_new_conversation_writes_its_own_route_and_no_other(open_store):
    store = open_store()
    for name in ("one", "two", "three"):
        store.get_or_create_session(_source(name))
    _stamp_every_row(store, 1.0)

    entry = store.get_or_create_session(_source("new"))

    assert _rewritten(store, 1.0) == {entry.session_key}
    assert _durable(store)[entry.session_key]["session_id"] == entry.session_id


def test_a_new_conversation_leaves_the_mirror_file_alone(open_store, tmp_path):
    store = open_store()
    store.get_or_create_session(_source("one"))
    mirror = tmp_path / "sessions" / "sessions.json"
    before = mirror.stat().st_ino  # an atomic rewrite replaces the file

    store.get_or_create_session(_source("new"))

    assert mirror.stat().st_ino == before


def test_the_first_conversation_of_an_install_writes_the_mirror(open_store, tmp_path):
    entry = open_store().get_or_create_session(_source("one"))

    mirror = json.loads((tmp_path / "sessions" / "sessions.json").read_text())
    assert mirror[entry.session_key]["session_id"] == entry.session_id


def test_a_new_conversation_is_found_again_after_a_restart(open_store):
    store = open_store()
    store.get_or_create_session(_source("one"))
    entry = store.get_or_create_session(_source("new"))
    store._db.close()

    again = open_store().get_or_create_session(_source("new"))

    assert again.session_id == entry.session_id


def test_a_route_the_single_write_could_not_save_is_saved_with_the_whole_index(
    open_store, monkeypatch
):
    store = open_store()
    store.get_or_create_session(_source("one"))

    def _refuse(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(store._db, "save_gateway_routing_entry", _refuse)
    entry = store.get_or_create_session(_source("new"))

    assert _durable(store)[entry.session_key]["session_id"] == entry.session_id


def test_a_full_save_begun_before_a_new_conversation_does_not_drop_it(open_store):
    store = open_store()
    store.get_or_create_session(_source("one"))
    with store._lock:
        data, generation = store._snapshot_routing_locked()

    entry = store.get_or_create_session(_source("new"))
    store._persist_routing_data(data, generation)

    assert entry.session_key in _durable(store)


def test_a_conversation_started_over_still_refreshes_the_mirror(open_store, tmp_path):
    store = open_store()
    first = store.get_or_create_session(_source("one"))

    second = store.get_or_create_session(_source("one"), force_new=True)

    assert second.session_id != first.session_id
    mirror = json.loads((tmp_path / "sessions" / "sessions.json").read_text())
    assert mirror[second.session_key]["session_id"] == second.session_id


# --- a full save -------------------------------------------------------------------------


def test_a_full_save_writes_only_the_routes_that_changed(open_store):
    store = open_store()
    kept = store.get_or_create_session(_source("kept"))
    changed = store.get_or_create_session(_source("changed"))
    _stamp_every_row(store, 1.0)

    with store._lock:
        store._entries[changed.session_key].last_prompt_tokens = 4242
    store._save_entries()

    assert _rewritten(store, 1.0) == {changed.session_key}
    assert _durable(store)[changed.session_key]["last_prompt_tokens"] == 4242
    assert _durable(store)[kept.session_key]["session_id"] == kept.session_id


def test_a_full_save_drops_the_routes_the_index_no_longer_holds(open_store):
    store = open_store()
    kept = store.get_or_create_session(_source("kept"))
    gone = store.get_or_create_session(_source("gone"))

    with store._lock:
        del store._entries[gone.session_key]
    store._save_entries()

    assert set(_durable(store)) == {kept.session_key}


def test_a_full_save_leaves_another_scope_alone(open_store):
    store = open_store()
    store.get_or_create_session(_source("one"))
    store._db.save_gateway_routing_entry("agent:main:other", '{"session_id": "s"}', scope="other")

    store._save_entries()

    assert set(store._db.load_gateway_routing_entries(scope="other")) == {"agent:main:other"}


def test_a_full_save_drops_an_unchanged_route_retired_since(open_store):
    from hermes_state_mutation_retirement import RETIRED_PREFIX

    store = open_store()
    kept = store.get_or_create_session(_source("kept"))
    retired = store.get_or_create_session(_source("retired"))
    store._db._execute_write(
        lambda conn: conn.execute(
            "INSERT INTO state_meta(key, value) VALUES(?, ?)",
            (RETIRED_PREFIX + retired.session_id, json.dumps({"own": True, "retired_at": 1.0})),
        )
    )

    store._save_entries()

    assert set(_durable(store)) == {kept.session_key}


# --- the hourly prune ----------------------------------------------------------------------


def test_the_prune_writes_without_holding_the_index_lock(open_store, monkeypatch):
    """The gateway's loop takes that lock: a slow disk would freeze every conversation."""
    from datetime import datetime, timedelta

    store = open_store()
    old = store.get_or_create_session(_source("old"))
    kept = store.get_or_create_session(_source("kept"))
    with store._lock:
        store._entries[old.session_key].updated_at = datetime.now() - timedelta(days=4)
    free_while_writing = []
    real = store._db.replace_gateway_routing_entries

    def _watched(*args, **kwargs):
        taken = []
        other = threading.Thread(target=lambda: taken.append(store._lock.acquire(timeout=1)))
        other.start()
        other.join()
        free_while_writing.append(taken[0])
        if taken[0]:
            store._lock.release()
        return real(*args, **kwargs)

    monkeypatch.setattr(store._db, "replace_gateway_routing_entries", _watched)

    assert store.prune_old_entries(3) == 1
    assert free_while_writing == [True]
    assert set(_durable(store)) == {kept.session_key}
