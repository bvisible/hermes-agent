"""//// Neoffice — added file (no upstream equivalent). A start with nothing queued resolves no routing entry.

The recovery of native sessions resolved the logical owner of every routing entry in each served profile's store, on the event
loop, before it looked at what waited. A long routing index then held the loop past its liveness watchdog, which killed the
gateway in the middle of its start (16.12.2026). What waits is still bound as before."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway import run_runtime


def _start(waiting):
    """(what was resolved, what was bound, the outcome) of one profile's recovery over three routes and one without origin."""
    routes = [SimpleNamespace(session_id=f"s{n}", origin=f"chat-{n}") for n in range(3)]
    routes.append(SimpleNamespace(session_id="s9", origin=None))
    resolved, bound = [], []

    def logical_owner(session_id):
        resolved.append(session_id)
        return {"s1": "root-1"}.get(session_id, session_id)

    async def recover_native_sessions(bindings):
        bound.extend(bindings)
        return {owner: "ready" for owner, _origin, _adapter in bindings}

    authority = SimpleNamespace(
        profile_id="p", sessions={}, logical_owner=logical_owner, recover_native_sessions=recover_native_sessions,
        db=SimpleNamespace(_read_all=lambda *_a: [{"target_session_id": sid} for sid in waiting]))
    runner = SimpleNamespace(session_store=SimpleNamespace(list_sessions=lambda: list(routes)),
                             _adapter_for_source=lambda origin: f"adapter of {origin}")
    outcome = asyncio.run(run_runtime.recover_profile_native_sessions(runner, authority))
    return resolved, bound, outcome


@pytest.fixture(autouse=True)
def _no_scope_and_no_detached(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr("gateway.session_authorities.owner_scope", lambda authority: nullcontext())
    monkeypatch.setattr("gateway.session_detached.recover_detached_sessions", lambda authority, left: sorted(left))


def test_nothing_waiting_resolves_no_route():
    resolved, bound, outcome = _start([])
    assert resolved == [], "every route was resolved at each start, for nothing"
    assert bound == [] and outcome == {}


def test_what_waits_is_bound_to_its_route_as_before():
    resolved, bound, outcome = _start(["root-1", "gone"])
    assert resolved == ["s0", "s1", "s2"]
    assert bound == [("root-1", "chat-1", "adapter of chat-1")]
    assert outcome == {"root-1": "ready", "gone": "detached"}
