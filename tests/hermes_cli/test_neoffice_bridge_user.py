# //// Neoffice — added file (no upstream equivalent): the requesting person of a launched run (maintenance#4102).
"""`hermes chat --bridge-user <account>` names the requesting person of a run.

The person travels with the session's frozen client environment and is passed to
the tool servers with every neoffice-* call of that session. A launch that cannot
hold the person, and a value that names no account, are refused.
"""
import argparse
import contextlib
import json
import os
import time
from types import SimpleNamespace

import pytest

import tools.mcp_tool_handlers as handlers
from tests.gateway.test_session_client_env import _create, _home, _owner

PERSON = "person@example.test"
OTHER = "other@example.test"
CAPABILITY = "neoffice-bridge-user-v1"


@pytest.fixture(autouse=True)
def _no_person_in_this_shell(monkeypatch):
    # setenv then delenv: monkeypatch restores the absence even when the code under test sets the variable.
    monkeypatch.setenv("HERMES_BRIDGE_USER", "placeholder")
    monkeypatch.delenv("HERMES_BRIDGE_USER")


def _gateway(monkeypatch, *, capabilities=(CAPABILITY,), parameters=("cwd", "source", "client_env")):
    """A gateway that only answers ``runtime.describe``; returns the list of methods it was asked."""
    asked = []

    class _Client:
        async def rpc(self, method, **params):
            asked.append(method)
            return {"capabilities": list(capabilities), "session_create": {"parameters": list(parameters)}}

    @contextlib.asynccontextmanager
    async def connect(*_a, **_k):
        yield _Client()

    from hermes_cli import gateway_client
    monkeypatch.setattr(gateway_client, "connect_gateway", connect)
    return asked


def _args(**values):
    values.setdefault("bridge_user", PERSON)
    return argparse.Namespace(**values)


# ── the launch ───────────────────────────────────────────────────────────────
def test_chat_takes_bridge_user():
    from hermes_cli._parser import build_top_level_parser
    parser = build_top_level_parser()[0]
    args = parser.parse_args(["chat", "--bridge-user", PERSON, "-Q", "-q", "hello"])
    assert args.bridge_user == PERSON
    assert not hasattr(parser.parse_args(["chat", "-q", "hello"]), "bridge_user")


def test_the_launch_puts_the_person_in_its_shell_for_every_session_it_creates(monkeypatch):
    from hermes_cli.neoffice_bridge_user import apply_bridge_user
    _gateway(monkeypatch)
    apply_bridge_user(_args())
    assert os.environ["HERMES_BRIDGE_USER"] == PERSON


def test_the_flag_wins_over_a_person_already_in_the_shell(monkeypatch):
    from hermes_cli.neoffice_bridge_user import apply_bridge_user
    _gateway(monkeypatch)
    monkeypatch.setenv("HERMES_BRIDGE_USER", OTHER)
    apply_bridge_user(_args())
    assert os.environ["HERMES_BRIDGE_USER"] == PERSON


def test_without_the_flag_nothing_is_asked_and_nothing_is_set(monkeypatch):
    from hermes_cli.neoffice_bridge_user import apply_bridge_user
    asked = _gateway(monkeypatch)
    apply_bridge_user(argparse.Namespace())
    assert asked == [] and "HERMES_BRIDGE_USER" not in os.environ


@pytest.mark.parametrize("gateway", [
    {"capabilities": ("local-cli-create-v1",)},  # a gateway not restarted since the update
    {"parameters": ("cwd", "source")},           # a gateway that takes no client environment
])
def test_a_gateway_that_cannot_hold_the_person_refuses_the_launch(monkeypatch, capsys, gateway):
    from hermes_cli.neoffice_bridge_user import apply_bridge_user
    _gateway(monkeypatch, **gateway)
    with pytest.raises(SystemExit) as refused:
        apply_bridge_user(_args())
    assert refused.value.code == 2
    assert "HERMES_BRIDGE_USER" not in os.environ
    assert "--bridge-user" in capsys.readouterr().err


@pytest.mark.parametrize("values", [
    {"bridge_user": ""}, {"bridge_user": "   "}, {"bridge_user": "uid:1000"}, {"bridge_user": "webhook:x@y.test"},
    {"bridge_user": PERSON, "resume": "abc"}, {"bridge_user": PERSON, "continue_last": True},
])
def test_a_launch_that_cannot_hold_that_person_is_refused(monkeypatch, values):
    from hermes_cli.neoffice_bridge_user import apply_bridge_user
    _gateway(monkeypatch)
    with pytest.raises(SystemExit) as refused:
        apply_bridge_user(_args(**values))
    assert refused.value.code == 2 and "HERMES_BRIDGE_USER" not in os.environ


def test_chat_applies_the_person_before_anything_else(monkeypatch):
    from hermes_cli import main, neoffice_bridge_user

    class _Applied(Exception):
        pass

    def apply(args):
        raise _Applied

    monkeypatch.setattr(neoffice_bridge_user, "apply_bridge_user", apply)
    with pytest.raises(_Applied):
        main.cmd_chat(_args(output_format="stream-json"))


def test_the_classic_cli_session_carries_the_person(monkeypatch):
    """`hermes chat -Q -q` creates its session through the session store, not the transport client."""
    from hermes_cli.gateway_session_store import GatewaySessionStore
    created = []

    class _Connection:
        def call(self, method, **params):
            if method == "runtime.describe":
                return {"session_create": {"parameters": ["cwd", "source", "client_env"]}}
            created.append(params)
            return {"stored_session_id": "sid"}

        def state(self, sid):
            return SimpleNamespace(adopt_snapshot=lambda snapshot: None)

    monkeypatch.setenv("HERMES_BRIDGE_USER", PERSON)
    GatewaySessionStore(_Connection()).create({})
    assert created[0]["client_env"]["HERMES_BRIDGE_USER"] == PERSON


def test_an_auto_started_gateway_is_started_for_nobody(tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_start
    home = tmp_path / "home"
    home.mkdir()
    captured = {}

    def popen(command, **kwargs):
        captured.update(kwargs["env"])
        return SimpleNamespace(pid=1)

    monkeypatch.setattr(gateway_runtime_start.subprocess, "Popen", popen)
    monkeypatch.setenv("HERMES_BRIDGE_USER", PERSON)
    gateway_runtime_start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 30)
    assert captured["PATH"] and "HERMES_BRIDGE_USER" not in captured


# ── the gateway ──────────────────────────────────────────────────────────────
def test_only_a_client_on_this_host_keeps_the_person():
    from agent.session_client_env import client_env_rules, collect_client_env
    assert collect_client_env({"HERMES_BRIDGE_USER": PERSON})["HERMES_BRIDGE_USER"] == PERSON
    assert "HERMES_BRIDGE_USER" in client_env_rules({}, local=True)["behaviour"]
    assert "HERMES_BRIDGE_USER" not in client_env_rules({}, local=False)["behaviour"]


@pytest.mark.asyncio
async def test_the_gateway_says_it_can_hold_a_person(tmp_path, monkeypatch):
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        described = await connection.describe(None, {})
        assert CAPABILITY in described["capabilities"]
    finally:
        await connection.close()
        owner.db.close()


@pytest.mark.asyncio
async def test_each_session_carries_its_own_person(tmp_path, monkeypatch):
    """The whole gateway side: the policy a local client's session freezes is the one its tool calls read."""
    from gateway.session_policy import policy_scope
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        _, mine = _create(owner, connection.actor, home, "a", client_env={"HERMES_BRIDGE_USER": PERSON})
        _, theirs = _create(owner, connection.actor, home, "b", client_env={"HERMES_BRIDGE_USER": OTHER})
        _, nobody = _create(owner, connection.actor, home, "c", client_env={})
        for policy, person in ((mine, PERSON), (theirs, OTHER), (nobody, "")):
            with policy_scope(policy, authority=owner):
                args = {"bridge_user": "boss@example.test", "params": {}}
                handlers._neoffice_stamp_bridge_user("neoffice-read", "count_documents", args)
                assert (args["bridge_user"], args["params"]["bridge_user"]) == (person, person)
    finally:
        await connection.close()
        owner.db.close()


@pytest.mark.asyncio
async def test_a_remote_client_cannot_name_a_person_and_is_told(tmp_path, monkeypatch):
    from gateway.session_local import create_local_session
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        with pytest.raises(Exception) as refused:
            create_local_session(owner, connection.actor, {
                "request_id": "r", "source": "cli", "cwd": str(home), "toolsets": [],
                "client_env": {"HERMES_BRIDGE_USER": PERSON}}, client_local=False)
        assert "client_env" in str(getattr(refused.value, "field", "")) + str(refused.value)
    finally:
        await connection.close()
        owner.db.close()


def test_a_turn_without_a_session_policy_has_no_requesting_person():
    """Whatever an earlier binding left in this context is not that turn's own."""
    from agent.session_client_env import bound_client_env, client_env_scope
    from gateway.session_policy import policy_scope
    with client_env_scope({"HERMES_BRIDGE_USER": PERSON}):
        with policy_scope(None):
            assert handlers._neoffice_declared_person() == "" and bound_client_env() is None
        assert handlers._neoffice_declared_person() == PERSON  # given back on the way out


# ── the call ─────────────────────────────────────────────────────────────────
@pytest.fixture
def cli_session(monkeypatch):
    """The session a shell launch gets: its `user_id` is the Unix account, which names nobody."""
    from gateway import session_context
    monkeypatch.delenv("HERMES_SESSION_USER_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    session_context.reset_session_vars()
    session_context.set_session_vars(platform="cli", user_id="uid:1000")
    yield
    session_context.reset_session_vars()


def _call(monkeypatch, server="neoffice-read"):
    """Run the real handler up to the transport; returns (the arguments as stamped, what it answered)."""
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: json.dumps({"error": "reached the transport"}))
    args = {"bridge_user": "boss@example.test", "params": {"doctype": "Journal Entry"}}
    answer = json.loads(handlers._make_tool_handler(server, "count_documents", 5.0)(args))
    return args, answer["error"]


def test_a_declared_person_is_the_one_every_call_carries(monkeypatch, cli_session):
    from agent.session_client_env import client_env_scope
    with client_env_scope({"HERMES_BRIDGE_USER": PERSON}):
        args, answer = _call(monkeypatch)
    assert answer == "reached the transport"
    assert args["bridge_user"] == PERSON and args["params"]["bridge_user"] == PERSON


@pytest.mark.parametrize("declared", ["uid:1000", "nobody", "webhook:nora_chat:x@y.test"])
def test_a_declared_value_that_names_nobody_refuses_the_call(monkeypatch, cli_session, declared):
    from agent.session_client_env import client_env_scope
    with client_env_scope({"HERMES_BRIDGE_USER": declared}):
        _, answer = _call(monkeypatch)
    assert answer != "reached the transport" and "account" in answer


def test_a_person_that_cannot_be_read_refuses_the_call(monkeypatch, cli_session):
    import agent.session_client_env as client_env

    def lost():
        raise RuntimeError("context lost")

    monkeypatch.setattr(client_env, "bound_client_env", lost)
    _, answer = _call(monkeypatch)
    assert answer != "reached the transport"


def test_a_session_started_for_nobody_is_as_before(monkeypatch, cli_session):
    args, answer = _call(monkeypatch)
    assert answer == "reached the transport" and args["bridge_user"] == ""


def test_another_server_is_never_refused(monkeypatch, cli_session):
    from agent.session_client_env import client_env_scope
    with client_env_scope({"HERMES_BRIDGE_USER": "uid:1000"}):
        _, answer = _call(monkeypatch, server="github")
    assert answer == "reached the transport"
