# //// Neoffice — added file (no upstream equivalent): maintenance#4095, second path.
"""A task Nora runs on her own recalls the company's memory and stores nothing.

`generate_report` starts `hermes chat -q` for a briefing, a report or a step of a flow. That command is a client: the
agent and its mem0 plugin run in the gateway it talks to, or in a worker interpreter the gateway starts for the task
(the plugin is loaded from the tree when that process starts). The plugin of that process
took the gateway's identity for a process nobody owns, the account of the machine (`uid:<n>`), and every task of
every person shared that one bucket (85 lines on 14.12.2026, prompts of tasks and answers with ERP figures) and
read all of it. An id of the machine's form has no bucket of its own: reads see the company's alone, nothing is
captured or stored. (The caller cannot name the person by the process environment: the plugin reads its secrets
from the profile's scope, not from os.environ; the real chain showed it on 15.12.2026.) A chat of a person, whose
id is theirs, is unchanged.
"""

import json

import pytest

from plugins.memory.mem0 import Mem0MemoryProvider

PERSON = "alice@example.test"
MACHINE = "uid:1000"
COMPANY = "company"


class Backend:
    """The OSS backend, recording what is written and which buckets are read."""

    def __init__(self):
        self.adds, self.reads, self.updates, self.deletes = [], [], [], []

    def add(self, messages, *, user_id, agent_id, infer=False, metadata=None):
        self.adds.append((user_id, [m["content"] for m in messages]))
        return {"event_id": "ev-1"}

    def search(self, query, *, filters, top_k=10, rerank=False):
        self.reads.append(filters["user_id"])
        return []

    def get_all(self, *, filters, page=1, page_size=100):
        self.reads.append(filters["user_id"])
        return {"results": []}

    def update(self, memory_id, text):
        self.updates.append(memory_id)
        return {"ok": True}

    def delete(self, memory_id):
        self.deletes.append(memory_id)
        return {"ok": True}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _provider(gateway_user=MACHINE, **kwargs):
    """A provider as `hermes chat -q` builds it: the gateway's id for the process, the environment as it is."""
    provider = Mem0MemoryProvider()
    provider.initialize("test-session", user_id=gateway_user, **kwargs)
    provider._backend = Backend()
    return provider


def _synced(provider):
    provider.sync_turn("My quarterly report starts with the sales figures", "Noted, sales figures first.")
    thread = getattr(provider, "_sync_thread", None)
    if thread is not None:
        thread.join(timeout=5)
    return provider._backend.adds


def _call(provider, tool, args):
    return json.loads(provider.handle_tool_call(tool, args))


# ── The account of the machine is nobody ─────────────────────────────────────────────


def test_the_account_of_the_machine_has_no_bucket_of_its_own(home):
    provider = _provider()
    assert provider._user_id == MACHINE and provider._ownerless is True
    assert provider._scoped_read_buckets() == [{"user_id": COMPANY}]
    provider.handle_tool_call("mem0_search", {"query": "quarterly report"})
    assert provider._backend.reads == [COMPANY], "a task of nobody must not read the machine's bucket"


def test_the_account_of_the_machine_stores_nothing(home):
    provider = _provider()
    assert _synced(provider) == []
    assert "error" in _call(provider, "mem0_add", {"content": "a fact"})
    assert provider.retain_facts(["a fact"], scope="user") == 0
    assert provider._backend.adds == []


@pytest.mark.parametrize("user_id", ["uid:1000", "uid:0", "uid:65534"])
def test_every_id_of_the_machines_form_is_nobody(home, user_id):
    assert _provider(gateway_user=user_id)._ownerless is True


@pytest.mark.parametrize("user_id", [PERSON, "uid:alice", "uid:", "xuid:1000", "uid:1000x", "company", "hermes-user"])
def test_an_id_that_only_looks_like_it_is_not(home, user_id):
    assert _provider(gateway_user=user_id)._ownerless is False


# ── What a person's chat is, it stays ────────────────────────────────────────────────


def test_a_chat_of_a_person_captures_and_stores_as_before(home):
    provider = _provider(gateway_user=PERSON)
    captured = _synced(provider)
    assert [user for user, _ in captured] == [PERSON], "the turn is captured, in the person's own bucket"
    assert "error" not in _call(provider, "mem0_add", {"content": "I like the report on Mondays"})
    assert provider._scoped_read_buckets() == [{"user_id": PERSON}, {"user_id": COMPANY}]
