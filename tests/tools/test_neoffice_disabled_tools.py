# //// Neoffice — added file (no upstream equivalent)
"""``agent.disabled_tools`` holds for the whole life of a session.

The list is applied when an agent is built. A compaction, a server that connects late and a resumed
session each rebuild the tool list, and none of them may give a disabled tool back (2026-12-16: after
a compaction an agent got back the ten tools it had been denied, about 4 000 tokens on every call).
"""

import os
import types
from pathlib import Path

import pytest

from agent.agent_init import _load_tools
from tools import mcp_tool_agent
from tools import registry as registry_mod

CONFIG = "agent:\n  disabled_tools:\n    - kanban_create\n    - skills_list\n"


def _tool(name):
    return {"type": "function", "function": {"name": name, "description": "", "parameters": {}}}


def _names(agent):
    return [entry["function"]["name"] for entry in agent.tools]


@pytest.fixture
def served(monkeypatch):
    """The names the registry holds and ``get_tool_definitions`` resolves; a test may add to them."""
    import model_tools

    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(CONFIG)
    names = ["read_file", "kanban_create", "skills_list"]

    def entries():
        return [types.SimpleNamespace(name=n, schema=_tool(n)["function"]) for n in names]

    monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **kw: [_tool(n) for n in names])
    monkeypatch.setattr(registry_mod.registry, "get_all_entries", entries, raising=False)
    monkeypatch.setattr(registry_mod.registry, "get_entry",
                        lambda name, **kw: next((e for e in entries() if e.name == name), None), raising=False)
    return names


def _built_agent():
    agent = types.SimpleNamespace(quiet_mode=True, platform=None, enabled_toolsets=None)
    _load_tools(agent, None, None)
    return agent


def test_an_agent_is_built_without_the_disabled_tools(served):
    agent = _built_agent()

    assert _names(agent) == ["read_file"]
    assert agent.valid_tool_names == {"read_file"}


def test_a_compaction_does_not_give_a_disabled_tool_back(served):
    agent = _built_agent()

    added = mcp_tool_agent.refresh_agent_mcp_tools(agent, content_aware=True)

    assert added == set()
    assert _names(agent) == ["read_file"]
    assert agent.valid_tool_names == {"read_file"}


def test_a_server_that_connects_late_brings_only_its_own_tools(served, monkeypatch):
    agent = _built_agent()
    served.append("mcp__late__lookup")
    monkeypatch.setattr(registry_mod.registry, "_generation", registry_mod.registry._generation + 1)

    added = mcp_tool_agent.refresh_agent_mcp_tools(agent, preserve_prefix=True)

    assert added == {"mcp__late__lookup"}
    assert _names(agent) == ["read_file", "mcp__late__lookup"]


def test_a_resumed_session_drops_a_disabled_tool_its_saved_list_holds(served):
    agent = _built_agent()

    mcp_tool_agent.restore_agent_tool_prefix(agent, ["read_file", "kanban_create"])

    assert _names(agent) == ["read_file"]
    assert agent.valid_tool_names == {"read_file"}
