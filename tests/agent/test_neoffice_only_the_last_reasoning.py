# //// Neoffice — added file (no upstream equivalent): only the last assistant turn replays its reasoning (#4122).
"""On a tool loop, every earlier turn's reasoning was sent back at each call and filled half the context window. The
request now carries the reasoning of the last assistant turn only; the stored conversation keeps everything, a provider
that requires the field on every turn keeps it, and native adapters are left alone."""
from __future__ import annotations

import copy

from agent.message_sanitization import stale_thinking_reaches_wire
from agent.turn_context import build_api_messages
from run_agent import AIAgent


def _agent(provider="custom", model="local-model", base_url="http://inference.invalid/v1", api_mode="chat_completions"):
    agent = object.__new__(AIAgent)
    agent.provider, agent.model, agent.base_url, agent.api_mode = provider, model, base_url, api_mode
    agent.ephemeral_system_prompt = None
    agent._current_turn_timestamp = 10_000.0
    agent._compression_warning = None
    agent._should_sanitize_tool_calls = lambda: False
    return agent


def _turn(number, **reasoning):
    call = {"id": f"c{number}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call], **reasoning},
        {"role": "tool", "tool_call_id": f"c{number}", "content": f"result {number}"},
    ]


def _history():
    return ([{"role": "user", "content": "the task"}]
            + _turn(1, reasoning_content="first thought", reasoning="first thought")
            + _turn(2, reasoning="second thought")
            + _turn(3, reasoning_content="third thought", reasoning="third thought"))


def _sent(agent, history):
    request, _ = build_api_messages(
        agent, history, current_turn_user_idx=0, ext_prefetch_cache="", plugin_user_context="", moa_config=None,
        active_system_prompt="system",
    )
    return [message for message in request if message["role"] == "assistant"]


def _thoughts(message):
    return [message[key] for key in ("reasoning_content", "reasoning", "reasoning_details") if message.get(key)]


def test_only_the_last_turn_replays_its_reasoning():
    turns = _sent(_agent(), _history())

    assert [_thoughts(turn) for turn in turns[:-1]] == [[], []]
    assert "third thought" in _thoughts(turns[-1])
    assert [turn["tool_calls"][0]["id"] for turn in turns] == ["c1", "c2", "c3"]


def test_the_stored_conversation_keeps_every_thought():
    history = _history()
    before = copy.deepcopy(history)

    _sent(_agent(), history)

    for message, original in zip(history, before):
        for key in ("reasoning_content", "reasoning", "content", "tool_calls"):
            assert message.get(key) == original.get(key)


def test_a_last_turn_that_did_not_think_brings_no_earlier_thought_back():
    turns = _sent(_agent(), _history() + _turn(4))

    assert [_thoughts(turn) for turn in turns] == [[], [], [], []]


def test_a_provider_that_wants_the_field_on_every_turn_keeps_it():
    turns = _sent(_agent(provider="deepseek", model="deepseek-v4", base_url="https://api.deepseek.com/v1"), _history())

    assert all(turn.get("reasoning_content") for turn in turns)


def test_a_native_adapter_is_left_to_rebuild_its_own_blocks():
    details = [{"type": "thinking", "thinking": "signed", "signature": "s"}]
    history = [{"role": "user", "content": "the task"}] + _turn(1, reasoning_details=details) + _turn(2)

    turns = _sent(_agent(provider="anthropic", model="claude", base_url="https://api.anthropic.com",
                         api_mode="anthropic_messages"), history)

    assert turns[0].get("reasoning_details") == details


def test_the_compaction_estimate_charges_what_is_sent():
    """The trigger and the tail walk ask this one predicate: earlier thoughts that are not sent must not be priced, or
    the session is summarised long before its window is full."""
    assert not stale_thinking_reaches_wire("chat_completions", "custom", "local-model", "http://inference.invalid/v1")
    assert stale_thinking_reaches_wire("chat_completions", "deepseek", "deepseek-v4", "https://api.deepseek.com/v1")
