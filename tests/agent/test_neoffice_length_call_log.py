# //// Neoffice — added file (no upstream equivalent): what the fork keeps of a call that ends `length`
# //// (neoffice-maintenance#3126)
"""Two cards of the accounting exam waited 104 and 134 s on a second model call that ended ``length``; the agent log
holds « API call #1 » and nothing of that call. Upstream sends a ``length`` response to recover_from_truncation BEFORE
record_response_usage, so it is neither counted nor written, and the retries of a truncated tool call (up to four, with
a relaxed output cap) write to the terminal only. The fork now writes one line of counts per such call, in the format of
the « API call #N » line, and nothing else changes.

The real agent loop with its provider faked, the real truncation recovery. The line holds counts and tool names, never a
prompt, an argument or a content; and the whole result of the turn is the same with it and without it.
"""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.agent.test_tool_call_guardrail_runtime import _make_agent, _mock_response, _mock_tool_call

TOOL = "mcp__neoffice_wiki__wiki_search"
QUESTION = "SECRET-QUESTION-xyz: how should the private share of a dwelling be booked?"
CUT_ARGS = '{"query": "SECRET-ARG-xyz ' + "very long " * 40  # a JSON object that never closes
LINE = re.compile(r"API call #\d+ ended on length: .*")


def _length_response(*, tool=True, content="", usage=(24319, 4096)):
    """A ``length`` response: a tool call whose arguments are cut (or a cut text), with or without a usage block."""
    calls = [_mock_tool_call(TOOL, CUT_ARGS)] if tool else None
    message = SimpleNamespace(content=content, tool_calls=calls)
    counts = (SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=sum(usage))
              if usage else None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length")],
                           model="test/model", usage=counts)


def _run(responses, *, question=QUESTION):
    """The real loop over these provider responses; returns the turn's result, the agent and its call count."""
    agent = _make_agent(TOOL, max_iterations=10)
    agent._disable_streaming = True
    agent._ensure_primary_openai_client = lambda *, reason: agent.client
    agent.client.chat.completions.create.side_effect = responses
    with (
        patch("model_tools.handle_function_call", return_value="{}"),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation(question)
    return result, agent, agent.client.chat.completions.create.call_count


def _lines(caplog):
    return [m.group(0) for r in caplog.records if (m := LINE.search(r.getMessage()))]


@pytest.fixture(autouse=True)
def _capture(caplog):
    caplog.set_level(logging.DEBUG, logger="agent.conversation_loop")


def test_a_cut_tool_call_is_written_on_every_attempt_with_its_counts(caplog):
    """The original call and its four retries: five lines, the output at the relay's cap each time, the arguments
    never whole, the retries counted, and the limit sent (none, then the relaxed one) on each."""
    result, _agent, calls = _run([_length_response() for _ in range(5)])
    lines = _lines(caplog)
    assert calls == 5 and len(lines) == 5, lines
    for attempt, line in enumerate(lines):
        assert "in=24319 out=4096" in line and f"tools={TOOL}" in line, line
        assert "tool_calls=1 args_read=0" in line and f"tool_call_retries={attempt}/4 text_continuations=0" in line, line
    assert "limit_sent=none" in lines[0], "the first call sent no output limit"
    assert all(re.search(r"limit_sent=\d+", line) for line in lines[1:]), "a retry sends the relaxed limit"
    assert result["completed"] is False and "truncated" in str(result.get("failure_reason") or result), result


def test_a_call_without_a_usage_block_says_so(caplog):
    _run([_length_response(usage=None) for _ in range(5)])
    assert all("in=? out=?" in line for line in _lines(caplog)) and len(_lines(caplog)) == 5


def test_a_cut_text_is_written_with_no_tool_call(caplog):
    _run([_length_response(tool=False, content="SECRET-PARTIAL-xyz " * 50) for _ in range(8)])
    lines = _lines(caplog)
    assert lines and all("tool_calls=0 args_read=0 tools=none" in line for line in lines), lines
    assert "text_continuations=0" in lines[0]


def test_the_line_holds_no_text_a_prompt_an_argument_or_a_content(caplog):
    """What the line says is counts and tool names: the question, the cut arguments and the partial text of the run are
    nowhere in it (other log lines of the loop are upstream's own and not this test's business)."""
    _run([_length_response() for _ in range(5)])
    _run([_length_response(tool=False, content="SECRET-PARTIAL-xyz " * 50) for _ in range(8)])
    written = "\n".join(_lines(caplog))
    assert written.count("ended on length") >= 6
    for secret in ("SECRET-QUESTION", "SECRET-ARG", "SECRET-PARTIAL", "very long", "You are helpful", "private share"):
        assert secret not in written, secret
    assert set(re.findall(r"(\w+)=", written)) == {
        "model", "provider", "in", "out", "latency", "limit_sent", "tool_calls", "args_read", "tools",
        "tool_call_retries", "text_continuations"}, "only the named counts"


def test_a_call_that_ends_normally_writes_no_such_line(caplog):
    _run([_mock_response(content="the answer", finish_reason="stop")])
    assert _lines(caplog) == []


def _stable(result):
    """What a turn answered, failed on and left in its messages, without what differs between two runs of the same turn
    (turn ids, timestamps, the random ids of the faked tool calls)."""
    keys = ("final_response", "completed", "partial", "failed", "error", "api_calls", "failure_reason",
            "turn_exit_reason", "interrupted", "retryable")
    shown = {k: result.get(k) for k in keys}
    shown["messages"] = [
        {"role": m.get("role"), "content": m.get("content"),
         "tool_calls": [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]}
        for m in result.get("messages", [])
    ]
    return json.dumps(shown, default=str, sort_keys=True)


@pytest.mark.parametrize("tool", [True, False], ids=["a-cut-tool-call", "a-cut-text"])
def test_the_whole_result_of_the_turn_is_the_same_with_the_line_and_without_it(tool):
    """Nothing but the line changes: the result, the final answer, the failure, the calls and the messages."""
    responses = lambda: [_length_response(tool=tool, content="partial " * 20) for _ in range(8)]  # noqa: E731
    with_line, _a, calls_with = _run(responses())
    with patch("agent.turn_response_check.neoffice_log_length_call", lambda *a, **k: None):
        without_line, _b, calls_without = _run(responses())
    assert calls_with == calls_without
    assert _stable(with_line) == _stable(without_line)


def test_a_line_that_cannot_be_written_does_not_fail_the_turn(caplog):
    """The line reads the response with its own helper: when that fails, no line, and the turn goes on as it does."""
    with_line, _a, _n = _run([_length_response() for _ in range(5)])
    caplog.clear()
    with patch("agent.turn_truncation._neoffice_arguments_read", side_effect=RuntimeError("unreadable")):
        broken, _b, calls = _run([_length_response() for _ in range(5)])
    assert calls == 5 and _lines(caplog) == []
    assert _stable(broken) == _stable(with_line)
