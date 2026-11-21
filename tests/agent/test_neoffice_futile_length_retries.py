# //// Neoffice — added file (no upstream equivalent): a truncated tool call is not re-run when the retry changed
# //// nothing (neoffice-maintenance#3195)
"""Two cards of the accounting exam waited 104 and 134 s on a call that ended ``length``: upstream re-runs a cut tool
call up to four times with a raised max_tokens, and behind a relay that caps the output at 4096 tokens whatever is asked
(measured under #3126, cause in #3206) every retry generated the same cut again, five generations in all. With the
profile key ``tool_loop_guardrails.neoffice_stop_futile_length_retries`` a retry that ends cut at exactly the output count
of the call just before it, while the limit it was sent is above that count, ends the retries: two generations in place
of five, the same ending. Everything else (a count that differs, no usage block, a limit at the count, the key off) is as
upstream. The rule holds for every turn of a profile (cards, chat, sub-agents): a cut call costs the same time anywhere.

The real agent loop with its provider faked, the real truncation recovery and guardrail configuration.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import turn_truncation
from agent.tool_guardrails import ToolCallGuardrailConfig
from tests.agent.test_neoffice_length_call_log import QUESTION, TOOL, _length_response, _stable
from tests.agent.test_tool_call_guardrail_runtime import _make_agent, _mock_response, _mock_tool_call

KEY = "neoffice_stop_futile_length_retries"
STOP = re.compile(r"the truncated tool call is not re-run.*")


def _cut(out=4096, **kw):
    return _length_response(usage=(24319, out), **kw)


def _whole_call():
    """A tool call whose arguments close: what a retry that worked returns."""
    return _mock_response(content="", finish_reason="tool_calls", tool_calls=[_mock_tool_call(TOOL, "{}")])


def _answer():
    return _mock_response(content="the answer", finish_reason="stop")


def _agent(*, key=True, guardrails=None, limit=None):
    """The real agent with the key set as given (``None``: absent); ``limit`` fixes the output limit the loop reports."""
    settings = dict(guardrails or {})
    if key is not None:
        settings[KEY] = key
    agent = _make_agent(TOOL, max_iterations=10, config={"tool_loop_guardrails": settings})
    agent._disable_streaming = True
    agent._ensure_primary_openai_client = lambda *, reason: agent.client
    if limit is not None:
        agent._requested_output_cap_from_api_kwargs = lambda api_kwargs: limit
    return agent


def _play(agent, *turns):
    """Each turn (a list of provider responses) on the same agent; returns the results and the calls of each turn."""
    results, calls = [], []
    with (
        patch("model_tools.handle_function_call", return_value="{}"),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        for responses in turns:
            before = agent.client.chat.completions.create.call_count
            agent.client.chat.completions.create.side_effect = responses
            results.append(agent.run_conversation(QUESTION))
            calls.append(agent.client.chat.completions.create.call_count - before)
    return results, calls


def _run(responses, *, key=True, guardrails=None, limit=None):
    """The real loop over these provider responses; returns the result, the agent and the calls."""
    agent = _agent(key=key, guardrails=guardrails, limit=limit)
    results, calls = _play(agent, responses)
    return results[0], agent, calls[0]


def _stops(caplog):
    return [m.group(0) for r in caplog.records if (m := STOP.search(r.getMessage()))]


@pytest.fixture(autouse=True)
def _capture(caplog):
    caplog.set_level(logging.DEBUG, logger="agent.turn_truncation")


def test_two_cuts_at_the_same_count_with_a_raised_limit_end_the_retries(caplog):
    """The original call and its first retry both end at 4096 (the relay's cap), the retry sent a raised limit: the
    turn ends after TWO calls, as a refused tool call, with the line that says why."""
    result, _agent_, calls = _run([_cut() for _ in range(5)])
    assert calls == 2, calls
    assert result["completed"] is False and result.get("failure_reason") == "truncated", result
    stops = _stops(caplog)
    assert len(stops) == 1 and "out=4096" in stops[0], stops
    assert re.search(r"limit_sent=\d+", stops[0]) and "tool_call_retries=1/4" in stops[0], stops


def test_the_ending_is_the_one_of_the_fourth_retry_only_sooner():
    """What the turn answers, how it fails and what it leaves in its messages are those of the five-call turn."""
    stopped, _a, calls_on = _run([_cut() for _ in range(5)], key=True)
    whole, _b, calls_off = _run([_cut() for _ in range(5)], key=False)
    assert (calls_on, calls_off) == (2, 5)

    def left(result):
        return {k: v for k, v in json.loads(_stable(result)).items() if k != "api_calls"}

    assert left(stopped) == left(whole)


def test_counts_that_differ_are_the_raised_limit_playing_and_the_retries_go_on():
    """A retry that comes back longer than the call before it: the raised limit worked, nothing stops (five calls)."""
    result, _agent_, calls = _run([_cut(out) for out in (3000, 3500, 4000, 4500, 5000)])
    assert calls == 5 and result.get("failure_reason") == "truncated"


def test_a_cut_then_another_cut_at_another_count_then_a_whole_call_goes_on_as_without_the_key():
    """The case the criterion protects: the call is cut at X, the retry at Y (not X), the next retry is whole. The
    condition is evaluated on the second cut and is false: the card goes on exactly as without the key."""

    def chain():
        return [_cut(4096), _cut(3000), _whole_call(), _answer()]

    on, _a, calls_on = _run(chain(), key=True)
    off, _b, calls_off = _run(chain(), key=False)
    assert calls_on == calls_off == 4
    assert _stable(on) == _stable(off) and on["completed"] is True


def test_the_one_chain_the_key_loses_is_two_cuts_at_the_same_count_then_a_whole_call():
    """The price, written down: a retry that would have worked after two cuts at the same count is not made. A further
    generation is stochastic, so the stop is a bet that the cap is not the limit sent; the measure of the plan (a card
    graded right must not be lost) is what counts the bets lost, and one is enough to switch the key off."""

    def chain():
        return [_cut(4096), _cut(4096), _whole_call(), _answer()]

    on, _a, calls_on = _run(chain(), key=True)
    off, _b, calls_off = _run(chain(), key=False)
    assert (calls_on, calls_off) == (2, 4)
    assert on["completed"] is False and off["completed"] is True


def test_without_a_usage_block_or_with_a_zero_count_nothing_stops():
    for usage in (None, (24319, 0)):
        _result, _agent_, calls = _run([_length_response(usage=usage) for _ in range(5)])
        assert calls == 5, (usage, calls)


@pytest.mark.parametrize(
    "limit, calls",
    [(4095, 5), (4096, 5), (4097, 2)],
    ids=["under-the-count", "at-the-count", "one-above-the-count"],
)
def test_the_limit_sent_must_be_strictly_above_the_count(limit, calls):
    """At the count the limit sent is what may have cut (raising it again may still help); one above, it cannot be."""
    _result, _agent_, played = _run([_cut(4096) for _ in range(5)], limit=limit)
    assert played == calls, (limit, played)


def test_a_text_call_between_two_cuts_is_not_the_call_right_before():
    """The two cuts of a tool call at the same count are not consecutive (a cut text came between): no stop."""
    responses = [_cut(), _cut(tool=False, content="partial " * 20), _cut(), _cut(), _cut(), _cut(), _cut()]
    _result, _agent_, calls = _run(responses)
    assert calls >= 4, calls


def test_a_count_left_by_another_turn_never_serves_this_one():
    """The record lives on the agent. Turn A ends after one cut, leaving (its turn, 0 retries, 4096). In turn B the first
    cut cannot be read (the write of its record is skipped), the retry cuts at 4096 again: it must not be compared with
    turn A's record, so the stop comes one retry later, at the third call."""
    unreadable = SimpleNamespace(prompt_tokens=24319, completion_tokens=4096, total_tokens=28415)
    first = _cut()
    first.usage = unreadable
    real = turn_truncation._neoffice_usage_counts

    def counts(agent, response):
        if getattr(response, "usage", None) is unreadable:
            raise RuntimeError("the usage block cannot be read")
        return real(agent, response)

    with patch.object(turn_truncation, "_neoffice_usage_counts", counts):
        _results, calls = _play(_agent(), [_cut(4096), _whole_call(), _answer()], [first, _cut(4096), _cut(4096)])
    assert calls == [3, 3], calls


def test_the_key_off_changes_nothing_and_writes_nothing_to_the_agent(caplog):
    """Absent, false, 0 and "0" are the same: five calls, no stop line, nothing set on the agent."""
    for key in (None, False, 0, "0"):
        result, agent, calls = _run([_cut() for _ in range(5)], key=key)
        assert calls == 5 and result.get("failure_reason") == "truncated", key
        assert not hasattr(agent, "_neoffice_length_seen") and _stops(caplog) == [], key


# the whole result of that turn on the parent of this commit (the five calls, key absent), computed there and pinned here
PARENT_DIGEST = "356f8838e45c2592c7c0d85c51369aad5353c5c8efcf309e8f04fcc7b494b846"


def test_the_whole_result_of_the_key_off_turn_is_the_one_of_the_parent():
    """The value, not one field: the digest of what the five-call turn answered and left is the parent's."""
    off, _a, calls = _run([_cut() for _ in range(5)], key=None)
    assert calls == 5
    assert hashlib.sha256(_stable(off).encode()).hexdigest() == PARENT_DIGEST


def test_the_stop_line_holds_counts_only(caplog):
    _run([_cut() for _ in range(5)])
    written = "\n".join(_stops(caplog))
    assert written
    for secret in ("SECRET-QUESTION", "SECRET-ARG", "very long", "private share", TOOL):
        assert secret not in written, secret
    assert set(re.findall(r"(\w+)=", written)) == {"out", "limit_sent", "tool_call_retries"}


@pytest.mark.parametrize(
    "value, expected",
    [(None, False), (False, False), ("0", False), ("false", False), (True, True), ("true", True), (1, True)],
)
def test_the_key_is_read_like_the_other_guardrail_flags(value, expected):
    data = {} if value is None else {KEY: value}
    assert getattr(ToolCallGuardrailConfig.from_mapping(data), KEY) is expected
