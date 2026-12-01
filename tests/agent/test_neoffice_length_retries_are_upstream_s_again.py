# //// Neoffice — added file (no upstream equivalent): the stop of futile length retries is retired, a truncated tool call is
# //// re-run as upstream does (neoffice-maintenance#3206, #3195)
"""From 21.11 to 01.12.2026 the profile key ``tool_loop_guardrails.neoffice_stop_futile_length_retries`` ended the retries
of a truncated tool call when a retry came back cut at the same output count with a raised limit: behind the relay that
capped every answer at 4096 tokens, the raised limit never played (#3195). The key was never set at a client. The relay now
serves the poles up to 8192 tokens when they ask for more (#3206): a call that needs 4096 to 8192 tokens is whole at its
first retry. The owner retired the stop with the raise, and the switch left the fork: a call that needs more than 8192 is
re-run as upstream does, four times at 8192, and the line of #3126 counts such chains. A profile that still holds the key
gets upstream's retries, up to four, and the guardrail configuration does not know the key.

The real agent loop with its provider faked, as tests/agent/test_neoffice_length_call_log.py plays it.
"""

from __future__ import annotations

from unittest.mock import patch

from agent.tool_guardrails import ToolCallGuardrailConfig
from tests.agent.test_neoffice_length_call_log import QUESTION, TOOL, _length_response
from tests.agent.test_tool_call_guardrail_runtime import _make_agent

FORMER_KEY = "neoffice_stop_futile_length_retries"


def _calls_of_a_turn_cut_five_times(guardrails):
    agent = _make_agent(
        TOOL, max_iterations=10, config={"tool_loop_guardrails": guardrails}
    )
    agent._disable_streaming = True
    agent._ensure_primary_openai_client = lambda *, reason: agent.client
    with (
        patch("model_tools.handle_function_call", return_value="{}"),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        agent.client.chat.completions.create.side_effect = [
            _length_response(usage=(24319, 4096)) for _ in range(5)
        ]
        result = agent.run_conversation(QUESTION)
    return result, agent.client.chat.completions.create.call_count


def test_a_profile_that_still_holds_the_former_key_gets_upstream_s_retries():
    """Five cuts at the same count, the former key on: the call is re-run four times, as without it."""
    with_key, calls_with = _calls_of_a_turn_cut_five_times({FORMER_KEY: True})
    without, calls_without = _calls_of_a_turn_cut_five_times({})
    assert (calls_with, calls_without) == (5, 5)
    assert (
        with_key.get("failure_reason") == without.get("failure_reason") == "truncated"
    )


def test_the_guardrail_configuration_does_not_know_the_former_key():
    config = ToolCallGuardrailConfig.from_mapping({FORMER_KEY: True})
    assert not hasattr(config, FORMER_KEY)
