# //// Neoffice — added file (no upstream equivalent)
"""What a kanban worker is told about the ``reason`` of ``kanban_block`` (neoffice-maintenance#4125).

On Neoffice the reason is not read on a board: the gateway notifier delivers it to the person who asked, word for
word, as the message of their chat. Upstream's text says it is « shown to the human on the board », and the poles
wrote it as a report to a colleague: « le message de l'utilisateur est coupé », « il faut redemander à l'utilisateur
quel document… » (157 of 5 808 blocks on osiris), or asked « quel client ? » when the conversation had just named
one. The tool's own description is read at the very moment the reason is written, and costs no room in a SOUL.
"""
from __future__ import annotations

from tools.kanban_tools_schemas import KANBAN_BLOCK_SCHEMA


def _flat(text: str) -> str:
    return " ".join(text.replace("*", "").split()).lower()


def test_the_description_says_the_reason_reaches_the_person():
    description = _flat(KANBAN_BLOCK_SCHEMA["description"])
    assert "reaches the person who asked" in description
    assert "shown to the human on the board" not in description


def test_the_reason_is_written_to_the_person_and_names_the_candidates():
    reason = _flat(KANBAN_BLOCK_SCHEMA["parameters"]["properties"]["reason"]["description"])
    for rule in ("speak to them", "never about them", "name them in the question"):
        assert rule in reason, rule
    assert "the human has the board" not in reason
