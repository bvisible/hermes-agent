# //// Neoffice — added file (no upstream equivalent): the language of a card's question has one source
# //// (neoffice-maintenance#3154, rule N6 of the Nora chantier)
"""A card can end on three questions to its person: the request that cannot fit and the cut-off answer
(``overflow_card`` and ``truncated_card`` of the branding catalog, #3118), the second transient exit in a row
(``transient_card``, #3118) and the guardrail stop (``guardrail_card``, #3154). The first two were written in the
profile's language and the third in the language the router gave the task: two sources for one need, so a task asked
in German could end on a French question or the other way round. ``neoffice_task_language`` is now the only one, in
this order: the « [Reply to the user in <Language> » line of the task's body, the profile's language, French.

The real board in a temporary home, the real second-transient-exit sweep and the real question of each card.
"""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

from tests.hermes_cli.test_neoffice_transient_short_retry import _block_reasons, _managed_exit

MARKERS = {"fr": "French", "de": "German", "it": "Italian", "en": "English"}
# (the language of the task's line, the profile's language, the language of the question)
CASES = [("de", "fr", "de"), (None, "de", "de"), (None, "fr", "fr")]


def _body(lang):
    marker = f"\n\n[Reply to the user in {MARKERS[lang]}. Keep it short.]" if lang else ""
    return f"Comment comptabiliser la part privée d'un logement ?{marker}"


@pytest.fixture
def profile(monkeypatch):
    """``profile("de")`` sets the profile's language; ``profile(None)`` makes it unreadable. French by default: a French
    site (provision.sh writes the site's language into every profile)."""
    import agent.i18n

    def set_language(code):
        if code is None:
            def unreadable():
                raise RuntimeError("the profile's language cannot be read")

            monkeypatch.setattr(agent.i18n, "get_language", unreadable)
        else:
            monkeypatch.setattr(agent.i18n, "get_language", lambda: code)

    set_language("fr")
    return set_language


@pytest.fixture
def board(monkeypatch, tmp_path, profile):
    """An isolated board: ``board.card(body)`` makes a card; ``board.claimed(body)`` a card this process works."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "compta")
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    for name in ("HERMES_KANBAN_BOARD", "HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS",
                 "HERMES_KANBAN_TRANSIENT_RETRY_SECONDS", "HERMES_KANBAN_TRANSIENT_REQUEUE_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    kbd._recent_worker_exits.clear()
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()

    def card(body):
        return kb.create_task(conn, title="part privée d'un logement", body=body, assignee="compta")

    def claimed(body):
        tid = card(body)
        kb.claim_task(conn, tid)
        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(kb.get_task(conn, tid).current_run_id))
        return tid

    yield SimpleNamespace(conn=conn, card=card, claimed=claimed)
    conn.close()


# ── the one source ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("line, profile_language, expected", [
    ("de", "fr", "de"),      # the task's line first, whatever the profile says
    ("en", "fr", "en"),
    (None, "de", "de"),      # no line: the profile's language
    (None, "fr_CH", "fr"),   # as a catalog code
    (None, "en-US", "en"),
    (None, "IT", "it"),
    (None, "pt", "pt"),      # a language the catalog does not hold: the code stays, reply() answers in French
    (None, "", "fr"),        # a profile with no language: French
    (None, None, "fr"),      # nothing readable: French, which the catalog also gives for a language it lacks
    ("de", None, "de"),
])
def test_the_language_is_the_tasks_line_then_the_profiles_then_french(
        board, profile, line, profile_language, expected):
    from agent.kanban_turn_recovery import neoffice_task_language

    tid = board.card(_body(line))
    profile(profile_language)
    assert neoffice_task_language(tid) == expected


def test_a_profile_language_the_catalog_does_not_hold_is_asked_in_french(board, profile):
    from agent.kanban_turn_recovery import neoffice_task_language
    from neoffice_branding import reply

    profile("pt")
    tid = board.card(_body(None))
    assert reply("guardrail_card", neoffice_task_language(tid)) == reply("guardrail_card", "fr")


@pytest.mark.parametrize("body", [12345, b"no line in these bytes", 3.5, ["a", "list"]],
                         ids=["an-int", "bytes", "a-float", "a-list"])
def test_a_body_that_is_not_text_is_never_an_error(board, profile, body):
    """The guard's call has no try: whatever the board holds, the question is still asked, in the profile's language."""
    from agent.kanban_turn_recovery import neoffice_task_language

    profile("it")
    stub = SimpleNamespace(execute=lambda *_a, **_k: SimpleNamespace(fetchone=lambda: (body,)))
    assert neoffice_task_language("t_any", stub) == "it"


def test_a_language_the_router_never_asks_for_is_not_a_line(board, profile):
    from agent.kanban_turn_recovery import neoffice_task_language

    profile("it")
    tid = board.card("Une question.\n\n[Reply to the user in Spanish. Keep it short.]")
    assert neoffice_task_language(tid) == "it"


def test_a_task_not_on_the_board_is_asked_in_the_profiles_language(board, profile):
    from agent.kanban_turn_recovery import neoffice_task_language

    profile("de")
    assert neoffice_task_language("t_not_there") == "de"


@pytest.mark.parametrize("profile_language, expected", [("it", "it"), (None, "fr")])
def test_an_unreadable_board_falls_back_to_the_profiles_language(board, profile, monkeypatch, caplog,
                                                                 profile_language, expected):
    from agent.kanban_turn_recovery import neoffice_task_language
    from hermes_cli import kanban_db_connect

    tid = board.card(_body("de"))
    profile(profile_language)

    def broken(**_kw):
        raise OSError("the board is gone")

    monkeypatch.setattr(kanban_db_connect, "connect", broken)
    assert neoffice_task_language(tid) == expected
    assert any("the profile's language is used" in r.getMessage() for r in caplog.records)


def test_the_connection_a_caller_holds_is_the_one_read(board, monkeypatch):
    """The dispatcher serves several boards: it passes the connection of the one it is on, and nothing else is opened."""
    from agent.kanban_turn_recovery import neoffice_task_language
    from hermes_cli import kanban_db_connect

    tid = board.card(_body("de"))

    def refused(**_kw):
        raise AssertionError("no other connection may be opened")

    monkeypatch.setattr(kanban_db_connect, "connect", refused)
    assert neoffice_task_language(tid, board.conn) == "de"


# ── each of the three questions, written through it ─────────────────────────────────────────

def _overflow_and_truncated(monkeypatch, tid):
    """What the request that cannot fit, then the cut-off answer, block the card with (the handler is the card's own
    block call, recorded)."""
    from agent import kanban_turn_recovery as ktr
    from tools import kanban_tools

    seen = []
    monkeypatch.setattr(kanban_tools, "_handle_block",
                        lambda args, **kw: seen.append(args["reason"]) or json.dumps({"ok": True, "status": "blocked"}))
    assert ktr._neoffice_block_truncated_turn(
        {"failed": True, "failure_reason": "context_overflow", "turn_exit_reason": "context_compression_exhausted"},
        task_id=tid, check=lambda: True)
    assert ktr._neoffice_block_truncated_turn(
        {"failed": True, "failure_reason": "truncated"}, task_id=tid, check=lambda: True)
    return seen


@pytest.mark.parametrize("line, profile_language, expected", CASES)
def test_the_request_that_cannot_fit_and_the_cut_off_answer_ask_in_the_tasks_language(
        board, profile, monkeypatch, line, profile_language, expected):
    from neoffice_branding import reply

    tid = board.claimed(_body(line))
    profile(profile_language)
    assert _overflow_and_truncated(monkeypatch, tid) == [reply("overflow_card", expected),
                                                        reply("truncated_card", expected)]


@pytest.mark.parametrize("line, profile_language, expected", CASES)
def test_the_second_transient_exit_asks_in_the_tasks_language(board, profile, line, profile_language, expected):
    from neoffice_branding import reply

    tid = board.card(_body(line))
    profile(profile_language)
    assert _managed_exit(board.conn, tid, "server_error").status == "ready"
    assert _block_reasons(board.conn, tid) == []
    assert _managed_exit(board.conn, tid, "server_error").status == "blocked"
    assert _block_reasons(board.conn, tid) == [reply("transient_card", expected)]


@pytest.mark.parametrize("line, profile_language, expected", CASES)
def test_the_guardrail_stop_asks_in_the_tasks_language(board, profile, line, profile_language, expected):
    from agent.kanban_turn_recovery import neoffice_guardrail_card_question
    from neoffice_branding import reply

    board.claimed(_body(line))
    profile(profile_language)
    assert neoffice_guardrail_card_question(SimpleNamespace()) == reply("guardrail_card", expected)


def test_the_four_questions_a_task_can_end_on_are_in_its_language(board, profile, monkeypatch):
    """A task asked in German on a French profile: the four questions a card can end on (the request that cannot fit,
    the cut-off answer, the second transient exit, the guardrail stop) read German, together."""
    from agent.kanban_turn_recovery import neoffice_guardrail_card_question
    from neoffice_branding import reply

    transient = board.card(_body("de"))
    assert _managed_exit(board.conn, transient, "server_error").status == "ready"
    assert _managed_exit(board.conn, transient, "server_error").status == "blocked"
    tid = board.claimed(_body("de"))
    profile("fr")
    overflow, truncated = _overflow_and_truncated(monkeypatch, tid)
    guard = neoffice_guardrail_card_question(SimpleNamespace())
    assert (overflow, truncated, _block_reasons(board.conn, transient), guard) == (
        reply("overflow_card", "de"), reply("truncated_card", "de"), [reply("transient_card", "de")],
        reply("guardrail_card", "de"))
    assert reply("transient_card", "de") != reply("transient_card", "fr"), "the languages differ, so the test can fail"


def test_the_dispatcher_reads_the_board_it_serves_not_the_current_one(board, profile):
    """A card on a SECOND board, served while the current board is another: the dispatcher passes its connection, so
    the question is in the task's language. Without it the task would be looked up on the current board, not found, and
    asked in the profile's language: this test fails if the dispatcher stops passing the connection."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from neoffice_branding import reply

    profile("fr")
    kb.create_board("second")
    other = kbc.connect(board="second")
    try:
        tid = kb.create_task(other, title="a question", body=_body("de"), assignee="compta")
        assert kb.get_task(board.conn, tid) is None, "the task is on the other board only"
        assert _managed_exit(other, tid, "server_error").status == "ready"
        assert _managed_exit(other, tid, "server_error").status == "blocked"
        assert _block_reasons(other, tid) == [reply("transient_card", "de")]
    finally:
        other.close()
