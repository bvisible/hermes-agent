# //// Neoffice — added file (no upstream equivalent): a question on a task the orchestrator made waits for its answer.
"""« Oui, vas-y. » to the accounting desk's « Je le crée ? » was answered « C'est parti » by the orchestrator, with no tool
call: the desk's task had been made by the orchestrator (kanban_create, no router key), so the router saw no question
waiting, asked the automation gate again, and the orchestrator, which never read the question (the notifier delivers it to
the person, not to its session), said the work started. Nothing was unblocked, no payment was made (maintenance#4125,
17.12, night bench on the new engine).

The tasks of a conversation are the router's own (keyed « <conversation>:<ms> ») and those its answer is subscribed to.
"""
import io
import json
import time
import urllib.request
from types import SimpleNamespace

import pytest

from gateway import nora_chat_router as R
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

CID = "nora-zzo"
OTHER = "nora-zzp"
ASKED = (
    "J'enregistre le paiement de 622.75 CHF de la Fleuriste des Alpes au 17.12.2026, pour la facture FA-2026-07896, "
    "sans mode de paiement. Je le crée ?"
)
YES = "Oui, vas-y."


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    kb.init_db()
    for cid in (CID, OTHER):
        R._LAST_ROUTE.pop(cid, None)
        R._CONV_HISTORY.pop(cid, None)
        R._FLOW_THREADS.pop(cid, None)
    yield
    for cid in (CID, OTHER):
        R._LAST_ROUTE.pop(cid, None)
        R._CONV_HISTORY.pop(cid, None)
        R._FLOW_THREADS.pop(cid, None)


def _made_by_the_orchestrator(pole, cid=CID, block=ASKED, summary=None):
    """A task with no router key, its answer subscribed by the conversation, as kanban_create makes it."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="zzo", assignee=pole, initial_status="running")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="webhook", chat_id=f"webhook:nora_chat:thread:{cid}:user:staff@example.test",
            user_id="staff@example.test", chat_type="webhook",
        )
        if summary is not None:
            assert kb.complete_task(conn, tid, summary=summary)
        if block is not None:
            assert kb.block_task(conn, tid, reason=block, kind=None)  # a worker that does not say the kind asks a question
        return tid
    finally:
        conn.close()


def _status(tid):
    conn = kbc.connect()
    try:
        return kb.get_task(conn, tid).status
    finally:
        conn.close()


def _routed(monkeypatch, message, verdict="oui"):
    """One whole routing on the real board; the model and the callback faked, every call to the model kept."""
    asked = []

    def llm(**kw):
        asked.append(kw.get("task"))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=verdict))])

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(json.dumps({"message": "ok"}).encode()))
    monkeypatch.setattr(R, "_asks_fast_answer", lambda *a, **k: False)
    decision = R.route_chat_message(
        message=message, session_chat_id="webhook:nora_chat:zzo", conversation_id=CID, thread_id=None, user_id="u",
        notifier_profile="default", idempotency_key=f"{CID}:9", call_llm_fn=llm, main_runtime=None,
        deliver_extra={"callback_url": "https://erp.example.test/cb", "callback_token": "t", "conversation_id": CID},
        chat_user="staff@example.test", language="fr", page_context=None, nora_spoke=True)
    return decision, asked


def test_a_question_on_a_task_the_orchestrator_made_waits_for_its_answer(board):
    _made_by_the_orchestrator("compta")
    assert R._question_waiting(CID) == "compta"


def test_a_task_the_conversation_is_not_subscribed_to_waits_for_nothing(board):
    _made_by_the_orchestrator("compta", cid=OTHER)
    assert R._question_waiting(CID) is None


def test_a_question_that_is_no_question_waits_for_nothing(board):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="zzo", assignee="compta", initial_status="running")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="webhook", chat_id=f"webhook:nora_chat:thread:{CID}:user:staff@example.test",
            user_id="staff@example.test", chat_type="webhook",
        )
        assert kb.block_task(conn, tid, reason="No other pole can do this.", kind="capability")
    finally:
        conn.close()
    assert R._question_waiting(CID) is None


def test_a_finished_task_the_orchestrator_made_that_ends_on_a_question_waits_for_its_answer(board):
    _made_by_the_orchestrator("ventes", block=None, summary="Le devis est prêt, en brouillon.\nVoulez-vous le valider ?")
    assert R._question_waiting(CID) == "ventes"


def test_the_yes_stays_with_the_desk_and_the_automation_gate_is_not_asked(board, monkeypatch):
    _made_by_the_orchestrator("compta")
    R._FLOW_THREADS[CID] = 10**12  # the gate remembers a conversation « preparing an automation »: it must not be asked

    decision, asked = _routed(monkeypatch, YES)

    assert decision["category"] == "compta"
    assert "nora_chat_routing" not in asked


def test_the_answer_retires_the_question_it_answers(board, monkeypatch):
    tid = _made_by_the_orchestrator("compta")

    decision, _asked = _routed(monkeypatch, YES)

    assert decision["category"] == "compta"
    assert _status(tid) == "archived"
    assert decision["task_id"] and decision["task_id"] != tid
    assert R._question_waiting(CID) is None


def test_a_question_to_another_pole_is_not_answered_by_a_task_of_this_one(board):
    tid = _made_by_the_orchestrator("rh")
    conn = kbc.connect()
    try:
        assert R._retire_unanswered_questions(kb, conn, CID, "t_new", "compta") == []
    finally:
        conn.close()
    assert _status(tid) == "blocked"


def _its_own_turn(at):
    """What the router keeps of a turn the orchestrator answered itself: no pole (DIRECT), and when it was routed."""
    R._LAST_ROUTE[CID] = {
        "msg": "La Fleuriste des Alpes a payé sa facture FA-2026-07896 par virement.", "pole": None, "title": "t",
        "tasks": False, "at": at,
    }


def test_the_yes_after_the_orchestrators_own_turn_stays_with_the_desk(board, monkeypatch):
    """The trace: the turn that made the task was the orchestrator's (no pole kept), the desk asked after it."""
    _its_own_turn(int(time.time()) - 30)
    _made_by_the_orchestrator("compta")

    decision, asked = _routed(monkeypatch, YES)

    assert decision["category"] == "compta"
    assert "nora_chat_routing" not in asked


def test_a_question_asked_after_a_turn_made_before_it_is_still_the_threads(board, monkeypatch):
    """A word of thanks came between the task and its question: the question is asked later, so it waits."""
    tid = _made_by_the_orchestrator("compta")
    conn = kbc.connect()
    try:
        conn.execute("UPDATE tasks SET created_at = created_at - 100 WHERE id = ?", (tid,))
        conn.commit()
    finally:
        conn.close()
    _its_own_turn(int(time.time()) - 10)

    decision, _asked = _routed(monkeypatch, YES)

    assert decision["category"] == "compta"


def test_a_question_asked_before_the_orchestrators_last_turn_has_been_left(board, monkeypatch):
    _made_by_the_orchestrator("compta")
    _its_own_turn(int(time.time()) + 60)

    decision, _asked = _routed(monkeypatch, YES, verdict="non")

    assert decision["category"] == "DIRECT"
