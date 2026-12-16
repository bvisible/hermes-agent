# //// Neoffice — added file (no upstream equivalent): a pole's question owns the answer, and a capability block is handed over.
"""A « oui » to a quotation went to the charts pole because the message held « visualiser », and that pole's block
reached the person as written (maintenance#4125, 16.12). The pole had finished its task on a question, which only a
blocked task counted as; and no word of the routing table may decide against a question that waits.
"""
import asyncio
import json
import re
import time
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers_notifier as N
from gateway import neoffice_hand_back as H
from gateway import nora_chat_router as R
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

CID = "nora-zzq"
LONG_YES = ("Oui, je le valide et puis envoie lui le lien pour qu'il puisse visualiser et accepter directement "
            "le devis sur son téléphone, sans avoir à passer nous voir au magasin")
LONG_GO = ("Je le valide tel quel, et tu peux lui envoyer le lien pour qu'il puisse le visualiser et l'accepter "
           "directement depuis son téléphone, et me prévenir quand c'est fait, merci")


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    kb.init_db()
    R._LAST_ROUTE.pop(CID, None)
    R._CONV_HISTORY.pop(CID, None)
    yield
    R._LAST_ROUTE.pop(CID, None)
    R._CONV_HISTORY.pop(CID, None)


def _asked(pole="ventes"):
    return {"msg": "deux", "pole": pole, "asked": True}


def _task(pole, key, summary=None, block=None):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="zzq", assignee=pole, idempotency_key=f"{CID}:{key}", initial_status="running")
        if summary is not None:
            assert kb.complete_task(conn, tid, summary=summary)
        if block is not None:
            assert kb.block_task(conn, tid, reason=block[1], kind=block[0])
        return tid
    finally:
        conn.close()


def _get(tid):
    conn = kbc.connect()
    try:
        return kb.get_task(conn, tid)
    finally:
        conn.close()


# ── 1. The thread before the words ──────────────────────────────────────────


LONG_OK = ("Ok, et fais aussi un graphique avec ces chiffres pour que je puisse comparer avec le mois dernier avant de lui "
           "envoyer quoi que ce soit, merci beaucoup")


@pytest.mark.parametrize("message", [LONG_YES, LONG_OK, "Oui, et envoie-lui le lien",
                                     "Oui vas-y, et tu peux aussi lui envoyer le devis par e-mail ?"])
def test_a_yes_to_the_poles_question_stays_whatever_follows(message):
    assert len(LONG_YES) > 140 and len(LONG_OK) > 140
    assert R._fast_path(message, _asked()) == "ventes"


@pytest.mark.parametrize("message", [LONG_GO, "Est-ce qu'il peut le visualiser avant que je le valide ?"])
def test_no_word_of_the_table_decides_against_a_question_that_waits(message):
    assert len(LONG_GO) > 140
    assert R._fast_path(message, _asked()) is None


def test_a_yes_that_asks_for_information_is_read_by_the_classifier():
    assert R._fast_path("Oui, et combien de clients avons-nous au total ?", _asked()) is None


def test_a_named_pole_still_leaves_the_thread():
    assert R._fast_path("Oui, mais demande au pôle analyse un graphique", _asked()) == "analyse"


def test_a_short_request_after_a_closing_offer_is_read_by_the_classifier():
    prior = {**_asked("compta"), "finished": True}

    assert R._fast_path("les heures de Paul cette semaine", prior) is None
    assert R._fast_path("oui", prior) == "compta"


def test_a_question_after_a_closing_offer_is_read_by_the_classifier():
    prior = {**_asked("ventes"), "finished": True, "question": "Voulez-vous les recettes de saison ?"}

    assert R._fast_path("Les tomates sont-elles de saison en novembre ?", prior) is None


def test_without_a_question_the_table_decides_as_before():
    assert R._fast_path(LONG_GO, {"msg": "deux", "pole": "ventes"}) == "analyse"


def test_a_finished_task_that_ends_on_a_question_waits_for_its_answer(board):
    _task("ventes", 1, summary="Le devis est prêt, en brouillon.\nVoulez-vous le valider ?")
    assert R._question_waiting(CID) == "ventes"


def test_a_marker_after_the_question_does_not_hide_it(board):
    _task("ventes", 1, summary="Voulez-vous le valider ? [[show:Quotation/DEVIS-1]]")
    assert R._question_waiting(CID) == "ventes"


CLOSING = "Le devis est validé. Souhaitez-vous autre chose ?"


def _routed(monkeypatch, message, verdict):
    """One whole routing on the real board, the classifier and the callback faked."""
    import io
    import urllib.request

    said = []

    def llm(**kw):
        said.append(str(kw.get("messages")))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=verdict))])

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(json.dumps({"message": "ok"}).encode()))
    monkeypatch.setattr(R, "_asks_fast_answer", lambda *a, **k: False)
    decision = R.route_chat_message(
        message=message, session_chat_id="webhook:nora_chat:zzq", conversation_id=CID, thread_id=None, user_id="u",
        notifier_profile="default", idempotency_key=f"{CID}:9", call_llm_fn=llm, main_runtime=None,
        deliver_extra={"callback_url": "https://erp.example.test/cb", "callback_token": "t", "conversation_id": CID},
        chat_user="staff@example.test", language="fr", page_context=None, nora_spoke=True)
    return decision, said


def test_a_new_subject_after_a_closing_politeness_leaves_the_pole(board, monkeypatch):
    _task("ventes", 1, summary=CLOSING)
    R._LAST_ROUTE[CID] = {"msg": "oui", "pole": "ventes"}

    decision, _said = _routed(monkeypatch, "combien on a facturé ce mois ?", "compta")

    assert decision["category"] == "compta"


def test_a_later_yes_does_not_answer_a_question_the_thread_has_left(board, monkeypatch):
    _task("ventes", 1, summary="Le devis est prêt. Voulez-vous le valider ?")
    R._LAST_ROUTE[CID] = {"msg": "quelle heure est-il ?", "pole": None}

    decision, said = _routed(monkeypatch, "oui", "direct")

    assert decision["category"] == "DIRECT"
    assert not any("vient de demander" in text for text in said)


def test_a_finished_task_without_a_question_waits_for_nothing(board):
    _task("ventes", 1, summary="Le devis est validé.")
    assert R._question_waiting(CID) is None


def test_only_the_last_thing_said_counts(board):
    _task("ventes", 1, summary="Voulez-vous le valider ?")
    _task("compta", 2, summary="La facture est payée.")
    assert R._question_waiting(CID) is None


def test_the_classifier_reads_what_the_pole_just_asked():
    seen = []

    def call(**kwargs):
        seen.append(kwargs["messages"][-1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ventes"))])

    prior = {**_asked(), "question": "Le devis est prêt. Voulez-vous le valider ?"}
    assert R.classify(LONG_GO, call_llm_fn=call, main_runtime=None, prior=prior) == "ventes"
    assert "Voulez-vous le valider ?" in seen[-1]


# ── 5. The first question is answered at once ──────────────────────────────


@pytest.mark.parametrize("message", ["Ok, puis tu peux me créer un devis ?", "Dis, tu peux me faire une facture ?",
                                     "Alors, est-ce que tu peux me créer un devis ?"])
def test_a_short_opening_does_not_hide_a_capability_question(message):
    assert R._fast_path(message, {"msg": "zzq", "pole": "analyse"}) == "DIRECT"


@pytest.mark.parametrize("message", ["Pour Dupont, tu peux me créer un devis ?", "Quand tu peux, envoie la facture à Dupont ?",
                                     "Ok, puis tu peux me créer un devis pour 3 articles ?",
                                     "Ok, est-ce que tu peux me l'afficher ?"])
def test_an_opening_that_carries_the_request_is_no_opening(message):
    assert R._fast_path(message, None) != "DIRECT"


def test_a_waiting_pole_is_not_asked_what_it_can_do():
    assert R._fast_path("Ok, puis tu peux me créer un devis ?", _asked()) == "ventes"


@pytest.mark.parametrize("message", ["tu peux me créer un devis pour Dupont, deux bornes",
                                     "Tu peux me créer un devis pour Dupont ?",
                                     "tu peux me créer un devis pour Dupont, une borne wifi ?",
                                     "Tu peux créer un devis pour la borne wifi du bureau ?",
                                     "Ok, puis tu peux me faire un devis pour Dupont ?",
                                     "peux-tu faire une facture à Martin ?",
                                     "Peux-tu écrire un e-mail à Zzq Martin au sujet de sa dernière commande ?"])
def test_a_request_that_carries_data_is_an_order_not_a_question_about_what_nora_can_do(message):
    assert not R._is_capability_question(message)
    assert R._fast_path(message, None) != "DIRECT"


@pytest.mark.parametrize("message", ["Tu peux me créer un devis ?", "Est-ce que tu peux créer une facture ?",
                                     "tu sais gérer les devis ?", "tu sais faire ce type de facture ?",
                                     "Tu peux faire un appel en interne ?",
                                     "Est-ce que tu peux faire des acomptes sur les devis ?",
                                     "c'est possible d'envoyer une relance ?"])
def test_a_request_with_nothing_in_it_still_gets_the_immediate_question(message):
    assert R._is_capability_question(message)


# ── A bare yes is not an automation ─────────────────────────────────────────


def _gate(message, asked, conversation_id=CID):
    """The automation gate with a model that says « oui » to anything."""
    def llm(**kw):
        asked.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="oui"))])

    return R._flow_gate(message, call_llm_fn=llm, main_runtime=None, timeout=5.0, conversation_id=conversation_id)


@pytest.mark.parametrize("message", ["oui", "Oui !", "ok"])
def test_one_word_alone_never_starts_an_automation(message):
    R._FLOW_THREADS.pop(CID, None)
    asked = []
    assert _gate(message, asked) is False
    assert not asked


def test_one_word_goes_on_with_the_automation_being_prepared():
    R._FLOW_THREADS[CID] = time.monotonic()
    try:
        assert _gate("oui", []) is True
    finally:
        R._FLOW_THREADS.pop(CID, None)


def test_two_words_are_still_put_to_the_gate():
    R._FLOW_THREADS.pop(CID, None)
    try:
        assert _gate("relance automatique", []) is True
    finally:
        R._FLOW_THREADS.pop(CID, None)


# ── 2. A capability block is handed over, never read by the person ──────────

REASON = "Aucun de mes outils ne permet de valider un devis. Cette tâche doit être reprise par le pôle Ventes."


def _llm(answer):
    def call(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    return call


def test_the_request_goes_to_another_pole_once(board):
    tid = _task("analyse", 1, block=("capability", REASON))
    R._LAST_ROUTE[CID] = {"msg": LONG_YES, "pole": "analyse"}
    sub = {"delivery_metadata": {"conversation_id": CID, "neoffice_message": LONG_YES, "neoffice_thread_pole": "ventes"}}

    assert H.hand_over(tid, None, sub, call_llm_fn=_llm("ventes")) == "ventes"

    task = _get(tid)
    assert (task.assignee, task.status) == ("ventes", "ready")
    assert R._LAST_ROUTE[CID]["pole"] == "ventes"
    conn = kbc.connect()
    try:
        assert any("analyse" in c.body for c in kb.list_comments(conn, tid))
    finally:
        conn.close()


def test_the_pole_that_could_not_is_never_chosen_again(board):
    tid = _task("analyse", 1, block=("capability", REASON))
    sub = {"delivery_metadata": {"conversation_id": CID, "neoffice_message": "zzq", "neoffice_thread_pole": "ventes"}}

    assert H.hand_over(tid, None, sub, call_llm_fn=_llm("analyse")) == "ventes"


def test_without_another_pole_the_task_stays_blocked(board):
    tid = _task("analyse", 1, block=("capability", REASON))

    assert H.hand_over(tid, None, {"delivery_metadata": {"neoffice_message": "zzq"}}, call_llm_fn=_llm("analyse")) is None
    assert (_get(tid).assignee, _get(tid).status) == ("analyse", "blocked")


def test_a_question_to_the_person_is_never_handed_over(board):
    tid = _task("ventes", 1, block=("needs_input", "Pour quel client ?"))

    assert H.hand_over(tid, None, {"delivery_metadata": {}}, call_llm_fn=_llm("compta")) is None
    assert _get(tid).assignee == "ventes"


def _note(body=""):
    task = SimpleNamespace(assignee="analyse", title="zzq", body=body, result="")
    return SimpleNamespace(task=task, title="zzq", platform_str="webhook", d={}, head="")


@pytest.mark.parametrize("kind", ["blocked", "block_loop_detected"])
def test_the_person_never_reads_the_poles_reason(kind):
    event = SimpleNamespace(kind=kind, payload={"reason": REASON, "kind": "capability", "recurrences": 2})

    message = N._EVENT_FORMATTERS[kind](event, _note())[0]

    assert "outil" not in message and "pôle" not in message and "Analyse" not in message
    assert "Neoffice" in message


def test_the_sentence_is_in_the_language_of_the_request():
    event = SimpleNamespace(kind="blocked", payload={"reason": REASON, "kind": "capability"})

    message = N._EVENT_FORMATTERS["blocked"](event, _note("[Reply to the user in German. …]"))[0]

    assert message.startswith("Diese Anfrage")


class _Adapter:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append(text)


def test_the_notifier_says_nothing_when_another_pole_takes_over(board, monkeypatch):
    import asyncio

    from gateway.run import GatewayRunner

    tid = _task("analyse", 1)
    conn = kbc.connect()
    try:
        kbn.add_notify_sub(conn, task_id=tid, platform="webhook", chat_id="chat-1",
                           delivery_metadata={"conversation_id": CID, "neoffice_message": "zzq",
                                              "neoffice_thread_pole": "ventes"})
        kb.block_task(conn, tid, reason=REASON, kind="capability")
    finally:
        conn.close()
    monkeypatch.setattr(H, "_call_llm", lambda: _llm("ventes"))
    from gateway.config import Platform

    adapter = _Adapter()
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.WEBHOOK: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    asyncio.run(runner._kanban_notifier_watcher(interval=1))

    assert adapter.sent == []
    assert (_get(tid).assignee, _get(tid).status) == ("ventes", "ready")


# ── 4. A figure said alone, and what the immediate question asks ────────────


def test_a_number_alone_reaches_the_pole_as_a_figure_and_not_as_a_yes(board, monkeypatch):
    # Replayed 16.12: « deux », after a one-line draft and « je le valide ? », was answered « ce message ne répond pas à
    # la question posée »: the worker had only the rule of the bare yes, and applied it to the number.
    R._LAST_ROUTE[CID] = {"msg": "deux", "pole": "ventes", "asked": True}
    R._CONV_HISTORY[CID] = ["User: fais-lui un devis pour la borne",
                            "NORA: Le devis est créé : 1 × borne. Voulez-vous que je le valide ?"]

    _routed(monkeypatch, "deux", "ventes")

    conn = kbc.connect()
    try:
        body = conn.execute("select body from tasks where idempotency_key=?", (f"{CID}:9",)).fetchone()[0]
    finally:
        conn.close()
    assert "A number said alone (« deux », « 3 ») is neither a yes nor a new request" in body
    assert "that line's new quantity" in body and "several lines: ask which one" in body


def test_the_immediate_question_asks_what_the_request_needs_and_volunteers_no_trade():
    # Replayed 16.12: « tu peux me créer un devis ? » asked for a building site and its dimensions, 15 answers out of 15.
    text = R._CAPABILITY_SYSTEM
    assert "(a customer, a date, dimensions)" not in text
    assert "the customer and the articles or services, NOTHING else" in text
    assert "ONLY when the user's own message is about it" in text


# ── 5. A click on a card reaches the film ───────────────────────────────────

QUESTION = "NORA: Le devis DEVIS-2026-00001 est créé. Voulez-vous que je le valide ?"
CLICKED = "Devis validé par le bouton « Valider »"


def _body_of(key):
    conn = kbc.connect()
    try:
        return conn.execute("select body from tasks where idempotency_key=?", (f"{CID}:{key}",)).fetchone()[0]
    finally:
        conn.close()


def test_a_click_reaches_the_next_worker_and_is_no_reply_of_nora(board, monkeypatch):
    # Seen 16.12: the quote was validated with the card's button, the pole did not know it and asked again.
    R._LAST_ROUTE[CID] = {"msg": "deux", "pole": "ventes", "asked": True}
    R._CONV_HISTORY[CID] = ["User: fais-lui un devis pour la borne", QUESTION]

    assert R.note_screen_action(CID, CLICKED, "Quotation", "DEVIS-2026-00001", "2026-12-16 21:40:00") is True

    # nora accepts a yes only on her own last reply: a click is none, for this router as for her fast answer.
    assert R._waiting_question_text(CID) == QUESTION[len("NORA: "):]
    assert not re.match(r"^\s*NORA\s*:", R._CONV_HISTORY[CID][-1])
    _routed(monkeypatch, "envoie-le lui", "ventes")
    body = _body_of(9)
    assert f"Screen: {CLICKED} [Quotation DEVIS-2026-00001]" in body
    assert "a yes said after it confirms nothing about it" in body


def test_a_thread_without_a_click_says_nothing_about_the_screen(board, monkeypatch):
    R._CONV_HISTORY[CID] = ["User: fais-lui un devis pour la borne", QUESTION]

    _routed(monkeypatch, "envoie-le lui", "ventes")

    assert "Screen:" not in _body_of(9)


def test_the_same_click_delivered_twice_is_one_line_and_a_new_version_is_another(board):
    args = (CID, CLICKED, "Quotation", "DEVIS-2026-00001")

    assert R.note_screen_action(*args, "2026-12-16 21:40:00") is True
    assert R.note_screen_action(*args, "2026-12-16 21:40:00") is False
    assert R.note_screen_action(*args, "2026-12-16 21:55:00") is True
    assert len(R._CONV_HISTORY[CID]) == 2


def test_the_webhook_takes_the_click_without_any_model_turn(board):
    from gateway.platforms import webhook as W

    adapter = W.WebhookAdapter.__new__(W.WebhookAdapter)
    payload = {"event_type": "chat_note", "conversation_id": CID, "text": CLICKED, "doctype": "Quotation",
               "name": "DEVIS-2026-00001", "modified": "2026-12-16 21:40:00"}

    first = asyncio.run(adapter._neoffice_handle_chat_note(payload))
    again = asyncio.run(adapter._neoffice_handle_chat_note(payload))

    assert (first.status, json.loads(first.body)) == (200, {"status": "ok", "noted": True})
    assert json.loads(again.body) == {"status": "ok", "noted": False}
    for incomplete in ({}, {"conversation_id": CID}, {"text": CLICKED}):
        assert asyncio.run(adapter._neoffice_handle_chat_note(incomplete)).status == 400
    health = json.loads(asyncio.run(adapter._handle_health(None)).body)
    assert {"chat_cancel", "chat_note"} <= set(health["neoffice_features"])

