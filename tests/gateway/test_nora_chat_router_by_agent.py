# //// Neoffice — added file (no upstream equivalent)
"""Scheduled tasks and one-off reminders read by Nora instead of by the router's code, each behind its own site key.

The router used to hand a repeating request to Neoffice, which read the schedule with regular expressions, and a one-off
reminder likewise. Where `neoffice: {router_tasks_by_agent: true}` (site key nora_tasks_by_agent) is in the specialists'
config.yaml, a repeating request is the orchestrator's: she reads it and calls nora_schedule_task. Where
`router_reminders_by_agent` (nora_reminders_by_agent) is, a one-off reminder is hers too (nora_reminder_create). The
mailbox's secretary and the questions about the tasks stay as before. Rule N4: with the keys off, the calls and the answers
are those of before. All names are invented.
"""

import io
import json
from types import SimpleNamespace

import pytest

from gateway import nora_chat_router as router

_CB = "https://erp.example.test/api/method/nora.api.v2.hermes_callback.deliver"
DESK = {"callback_url": _CB, "callback_token": "tok", "conversation_id": "nora-0000000000000001"}
WHATSAPP = {"bench_router_url": "https://erp.example.test/x", "phone": "+41000000000", "router_api_key": "k",
            "router_url": "https://router.example.test/send", "is_audio": False}
TASK = "Chaque lundi à 8h, fais-moi le point de la semaine."
# Each of these holds a word that a keyword rule reads as a pole's: with no desk to call back, the code took it from Nora.
WORDED = (
    "Chaque lundi à 8h, envoie-moi les devis sans réponse.",
    "Chaque jour à 7h, relance les factures impayées.",
    "Tous les lundis, prépare les relances de paiement.",
)
SECRETARY = "Garde un œil sur info@exemple.test toutes les 10 minutes."
REMINDER = "Rappelle-moi demain à 10h d'appeler Dupont"
NO_MOMENT = "Rappelle-moi d'appeler Dupont"
CADENCES = ("hourly", "daily", "weekdays", "weekly_monday", "monthly_first", "monthly_last", "mon,wed,fri", "biweekly_fri")


class _Http:
    """Stands in for urllib.request.urlopen; records every POST and answers per URL."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, req, timeout=None):
        self.calls.append((req.full_url, json.loads(req.data.decode())))
        answer = next((a for suffix, a in self.answers.items() if req.full_url.endswith(suffix)), None)
        if isinstance(answer, Exception):
            raise answer
        return _Resp(io.BytesIO(json.dumps(answer or {}).encode()))

    def to(self, suffix):
        return [body for url, body in self.calls if url.endswith(suffix)]


class _Resp:
    def __init__(self, buf):
        self._buf, self.status = buf, 200

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self._buf.getvalue()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(router, "_router_flags_seen", {})
    monkeypatch.setattr(router, "_LAST_ROUTE", {})
    monkeypatch.setattr(router, "_PENDING_REMINDER", {})
    for pole in router.POLES:
        (tmp_path / "profiles" / pole).mkdir(parents=True)
    return tmp_path


def key_on(home, *flags):
    body = "".join(f"  {flag}: true\n" for flag in flags)
    (home / "profiles" / "compta" / "config.yaml").write_text(f"neoffice:\n{body}", encoding="utf-8")
    router._router_flags_seen.clear()


def tasks_on(home):
    key_on(home, "router_tasks_by_agent")


def reminders_on(home):
    key_on(home, "router_reminders_by_agent")


def route(monkeypatch, message, answers=None, extra=DESK, word="recurrent"):
    import urllib.request

    http = _Http({"hermes_callback.deliver": {"message": "ok"}, **(answers or {})})
    monkeypatch.setattr(urllib.request, "urlopen", http)

    def model(**_kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=word))])

    router._LAST_ROUTE.clear()
    router._PENDING_REMINDER.clear()
    decision = router.route_chat_message(
        message=message, session_chat_id="webhook:nora_chat:test", conversation_id="nora-0000000000000001",
        thread_id=None, user_id="u", notifier_profile="default", idempotency_key="k",
        call_llm_fn=model, main_runtime=None, deliver_extra=extra, chat_user="staff@example.test")
    return decision, http


def said(answer):
    return {"task_router.route_recurrent": {"message": answer}}


AGENT = {"ok": False, "error": "the agent reads the schedule", "reason": "agent"}


# ── tasks ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("flags", [(), ("router_reminders_by_agent",), ("router_tasks_by_agent_off",)])
def test_tasks_key_off_the_post_is_the_one_of_before(home, monkeypatch, flags):
    if flags:
        key_on(home, *flags)
    answer = {"ok": True, "task_id": 7, "ack": "C'est noté."}
    decision, http = route(monkeypatch, TASK, said(answer))
    assert decision["routed"] is True and decision["ack"] == "C'est noté."
    assert http.to("task_router.route_recurrent") == [
        {"user": "staff@example.test", "message": TASK, "conversation_id": DESK["conversation_id"]}
    ]


def test_tasks_key_on_nora_schedules_it_and_knows_every_cadence(home, monkeypatch):
    tasks_on(home)
    decision, http = route(monkeypatch, TASK, said(AGENT))
    assert decision["routed"] is False and decision["category"] == "DIRECT"
    hint = decision["agent_hint"]
    assert "nora_schedule_task" in hint and "do NOT call kanban_create" in hint and "notify false" in hint
    for cadence in CADENCES:
        assert cadence in hint, cadence
    (body,) = http.to("task_router.route_recurrent")
    assert body["by_agent"] == 1
    assert http.to("hermes_callback.deliver") == [], "the code says nothing: Nora answers"


@pytest.mark.parametrize("message", WORDED)
def test_tasks_key_on_no_word_takes_it_from_nora_without_a_desk(home, monkeypatch, message):
    pole = next((p for rx, p in router._FAST_PATH_RULES if rx.search(message)), None)
    assert pole in router.POLES, "the case this test is for: a keyword rule reads it as a pole's"
    tasks_on(home)
    decision, http = route(monkeypatch, message, extra=WHATSAPP)
    assert decision["routed"] is False and decision["category"] == "DIRECT", decision
    assert "nora_schedule_task" in decision["agent_hint"]
    assert http.to("task_router.route_recurrent") == []


def test_tasks_key_on_neoffice_unreachable_it_is_still_noras(home, monkeypatch):
    tasks_on(home)
    decision, _ = route(monkeypatch, WORDED[0], {"task_router.route_recurrent": OSError("refused")})
    assert decision["category"] == "DIRECT" and "nora_schedule_task" in decision["agent_hint"]


def test_tasks_key_on_the_secretary_stays_in_code(home, monkeypatch):
    tasks_on(home)
    ack = "C'est noté : je relève info@exemple.test toutes les 10 minutes."
    decision, http = route(monkeypatch, SECRETARY, said({"ok": True, "task_id": 3, "ack": ack}), extra=DESK)
    assert decision["routed"] is True and decision["ack"] == ack
    assert http.to("hermes_callback.deliver") == [{"conversation_id": DESK["conversation_id"], "text": ack}]


@pytest.mark.parametrize("reason", ["secretary", "which_mailbox", "hours_only"])
def test_tasks_key_on_what_neoffice_keeps_is_answered_as_before(home, monkeypatch, reason):
    answer = said({"ok": False, "error": "kept", "reason": reason})
    before, _ = route(monkeypatch, SECRETARY, answer)
    tasks_on(home)
    after, _ = route(monkeypatch, SECRETARY, answer)
    assert after == before


def test_tasks_key_on_a_question_about_the_tasks_is_the_one_of_before(home, monkeypatch):
    tasks_on(home)
    decision, _ = route(monkeypatch, TASK, said({"ok": False, "reason": "question"}))
    assert decision["agent_hint"] == router._SCHEDULED_TASKS_HINT


# ── one-off reminders ─────────────────────────────────────────────────────────────────


def test_reminders_key_off_the_code_asks_when(home, monkeypatch):
    tasks_on(home)  # the tasks' key moves nothing of the reminders
    decision, _ = route(monkeypatch, NO_MOMENT)
    assert decision["routed"] is True and decision["fast"] is True


def test_reminders_key_off_the_code_writes_it(home, monkeypatch):
    tasks_on(home)
    written = {"task_router.route_reminder": {"message": {"ok": True, "reminder": "R-1", "ack": "C'est noté."}}}
    decision, http = route(monkeypatch, REMINDER, written)
    assert decision["routed"] is True and len(http.to("task_router.route_reminder")) == 1


@pytest.mark.parametrize("message", [REMINDER, NO_MOMENT])
def test_reminders_key_on_nothing_is_written_or_asked_by_code(home, monkeypatch, message):
    reminders_on(home)
    decision, http = route(monkeypatch, message)
    assert decision["routed"] is False and decision["category"] == "DIRECT", decision
    hint = decision["agent_hint"]
    assert "nora_reminder_create" in hint and "do NOT call kanban_create" in hint and "ask when" in hint
    assert http.to("task_router.route_reminder") == [] and http.to("hermes_callback.deliver") == []
    assert router._PENDING_REMINDER == {}


def test_reminders_key_alone_leaves_the_tasks_to_the_code(home, monkeypatch):
    reminders_on(home)
    _, http = route(monkeypatch, TASK, said({"ok": True, "task_id": 7, "ack": "C'est noté."}))
    assert "by_agent" not in http.to("task_router.route_recurrent")[0]
