"""A message from a window that asks for the window's work and a pole's work goes to both (neoffice-maintenance#3896).

//// Neoffice — added file (no upstream equivalent).
On osiris, 06.12.2026, with router_window_question on: « Remplis la fenêtre … et envoie-leur par e-mail la facture du mois »,
written from the drawer beside a creation window, went whole to one pole. The pole cannot see the window and asked « laquelle ? »:
the window's half was lost. Where `neoffice: {router_window_both: true}` is in a specialist's config.yaml (written by the sync from
the site key hermes_router_window_both) and the closed question of #3783 is asked, a second closed question is asked at the
same time: the same question with a third answer, « deux », of which only « deux » is read. The model says it, no word in the
code (rule N1). « deux » and a pole from the classifier: the pole gets its task, told that the window's part is done beside it, and the turn goes on to Nora with the
window's instruction, told that the pole's part is handed. The window question itself is never changed. Rule N4: with the
key off the question, its prompt and every route are those of before, to the byte. All names are invented.
"""

import sys
import time
import types
from types import SimpleNamespace

import pytest

from gateway import nora_chat_router as R

TITLE = "Nouvelle intervention"
MIXED = "Remplis la fenêtre pour un contrôle annuel chez Alpha Sàrl et envoie-leur la facture du mois par e-mail"
STOCK = "Combien de filtres reste-t-il en stock ?"
TASKS = "Quelles tâches prévoir pour ce service annuel ?"
_ID = "w-0123456789abcdef"
_PAGE = {"route": "List/Project", "surface": "assistant_drawer", "window_key": "nora_window_fill",
         "window": {"title": TITLE, "id": _ID, "fields": []}}
_EXTRA = {"callback_url": "https://erp.example.test/api/method/nora.api.v2.hermes_callback.deliver", "callback_token": "tok",
          "conversation_id": "conv-both"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A Hermes home with the specialists' profiles written by the test; the router's memos of the files are forgotten."""
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(R, "_router_flags_seen", {})
    # the question is what these tests read: the keyword rules of a turn without a window (« e-mail » → support) are left out
    monkeypatch.setattr(R, "_fast_path", lambda *a, **k: None)
    for pole in R.POLES:
        (tmp_path / "profiles" / pole).mkdir(parents=True)
    return tmp_path


def keys(home, question=True, both=True):
    lines = ["neoffice:"] + (["  router_window_question: true"] if question else []) + (["  router_window_both: true"] if both else [])
    (home / "profiles" / "ventes" / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    R._router_flags_seen.clear()


def model(question, classifier, both="non"):
    """A model that answers the window question with ``question``, the question of two things with ``both`` and the classifier
    with ``classifier`` (an Exception is raised). Each call is recorded with what it was."""
    calls = []

    def call(**kwargs):
        system = kwargs["messages"][0]["content"]
        kind = ("question" if system == R._WINDOW_QUESTION_SYSTEM
                else "both" if system == getattr(R, "_WINDOW_BOTH_SYSTEM", None) else "classifier")
        calls.append((kind, kwargs))
        answer = {"question": question, "both": both, "classifier": classifier}[kind]
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    return call, calls


def of(calls, kind):
    return [kwargs for what, kwargs in calls if what == kind]


# ── the questions ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_key_off_the_calls_and_routes_are_those_of_before(home):
    keys(home, both=False)
    call, calls = model("non", "ventes", both="deux")
    said = R.classify(MIXED, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "ventes" and not isinstance(said, R._WindowBoth)
    assert len(of(calls, "question")) == 1 and of(calls, "both") == [], "no second question"


def test_the_key_without_the_window_question_changes_nothing(home):
    keys(home, question=False)
    call, calls = model("oui", "projet", both="deux")
    said = R.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "projet" and of(calls, "question") == [] and of(calls, "both") == []
    assert [c["messages"][0]["content"] for c in of(calls, "classifier")] == [R._CLASSIFIER_SYSTEM]


def test_the_second_question_is_the_window_question_with_a_third_answer():
    head = R._WINDOW_QUESTION_SYSTEM[: R._WINDOW_QUESTION_SYSTEM.index("Tu réponds par UN SEUL mot")]
    assert R._WINDOW_BOTH_SYSTEM.startswith(head) and R._WINDOW_BOTH_SYSTEM != R._WINDOW_QUESTION_SYSTEM
    assert R._WINDOW_BOTH_SYSTEM.endswith("oui, non ou deux. Aucune ponctuation, aucune explication.")
    assert [R._window_both_verdict(w) for w in ("deux", " Deux.", "« deux »", "oui", "non", "deuxième", "", "deux choses")] == [
        True, True, True, False, False, False, False, True]


def test_the_window_question_is_never_changed_and_the_second_sees_the_message_alone(home):
    keys(home)
    call, calls = model("non", "projet", both="non")
    prior = {"msg": "Combien d'heures sur cette réparation ?", "pole": "projet"}
    R.classify("Et pour la semaine passée ?", call_llm_fn=call, main_runtime=None, window=TITLE, prior=prior)
    (asked,), (paired,) = of(calls, "question"), of(calls, "both")
    assert asked["messages"][0]["content"] == R._WINDOW_QUESTION_SYSTEM
    assert asked["messages"][1]["content"].startswith("[Contexte conversation"), "the window question keeps the turn before"
    assert paired["messages"][1]["content"] == f"[Fenêtre « {TITLE} ».]\nEt pour la semaine passée ?", "never the turn before"
    assert paired["max_tokens"] == 8 and paired["temperature"] == 0.0 and paired["task"] == "nora_chat_routing"


@pytest.mark.parametrize("window", ["oui", "non"])
@pytest.mark.parametrize("pole", ["ventes", "compta", "projet"])
def test_two_things_and_a_pole_is_the_window_and_that_pole(home, window, pole):
    keys(home)
    call, _ = model(window, pole, both="deux")
    said = R.classify(MIXED, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert isinstance(said, R._WindowBoth) and said == pole


@pytest.mark.parametrize("classifier", ["direct", "", RuntimeError("busy")])
def test_two_things_without_a_pole_are_the_routes_of_the_window_question(home, classifier):
    keys(home)
    call, _ = model("oui", classifier, both="deux")
    said = R.classify(MIXED, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert isinstance(said, R._WindowChoice) and said == "DIRECT"
    call, _ = model("non", classifier, both="deux")
    said = R.classify(MIXED, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "DIRECT" and not isinstance(said, (R._WindowChoice, R._WindowBoth)), "« non » and no pole, as before"


@pytest.mark.parametrize("both", ["oui", "non", "peut-être", "deuxième", "", RuntimeError("box down")])
def test_one_thing_or_a_failed_second_question_is_the_route_of_before(home, both):
    keys(home)
    call, _ = model("oui", "projet", both=both)
    assert isinstance(R.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE), R._WindowChoice)
    call, _ = model("non", "analyse", both=both)
    said = R.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "analyse" and not isinstance(said, (R._WindowChoice, R._WindowBoth))


def test_a_failed_window_question_is_direct_whatever_the_second_says(home):
    keys(home)
    call, _ = model(RuntimeError("box down"), "ventes", both="deux")
    said = R.classify(MIXED, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "DIRECT" and not isinstance(said, (R._WindowChoice, R._WindowBoth))


def test_the_three_calls_run_at_the_same_time(home, monkeypatch):
    keys(home)
    call, calls = model("non", "ventes", both="deux")

    def slow(**kwargs):
        time.sleep(0.6)
        return call(**kwargs)

    started = time.monotonic()
    assert R.classify(MIXED, call_llm_fn=slow, main_runtime=None, window=TITLE) == "ventes"
    assert time.monotonic() - started < 1.2, "one after the other would take 1.8 s"
    assert {what for what, _ in calls} == {"question", "both", "classifier"}


def test_the_flag_is_read_like_the_others(home):
    (home / "profiles" / "rh" / "config.yaml").write_text("neoffice:\n  router_window_both: 'true'\n", encoding="utf-8")
    assert R._router_flag(R._ROUTER_WINDOW_BOTH_FLAG) is False, "only the boolean true"
    (home / "profiles" / "rh" / "config.yaml").write_text("neoffice:\n  router_window_both: true\n", encoding="utf-8")
    R._router_flags_seen.clear()
    assert R._router_flag(R._ROUTER_WINDOW_BOTH_FLAG) is True


# ── the turn ────────────────────────────────────────────────────────────────────────────────────────────────────────


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return b"{}"


@pytest.fixture
def turn(monkeypatch):
    """route_chat_message with a fake kanban; returns a function that routes a message the classifier answered with ``said``."""
    import urllib.request

    made = {"created": [], "subs": [], "posted": []}

    def create_task(conn, **kw):
        if made.get("refuse"):
            raise RuntimeError("the board is locked")
        made["created"].append(kw)
        return "t_new"

    kanban_db = types.SimpleNamespace(create_task=create_task, archive_task=lambda conn, tid: True)
    connect = types.SimpleNamespace(connect=lambda board=None: SimpleNamespace(
        close=lambda: None, execute=lambda *a: SimpleNamespace(fetchall=list)))
    notify = types.SimpleNamespace(add_notify_sub=lambda conn, **kw: made["subs"].append(kw))
    pkg = sys.modules.get("hermes_cli") or types.ModuleType("hermes_cli")
    monkeypatch.setitem(sys.modules, "hermes_cli", pkg)
    for name, mod in (("kanban_db", kanban_db), ("kanban_db_connect", connect), ("kanban_db_notify", notify)):
        monkeypatch.setattr(pkg, name, mod, raising=False)
        monkeypatch.setitem(sys.modules, f"hermes_cli.{name}", mod)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: made["posted"].append(req.full_url) or _Resp())
    monkeypatch.setattr(R, "_question_waiting", lambda conversation_id, board=None: None)
    for store in (R._LAST_ROUTE, R._CONV_HISTORY):
        store.clear()

    def route(said, message=MIXED, fast=None, key="k-both"):
        monkeypatch.setattr(R, "classify", lambda *a, **k: said)
        monkeypatch.setattr(R, "_asks_fast_answer", lambda *a, **k: fast is not None)
        if fast is not None:
            monkeypatch.setattr(R, "_fast_answer", lambda *a, **k: fast)
        return R.route_chat_message(
            message=message, session_chat_id="webhook:nora_chat:test", conversation_id="conv-both", thread_id=None,
            user_id="u", notifier_profile="default", idempotency_key=key, call_llm_fn=lambda **kw: None,
            main_runtime=None, deliver_extra=dict(_EXTRA), chat_user="staff@example.test", language="fr",
            page_context=dict(_PAGE))

    route.made = made
    return route


def test_a_turn_for_both_gives_the_pole_its_task_and_the_window_to_nora(turn):
    decision = turn(R._WindowBoth("ventes"))
    (task,) = turn.made["created"]
    assert task["assignee"] == "ventes"
    assert task["body"].startswith(R._WINDOW_BOTH_BODY + "\n\n"), "the pole is told the window's part is done beside it"
    assert MIXED in task["body"]
    assert decision["routed"] is False and decision["category"] == "DIRECT", "the webhook runs Nora after the pole's task"
    assert decision["agent_hint"] == R._WINDOW_HINT + "\n" + R._window_both_hint("ventes")
    assert decision["task_id"] == "t_new" and decision["ack"], "the pole's acknowledgement went out"
    assert R._LAST_ROUTE["conv-both"]["pole"] == "ventes", "a question of the pole is answered to the pole"


def test_the_hint_names_the_pole_and_forbids_handing_its_part_again():
    hint = R._window_both_hint("compta")
    assert "compta" in hint and "kanban_create" in hint


def test_a_task_that_cannot_be_made_still_gives_the_window_to_nora(turn):
    turn.made["refuse"] = True
    decision = turn(R._WindowBoth("ventes"))
    assert decision["routed"] is False and decision["agent_hint"] == R._WINDOW_HINT, "the window's instruction, the pole's part to her"


def test_a_fast_answer_for_both_answers_the_poles_part_and_gives_the_window_to_nora(turn):
    decision = turn(R._WindowBoth("compta"), message="Remplis la fenêtre et dis-moi combien ce client nous doit", fast="Il doit 120 CHF.")
    assert turn.made["created"] == [], "the fast answer is the pole's part"
    assert decision["routed"] is False and decision["agent_hint"] == R._WINDOW_HINT + "\n" + R._window_both_hint("compta")


def test_without_both_a_pole_turn_from_a_window_is_the_poles_alone(turn):
    decision = turn("ventes", message="Prépare une facture pour la cliente Dupont")
    (task,) = turn.made["created"]
    assert R._WINDOW_BOTH_BODY not in task["body"]
    assert decision["routed"] is True and "agent_hint" not in decision
