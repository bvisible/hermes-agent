# //// Neoffice — added file (no upstream equivalent)
"""A request to prepare an automation goes to the orchestrator, behind the site key nora_flow_authoring (Quest automations, lot 3).

The orchestrator hands it to the desk of the document that triggers it; the desks hold the four flow tools (nora_flow_catalog,
nora_flow_create_draft, nora_flow_check, nora_flow_list). On osiris, 14.12.2026, 14 real chat requests were played with the key on: not one called a flow tool. The gateway's keyword rules
sent « à chaque nouvelle commande… », « quand un courrier arrive… », « quand un devis est enregistré… » to a pole (Support, Ventes,
Comptabilité) before any model could pick a flow tool. Where `neoffice: {router_flow: true}` is in the specialists' config.yaml
(written by the sync from the site key nora_flow_authoring), an ordinary chat turn is first put to the model as a closed question,
« oui » or « non »; only « oui » sends the turn to the orchestrator with its instruction. No word of the request decides anything in
code (rule N1). Rule N4: with the key off, or for a turn the gate is not asked for, the calls and the answers are those of before.
A simple task that repeats at a fixed hour stays a scheduled task (the choice of 13.12.2026). All names are invented.
"""

import io
import json
from types import SimpleNamespace

import pytest

from gateway import nora_chat_router as router

FLOW = "Crée-moi une automatisation : à chaque nouvelle commande de vente, envoie un courriel à l'équipe."
FLOW_LETTER = "Quand un courrier arrive dans la boîte info, préviens-moi."  # a keyword rule sends it to Support
FLOW_QUOTE = "Quand un devis est enregistré, résume-le en deux phrases dans une note."  # a keyword rule sends it to Ventes
FIXED_HOUR = "Chaque matin à 8 h, envoie-moi la liste de mes factures impayées."  # a task at a fixed hour: the scheduled tasks'
STOCK = "Combien de filtres reste-t-il en stock ?"
FOLLOW_UP = "Et publie-le."
TABLE = (FLOW, FLOW_LETTER, FLOW_QUOTE, FIXED_HOUR, STOCK, FOLLOW_UP, "Bonjour")
GATE_OPENING = "Tu aides le routeur de Neoffice. Réponds « oui » si la personne"  # the plain question and the one of a kept conversation
CONTINUATION = "Cette conversation prépare déjà une automatisation"  # in the question only where the code knows one is in preparation


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A Hermes home with the specialists' profiles written by the test; the router's memos of the files and the threads are forgotten."""
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(router, "_router_flags_seen", {})
    monkeypatch.setitem(router._room_charge_seen, "stamp", None)
    monkeypatch.setitem(router._room_charge_seen, "held", False)
    monkeypatch.setattr(router, "_FLOW_THREADS", {}, raising=False)
    for pole in router.POLES:
        (tmp_path / "profiles" / pole).mkdir(parents=True)
    return tmp_path


def key_on(home, extra=""):
    (home / "profiles" / "compta" / "config.yaml").write_text(f"neoffice:\n  router_flow: true\n{extra}", encoding="utf-8")


def model(gate, classifier="ventes"):
    """A model that answers the gate's closed question with ``gate`` and every other call with ``classifier`` (an Exception is raised)."""
    calls = []

    def call(**kwargs):
        asked = kwargs["messages"][0]["content"].startswith(GATE_OPENING)
        calls.append(("gate" if asked else "classifier", kwargs))
        answer = gate if asked else classifier
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    return call, calls


def of(calls, kind):
    return [kwargs for what, kwargs in calls if what == kind]


def before(message, classifier="ventes", **kwargs):
    """The word the router gives a message with no gate at all (the call of before this change), and the calls it made."""
    call, calls = model("never asked", classifier)
    return router.classify(message, call_llm_fn=call, main_runtime=None, **kwargs), calls


def gated(message, gate, classifier="ventes", conversation_id="conv-flow", **kwargs):
    call, calls = model(gate, classifier)
    said = router.classify(
        message, call_llm_fn=call, main_runtime=None, flow_gate=True, conversation_id=conversation_id, **kwargs
    )
    return said, calls


def test_the_site_key_reaches_the_router_through_the_config_of_a_pole(home):
    assert router._router_flag("router_flow") is False
    key_on(home)
    router._router_flags_seen.clear()
    assert router._router_flag("router_flow") is True


@pytest.mark.parametrize(
    "config",
    ["", "neoffice: {}\n", "neoffice:\n  router_flow: false\n", "neoffice:\n  router_flow: 'yes'\n",
     "neoffice:\n  router_rules: true\n  router_think: true\n  router_window_question: true\n"],
)  # nothing, the key off, a text for a flag, and the other router keys on
def test_key_off_every_message_is_the_call_of_before_and_nothing_is_kept(home, config):
    if config:
        (home / "profiles" / "compta" / "config.yaml").write_text(config, encoding="utf-8")
    for message in TABLE:
        for classifier in ("ventes", "recurrent", "direct"):
            said_before, calls_before = before(message, classifier)
            said, calls = gated(message, "oui", classifier)
            assert said == said_before and not isinstance(said, router._FlowTurn), message
            assert of(calls, "gate") == [], message
            assert of(calls, "classifier") == of(calls_before, "classifier"), message
    assert router._FLOW_THREADS == {}


def test_key_on_a_turn_nobody_asked_the_gate_for_is_the_call_of_before(home):
    """The default of classify() is no gate: every other caller (the mailbox's, the where-to-find re-ask) is untouched."""
    key_on(home)
    said_before, calls_before = before(FLOW_LETTER)
    call, calls = model("oui")
    assert router.classify(FLOW_LETTER, call_llm_fn=call, main_runtime=None) == said_before
    assert of(calls, "gate") == [] and of(calls, "classifier") == of(calls_before, "classifier")
    assert router._FLOW_THREADS == {}


@pytest.mark.parametrize("message", [FLOW, FLOW_LETTER, FLOW_QUOTE])
def test_oui_sends_the_request_to_the_orchestrator_before_the_rules_and_the_classifier(home, message):
    key_on(home)
    said_before, _ = before(message)
    said, calls = gated(message, "oui")
    assert said == "DIRECT" and isinstance(said, router._FlowTurn)
    assert of(calls, "classifier") == [], "the keyword rules and the classifier are not asked: the turn is the orchestrator's"
    (asked,) = of(calls, "gate")
    assert asked["messages"] == [
        {"role": "system", "content": router._FLOW_GATE_SYSTEM},
        {"role": "user", "content": message},
    ]
    assert asked["task"] == "nora_chat_routing" and asked["max_tokens"] == 8 and asked["temperature"] == 0.0
    assert asked["main_runtime"] is None and asked["timeout"] <= 8.0
    if message != FLOW:  # a keyword rule took these before the model
        assert said_before != "DIRECT", "the case this gate exists for"


@pytest.mark.parametrize("classifier", ["ventes", "recurrent", "support", "direct"])
@pytest.mark.parametrize("message", [FLOW_LETTER, FIXED_HOUR, STOCK, "Bonjour"])
def test_non_is_the_route_of_the_key_off_to_the_call(home, message, classifier):
    key_on(home)
    said_before, calls_before = before(message, classifier)
    said, calls = gated(message, "non", classifier)
    assert said == said_before and not isinstance(said, router._FlowTurn)
    assert of(calls, "classifier") == of(calls_before, "classifier")
    assert len(of(calls, "gate")) == 1


@pytest.mark.parametrize("answer", ["", "peut-être", "ouioui", "je dirais oui", "1", RuntimeError("box down")])
def test_an_unreadable_or_failed_gate_is_the_route_of_before_never_the_orchestrator(home, answer):
    key_on(home)
    said_before, calls_before = before(FLOW_LETTER)
    said, calls = gated(FLOW_LETTER, answer)
    assert said == said_before and said != "DIRECT" and not isinstance(said, router._FlowTurn)
    assert of(calls, "classifier") == of(calls_before, "classifier")
    assert router._FLOW_THREADS == {}


@pytest.mark.parametrize("answer", ["oui", "Oui.", " OUI\n", "oui, c'est une automatisation", "« oui »"])
def test_the_first_word_is_read_strictly(home, answer):
    key_on(home)
    assert isinstance(gated(FLOW, answer)[0], router._FlowTurn)


@pytest.mark.parametrize("answer", ["non", "Non.", "non, c'est une tâche", "Oui" + "x"])
def test_anything_but_oui_is_not_a_flow(home, answer):
    key_on(home)
    assert not isinstance(gated(FLOW_LETTER, answer)[0], router._FlowTurn)


def test_the_gate_is_not_asked_where_the_page_or_the_caller_already_decided(home):
    key_on(home)
    for kwargs in (
        {"window": "Nouvelle commande"},  # a turn from a window has its own question (#3783)
        {"window": ""},
        {"exclude_direct": True},  # asked again for a pole
        {"hint": "compta"},  # the pole the calling page chose
    ):
        said, calls = gated(FLOW, "oui", **kwargs)
        assert of(calls, "gate") == [], kwargs
        assert not isinstance(said, router._FlowTurn), kwargs
    said, calls = gated("   ", "oui")
    assert said == "DIRECT" and calls == []


def test_a_hint_that_is_not_a_pole_does_not_stop_the_gate(home):
    key_on(home)
    assert isinstance(gated(FLOW, "oui", hint="pas-un-pole")[0], router._FlowTurn)


def test_the_gate_is_given_the_timeout_of_the_turn_at_most(home):
    key_on(home)
    assert of(gated(FLOW, "oui", timeout=1.5)[1], "gate")[0]["timeout"] == 1.5
    assert of(gated(FLOW, "oui", timeout=30.0)[1], "gate")[0]["timeout"] <= 8.0


def test_oui_keeps_the_conversation_and_its_next_question_says_so(home):
    key_on(home)
    gated(FLOW, "oui", conversation_id="conv-a")
    assert "conv-a" in router._FLOW_THREADS
    said, calls = gated(FOLLOW_UP, "oui", conversation_id="conv-a")
    assert isinstance(said, router._FlowTurn)
    (asked,) = of(calls, "gate")
    line, rest = asked["messages"][1]["content"].split("\n", 1)
    assert rest == FOLLOW_UP and "automatisation" in line and line.startswith("[") and line.endswith("]")
    assert asked["messages"][0]["content"] == router._FLOW_GATE_SYSTEM_KEPT


def test_another_conversation_has_no_line_and_a_first_turn_has_none(home):
    key_on(home)
    gated(FLOW, "oui", conversation_id="conv-a")
    for conversation in ("conv-b", None):
        (asked,) = of(gated(FOLLOW_UP, "non", conversation_id=conversation)[1], "gate")
        assert asked["messages"][1]["content"] == FOLLOW_UP
    assert "conv-b" not in router._FLOW_THREADS


def test_a_conversation_is_kept_thirty_minutes(home):
    key_on(home)
    gated(FLOW, "oui", conversation_id="conv-a")
    router._FLOW_THREADS["conv-a"] -= 29 * 60
    (asked,) = of(gated(FOLLOW_UP, "non", conversation_id="conv-a")[1], "gate")
    assert asked["messages"][1]["content"].endswith(FOLLOW_UP) and asked["messages"][1]["content"] != FOLLOW_UP
    gated(FLOW, "oui", conversation_id="conv-a")
    router._FLOW_THREADS["conv-a"] -= 31 * 60
    (asked,) = of(gated(FOLLOW_UP, "non", conversation_id="conv-a")[1], "gate")
    assert asked["messages"][1]["content"] == FOLLOW_UP


def test_non_ends_the_conversation_the_person_moved_on(home):
    key_on(home)
    gated(FLOW, "oui", conversation_id="conv-a")
    gated(STOCK, "non", conversation_id="conv-a")
    assert "conv-a" not in router._FLOW_THREADS
    (asked,) = of(gated(FOLLOW_UP, "non", conversation_id="conv-a")[1], "gate")
    assert asked["messages"][1]["content"] == FOLLOW_UP


def test_the_continuation_is_asked_only_where_the_code_knows_a_conversation_prepares_an_automation(home):
    """The model sees the message, never the conversation. A short message with no subject (« Seulement celles de plus de 500 francs. »,
    « Valide-le. ») is no automation by itself: told of a possible continuation always, it said « oui » to 16 of 481 real requests
    (14.12.2026), all follow-ups or one-off actions. The code knows the fact (_FLOW_THREADS); the question carries it only then."""
    key_on(home)
    (asked,) = of(gated(FOLLOW_UP, "non", conversation_id="conv-new")[1], "gate")
    plain = asked["messages"][0]["content"]
    assert plain == router._FLOW_GATE_SYSTEM
    assert CONTINUATION not in plain and "poursuit" not in plain and "déjà en préparation" not in plain
    gated(FLOW, "oui", conversation_id="conv-a")
    (asked,) = of(gated(FOLLOW_UP, "non", conversation_id="conv-a")[1], "gate")
    kept = asked["messages"][0]["content"]
    assert kept == router._FLOW_GATE_SYSTEM_KEPT and CONTINUATION in kept
    assert kept.startswith(GATE_OPENING) and kept.endswith(plain[-60:]), "the same question, with the same one-word answer"


def test_a_conversation_kept_too_long_or_that_moved_on_is_asked_the_plain_question_again(home):
    key_on(home)
    gated(FLOW, "oui", conversation_id="conv-a")
    router._FLOW_THREADS["conv-a"] -= 31 * 60
    (asked,) = of(gated(FOLLOW_UP, "non", conversation_id="conv-a")[1], "gate")
    assert asked["messages"][0]["content"] == router._FLOW_GATE_SYSTEM
    gated(FLOW, "oui", conversation_id="conv-b")
    gated(STOCK, "non", conversation_id="conv-b")
    (asked,) = of(gated(FOLLOW_UP, "non", conversation_id="conv-b")[1], "gate")
    assert asked["messages"][0]["content"] == router._FLOW_GATE_SYSTEM


def test_the_question_says_an_automation_is_for_later_each_time_and_one_off_work_is_a_non(home):
    """Rule N1: the model decides; the question says what tells the two apart. « Valide, puis envoie » is chained steps done now, once."""
    system = router._FLOW_GATE_SYSTEM
    for part in ("plus tard", "chaque fois", "maintenant", "une seule fois", "heure fixe"):
        assert part in system, part


def test_a_task_at_a_rhythm_of_the_calendar_is_a_non_even_on_documents(home):
    """maintenance#4098, Jérémy's choice A: « Tous les 15 jours, relance les factures impayées » is a scheduled task (the card of
    task_router.py), not an automation. The question says that a rhythm of the calendar, with or without an hour, is a « non »,
    even when the task works on documents; the model decides (rule N1)."""
    system = router._FLOW_GATE_SYSTEM
    for part in ("rythme du calendrier", "avec ou sans heure", "même quand elle porte sur des documents"):
        assert part in system, part


def test_a_failed_gate_keeps_the_conversation_as_it_was(home):
    key_on(home)
    gated(FLOW, "oui", conversation_id="conv-a")
    gated(FOLLOW_UP, RuntimeError("box down"), conversation_id="conv-a")
    assert "conv-a" in router._FLOW_THREADS


def test_the_memory_of_conversations_is_bounded(home):
    key_on(home)
    for i in range(router._LAST_ROUTE_MAX + 5):
        router._FLOW_THREADS[f"old-{i}"] = 0.0
    gated(FLOW, "oui", conversation_id="conv-new")
    assert len(router._FLOW_THREADS) <= router._LAST_ROUTE_MAX and "conv-new" in router._FLOW_THREADS


def test_the_gate_asks_nothing_about_a_word_of_the_request(home):
    """Rule N1: the question describes what an automation is; the code reads one word of the answer and no word of the request."""
    system = router._FLOW_GATE_SYSTEM
    assert "oui" in system and "non" in system and "heure fixe" in system  # a task at a fixed hour is a « non »
    assert not hasattr(router, "_FLOW_WORDS_RE") and not hasattr(router, "_FLOW_RE")


# ---- the turn as route_chat_message hands it to the orchestrator

_CB = "https://erp.example.test/api/method/nora.api.v2.hermes_callback.deliver"
_EXTRA = {"callback_url": _CB, "callback_token": "tok", "conversation_id": "conv-route"}


class _Http:
    def __init__(self):
        self.calls = []

    def __call__(self, req, timeout=None):
        self.calls.append((req.full_url, json.loads(req.data.decode())))
        return _Resp(io.BytesIO(b"{}"))


class _Resp:
    def __init__(self, buf):
        self._buf = buf

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self._buf.getvalue()


def forget():
    """What the router keeps of the conversations it has seen (the turn before is context for the next one)."""
    for store in (router._LAST_ROUTE, router._PENDING_SPACE, router._PENDING_NOTE, router._CONV_HISTORY, router._SPACE_ASKED):
        store.clear()


@pytest.fixture(autouse=True)
def fresh_state():
    forget()
    yield
    forget()


def route(monkeypatch, message, call, *, fast=False, fast_answer=None, page=None, **kwargs):
    import urllib.request

    http = _Http()
    monkeypatch.setattr(urllib.request, "urlopen", http)
    monkeypatch.setattr(router, "_asks_fast_answer", lambda *a, **k: fast)
    if fast_answer is not None:
        monkeypatch.setattr(router, "_fast_answer", lambda *a, **k: fast_answer)
    decision = router.route_chat_message(
        message=message,
        session_chat_id="webhook:nora_chat:test",
        conversation_id="conv-route",
        thread_id=None,
        user_id="u",
        notifier_profile="default",
        idempotency_key="k",
        call_llm_fn=call,
        main_runtime=None,
        deliver_extra=dict(_EXTRA),
        chat_user="staff@example.test",
        page_context=page,
        **kwargs,
    )
    return decision, http


@pytest.mark.parametrize("message", [FLOW, FLOW_LETTER, FLOW_QUOTE])
def test_a_flow_turn_reaches_the_orchestrator_with_its_instruction_and_no_pole_task(home, monkeypatch, message):
    key_on(home)
    call, calls = model("oui")
    decision, http = route(monkeypatch, message, call)
    assert decision["routed"] is False and decision["category"] == "DIRECT" and decision["task_id"] is None
    assert router._FLOW_HINT in (decision["agent_hint"] or "")
    assert of(calls, "classifier") == [] and http.calls == [], "no pole task, nothing said in the person's name"


@pytest.mark.parametrize("answer", ["claire@exemple.ch", "à toute l'équipe de vente"])
def test_the_answer_to_the_question_a_desk_waits_on_is_not_put_to_the_gate(home, monkeypatch, answer):
    """The gate would say « oui » to an answer given in a kept conversation: the desk that asked keeps it (#2285), as for the
    mailbox and the window."""
    key_on(home)
    monkeypatch.setattr(router, "_question_waiting", lambda *args, **kwargs: "ventes")
    call, calls = model("oui", "support")
    decision, _ = route(monkeypatch, answer, call)
    assert of(calls, "gate") == []
    assert decision["category"] == "ventes"
    assert router._FLOW_HINT not in (decision.get("agent_hint") or "")


def test_a_new_automation_request_is_still_put_to_the_gate_while_a_desk_waits(home, monkeypatch):
    key_on(home)
    monkeypatch.setattr(router, "_question_waiting", lambda *args, **kwargs: "ventes")
    call, calls = model("oui")
    decision, _ = route(monkeypatch, FLOW, call)
    assert len(of(calls, "gate")) == 1
    assert decision["category"] == "DIRECT" and router._FLOW_HINT in decision["agent_hint"]


def test_the_instruction_names_the_tools_and_never_publishing(home):
    hint = router._FLOW_HINT
    assert "nora_flow_" in hint and "publish" in hint and "never" in hint.lower()
    assert "Never publish: the person publishes from the editor" in hint, "the orchestrator does not publish either"
    assert hint.startswith("[Route:") and hint.endswith("]")


def test_the_instruction_hands_the_draft_to_the_desk_that_owns_the_trigger_and_keeps_none(home):
    # 14.12.2026, note 11 § 13: everything goes through NORA with her poles. The first version told the orchestrator to prepare the
    # draft itself and to hand nothing to a pole: it worked without the pole's knowledge, which is the path beside the poles.
    hint = router._FLOW_HINT
    assert "kanban_create" in hint and "desk" in hint, "a business request like the others: handed to a desk"
    assert "first act" in hint, "as the orchestrator's own rule says: the task before any word"
    assert "do NOT hand it to a pole" not in hint and "yourself, now" not in hint
    assert "do NOT prepare it yourself" in hint, "the desk prepares the draft with its own nora_flow_* tools"
    assert "nora_schedule_task" in hint, "and it is not a recurring task"


def test_the_instruction_names_no_desk_so_the_choice_is_made_by_the_model_not_by_the_code(home):
    # Rule N1: which desk owns the document that triggers an automation is NORA's judgement, from the roster of her own
    # instructions; the router writes no table from a kind of request to a pole.
    hint = router._FLOW_HINT.lower()
    for desk in ("compta", "ventes", "support", "rh", "analyse", "projet", "resto", "comptabilité", "accounting", "sales", "hr"):
        assert f" {desk} " not in f" {hint} " and f"={desk}" not in hint and f'"{desk}"' not in hint, desk


def test_the_instruction_asks_for_what_is_known_of_the_person_to_travel_with_the_task(home):
    # The orchestrator holds the person's memory; a desk's worker is another process. The task carries what touches the automation.
    hint = router._FLOW_HINT
    assert "what you know of this person" in hint and "word for word" in hint
    assert "as a DRAFT" in hint, "the task says what to prepare: a draft, never a published flow"
    assert "does not have your memory" in hint, "the desk's worker has no memory of the person: the task carries it"


def test_the_instruction_leaves_the_continuations_to_the_rules_they_already_have(home):
    # A reply to a desk's open question goes back to that desk (the orchestrator's rule); a bare « publish it » is answered in words.
    hint = router._FLOW_HINT
    assert "open question" in hint and "publish" in hint and "in words" in hint


def test_key_off_the_same_turn_goes_where_it_went_before_with_no_instruction(home, monkeypatch):
    call, calls = model("oui", "support")
    decision, http = route(monkeypatch, FLOW_LETTER, call)
    assert of(calls, "gate") == [] and decision["category"] != "DIRECT"
    assert "agent_hint" not in decision or router._FLOW_HINT not in (decision["agent_hint"] or "")


def test_a_gate_non_leaves_the_turn_to_the_pole_it_went_to_before(home, monkeypatch):
    call_off, calls_off = model("never asked", "support")
    off, _ = route(monkeypatch, FLOW_LETTER, call_off)
    forget()
    key_on(home)
    router._router_flags_seen.clear()
    call, calls = model("non", "support")
    on, _ = route(monkeypatch, FLOW_LETTER, call)
    assert on["category"] == off["category"] and on["routed"] == off["routed"] and on.get("ack") == off.get("ack")
    assert of(calls, "classifier") == of(calls_off, "classifier") and len(of(calls, "gate")) == 1


def test_a_flow_turn_is_not_answered_by_the_fast_answer(home, monkeypatch):
    key_on(home)
    call, _ = model("oui")
    decision, http = route(monkeypatch, FLOW, call, fast=True, fast_answer="Il y a 3 devis ouverts.")
    assert decision["routed"] is False and router._FLOW_HINT in decision["agent_hint"]
    assert http.calls == [], "the fast answer's text is delivered to nobody"


def test_a_flow_turn_is_never_made_a_request_for_help_a_job_or_a_where_to_find(home, monkeypatch):
    key_on(home)
    call, _ = model("oui")
    decision, _ = route(monkeypatch, FLOW, call, help_request="ask")
    assert decision["category"] == "DIRECT" and router._FLOW_HINT in decision["agent_hint"]
    decision, _ = route(monkeypatch, FLOW, call, page={"project": "PROJ-0001", "route": "Form/Project/PROJ-0001"})
    assert decision["category"] == "DIRECT" and router._FLOW_HINT in decision["agent_hint"]
    where = "Où je trouve l'écran qui envoie un courriel à chaque nouvelle commande ? Fais-moi cette automatisation."
    assert router._WHERE_TO_FIND_RE.search(where)
    decision, _ = route(monkeypatch, where, call)
    assert decision["category"] == "DIRECT" and router._FLOW_HINT in decision["agent_hint"]


def test_a_flow_turn_is_never_small_talk(home, monkeypatch):
    key_on(home)
    call, calls = model("oui")
    thanks = "Merci, c'est parfait : publie-le !"  # a greeting word and no business word: the light path would answer it
    assert router._SMALLTALK_RE.search(thanks) and not router._BUSINESS_RE.search(thanks) and len(thanks) <= 80
    decision, _ = route(monkeypatch, thanks, call)
    assert decision["routed"] is False and router._FLOW_HINT in decision["agent_hint"]
    assert [what for what, _ in calls] == ["gate"], "no light-path call after the gate"


def test_a_name_typed_alone_in_a_flow_conversation_stays_with_the_orchestrator(home, monkeypatch):
    """« À qui j'envoie le courriel ? » — « Claire Martin »: a bare name is re-asked of the classifier with DIRECT excluded elsewhere."""
    key_on(home)
    assert router._is_bare_name("Claire Martin")
    call, calls = model("oui", "ventes")
    route(monkeypatch, FLOW, call)
    decision, _ = route(monkeypatch, "Claire Martin", call)
    assert decision["category"] == "DIRECT" and router._FLOW_HINT in decision["agent_hint"]
    assert of(calls, "classifier") == []


def test_the_next_turn_of_a_flow_conversation_is_not_a_pole_follow_up(home, monkeypatch):
    key_on(home)
    call, _ = model("oui")
    route(monkeypatch, FLOW_LETTER, call)
    assert router._LAST_ROUTE["conv-route"]["pole"] is None, "the turn after a flow request is no follow-up of a pole"
    decision, _ = route(monkeypatch, FOLLOW_UP, call)
    assert router._FLOW_HINT in decision["agent_hint"]
