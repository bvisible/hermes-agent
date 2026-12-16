"""A turn from a window is decided by a closed question beside the classifier of a turn without a window (neoffice-maintenance#3783).

//// Neoffice — added file (no upstream equivalent).
With the window's choice line in the classifier, Qwen4-35B-A3B chose by the words of the request: the window's own tasks and
durations went to projet. The frontier is Jérémy's (05.12.2026): the window keeps what is answered with it and the knowledge of the
trade; what must read other data of the company goes to its pole. For every turn from a window, since 16.12.2026 with no feature
key (rule N4 of the Nora chantier), the router asks « oui » or « non » and runs the classifier of a turn without a window and the
question of two things (#3896, test_nora_chat_router_window_both.py) at the same time. For a turn without a window, no question is
asked. All names are invented.
"""

import concurrent.futures
import contextvars
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import nora_chat_router as router

TITLE = "Nouveau projet"
TASKS = "Quelles tâches prévoir pour ce service annuel ?"  # answered with the window and the trade
STOCK = "Combien de filtres reste-t-il en stock ?"  # must read other data of the company


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A Hermes home with the specialists' profiles written by the test; the router's memos of the files are forgotten."""
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(router, "_router_flags_seen", {})
    monkeypatch.setitem(router._room_charge_seen, "stamp", None)
    monkeypatch.setitem(router._room_charge_seen, "held", False)
    for pole in router.POLES:
        (tmp_path / "profiles" / pole).mkdir(parents=True)
    return tmp_path


REQUEST = contextvars.ContextVar("request", default=None)


def model(question, classifier, *, question_takes=0.0, classifier_takes=0.0):
    """A model that answers the closed question with ``question``, the classifier with ``classifier`` and the question of two
    things « non » (#3896); an Exception is raised.

    The calls run in threads of their own: each call is recorded, under a lock, with what it was and the request it saw."""
    calls, lock = [], threading.Lock()

    def call(**kwargs):
        system = kwargs["messages"][0]["content"]
        asked = system == router._WINDOW_QUESTION_SYSTEM
        # //// Neoffice — 16.12.2026: the question of two things is asked beside it at every site (no key, rule N4)
        kind = "question" if asked else "both" if system == router._WINDOW_BOTH_SYSTEM else "classifier"
        with lock:
            calls.append((kind, {**kwargs, "seen": REQUEST.get()}))
        time.sleep(question_takes if asked else classifier_takes if kind == "classifier" else 0.0)
        answer = {"question": question, "both": "non", "classifier": classifier}[kind]
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    return call, calls


def of(calls, kind):
    return [{k: v for k, v in kwargs.items() if k != "seen"} for what, kwargs in calls if what == kind]


# //// Neoffice — 16.12.2026: the window question with no key (rule N4); the tests of the key off and of its reader are deleted, this
# //// one says the new fact: a key written false, an unreadable profile or no Hermes home at all, a turn from a window is asked.
def test_a_key_false_an_unreadable_profile_or_no_home_still_ask_the_question(home, monkeypatch):
    (home / "profiles" / "compta" / "config.yaml").write_text("neoffice:\n  router_window_question: false\n", encoding="utf-8")
    (home / "profiles" / "rh" / "config.yaml").write_text("neoffice: [router_window_question\n", encoding="utf-8")
    call, calls = model("oui", "projet")
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert isinstance(said, router._WindowChoice) and len(of(calls, "question")) == 1
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: (_ for _ in ()).throw(RuntimeError("no home")))
    call, calls = model("oui", "projet")
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert isinstance(said, router._WindowChoice) and len(of(calls, "question")) == 1


# //// Neoffice — 16.12.2026: the window question has no key, and a turn without a window still asks it nothing: one call, the
# //// classifier, with the law and the rules of #3766 that no key turns on any more (rule N4 of the Nora chantier).
def test_a_turn_without_a_window_asks_no_question_and_its_classifier_has_the_rules(home):
    call, calls = model("oui", "ventes")
    assert router.classify(STOCK, call_llm_fn=call, main_runtime=None) == "ventes"
    assert of(calls, "question") == [] and of(calls, "both") == []
    (classified,) = of(calls, "classifier")
    assert classified["messages"] == [
        {"role": "system", "content": router._with_router_rules(router._with_router_law(router._CLASSIFIER_SYSTEM))},
        {"role": "user", "content": STOCK},
    ]


def test_oui_keeps_the_turn_at_the_window(home):
    call, calls = model("oui", "projet")
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "DIRECT" and isinstance(said, router._WindowChoice)
    (asked,) = of(calls, "question")
    assert asked["messages"][1]["content"] == f"[Fenêtre « {TITLE} ».]\n{TASKS}"
    assert asked["max_tokens"] == 8 and asked["temperature"] == 0.0 and asked["task"] == "nora_chat_routing"


def test_non_takes_the_word_of_a_turn_without_a_window(home):
    call, calls = model("non", "analyse")
    said = router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "analyse" and not isinstance(said, router._WindowChoice)
    (classified,) = of(calls, "classifier")
    assert classified["messages"] == [
        {"role": "system", "content": router._classifier_system()},  # //// Neoffice — 16.12.2026: no `lead`, no `window` any more
        {"role": "user", "content": STOCK},
    ], "the classifier of a turn without a window: no window line"


@pytest.mark.parametrize("answer", ["peut-être", "", "ouioui", "fenetre", RuntimeError("box down")])
def test_an_unreadable_or_failed_question_falls_back_to_direct(home, answer):
    call, _ = model(answer, "projet")
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "DIRECT" and not isinstance(said, router._WindowChoice)


def test_oui_does_not_wait_for_the_classifier(home):
    call, _ = model("oui", "projet", classifier_takes=1.5)
    started = time.monotonic()
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert isinstance(said, router._WindowChoice)
    assert time.monotonic() - started < 1.0


def test_the_two_calls_run_at_the_same_time(home):
    call, calls = model("non", "analyse", question_takes=0.8, classifier_takes=0.8)
    started = time.monotonic()
    assert router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE) == "analyse"
    assert time.monotonic() - started < 1.4, "one after the other would take 1.6 s"
    assert len(of(calls, "question")) == 1 and len(of(calls, "classifier")) == 1


def test_a_failed_question_does_not_wait_for_the_classifier(home):
    call, _ = model(RuntimeError("box down"), "projet", classifier_takes=1.5)
    started = time.monotonic()
    assert router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE) == "DIRECT"
    assert time.monotonic() - started < 1.0


def test_a_question_that_hangs_is_cut_at_its_timeout(home):
    call, _ = model("oui", "projet", question_takes=4.0)
    started = time.monotonic()
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE, timeout=0.2)
    assert said == "DIRECT" and not isinstance(said, router._WindowChoice)
    assert time.monotonic() - started < 3.2, "the question's own timeout plus 2 s, never the 4 s of the hung call"


def test_non_then_a_failed_classifier_is_direct_never_the_pole_of_the_turn_before(home):
    call, _ = model("non", RuntimeError("busy"))
    prior = {"msg": "Combien de factures ouvertes ?", "pole": "compta"}
    said = router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE, prior=prior)
    assert said == "DIRECT" and not isinstance(said, router._WindowChoice)


def test_nothing_raises_out_of_the_pool(home, monkeypatch):
    def raises():
        raise RuntimeError("the classifier broke")

    call, _ = model("non", "projet")
    said = router._route_window_by_question(
        STOCK, TITLE, call_llm_fn=call, main_runtime=None, prior=None, timeout=8.0, ordinary=raises
    )
    assert said == "DIRECT"

    def no_thread(*args, **kwargs):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", no_thread)
    said = router._route_window_by_question(
        STOCK, TITLE, call_llm_fn=call, main_runtime=None, prior=None, timeout=8.0, ordinary=lambda: "projet"
    )
    assert said == "DIRECT"


def test_both_calls_see_the_callers_context(home):
    call, calls = model("non", "projet")
    token = REQUEST.set("req-0042")
    try:
        router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE)
    finally:
        REQUEST.reset(token)
    # //// Neoffice — 16.12.2026: three calls, the question of two things is asked at every site (no key, rule N4)
    assert sorted(kwargs["seen"] for _, kwargs in calls) == ["req-0042"] * 3


def test_the_previous_turn_reaches_both_calls(home):
    call, calls = model("non", "projet")
    prior = {"msg": "Ouvre le chantier de la cure", "pole": "projet"}
    router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE, prior=prior)
    line = "[Contexte conversation — message précédent : « Ouvre le chantier de la cure » → pôle « projet »."
    (asked,), (classified,) = of(calls, "question"), of(calls, "classifier")
    assert asked["messages"][1]["content"].startswith(line)
    assert classified["messages"][1]["content"].startswith(line)


@pytest.mark.parametrize(
    "raw, verdict",
    [("oui", True), ("Oui.", True), (" «oui» ", True), ("oui, la fenêtre suffit", True), ("NON", False), ("non !", False),
     ("ouioui", None), ("si", None), ("", None), (None, None)],
)
def test_the_verdict_is_read_on_the_first_word_only(raw, verdict):
    assert router._window_question_verdict(raw) is verdict
