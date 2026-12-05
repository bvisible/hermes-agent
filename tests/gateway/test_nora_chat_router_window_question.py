"""A turn from a window is decided by a closed question beside the classifier of a turn without a window (neoffice-maintenance#3783).

//// Neoffice — added file (no upstream equivalent).
With the window's choice line in the classifier, Qwen4-35B-A3B chose by the words of the request: the window's own tasks and
durations went to projet. The frontier is Jérémy's (05.12.2026): the window keeps what is answered with it and the knowledge of the
trade; what must read other data of the company goes to its pole. Where `neoffice: {router_window_question: true}` is in the
specialists' config.yaml (written by the sync from the site key hermes_router_window_question), the router asks « oui » or « non »
and runs the classifier of a turn without a window at the same time. Rule N4 of the Nora chantier: with the key off, or for a turn
without a window, the prompt and the call are those of before, to the byte. All names are invented.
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


def key_on(home, extra=""):
    (home / "profiles" / "compta" / "config.yaml").write_text(
        f"neoffice:\n  router_window_question: true\n{extra}", encoding="utf-8"
    )


REQUEST = contextvars.ContextVar("request", default=None)


def model(question, classifier, *, question_takes=0.0, classifier_takes=0.0):
    """A model that answers the closed question with ``question`` and the classifier with ``classifier``; an Exception is raised.

    The two calls run in two threads: each call is recorded, under a lock, with what it was and the request it saw."""
    calls, lock = [], threading.Lock()

    def call(**kwargs):
        asked = kwargs["messages"][0]["content"] == router._WINDOW_QUESTION_SYSTEM
        with lock:
            calls.append(("question" if asked else "classifier", {**kwargs, "seen": REQUEST.get()}))
        time.sleep(question_takes if asked else classifier_takes)
        answer = question if asked else classifier
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    return call, calls


def of(calls, kind):
    return [{k: v for k, v in kwargs.items() if k != "seen"} for what, kwargs in calls if what == kind]


@pytest.mark.parametrize(
    "keys", ["", "neoffice:\n  router_rules: true\n", "neoffice:\n  router_rules: true\n  router_think: true\n"]
)  # none, then the keys of osiris and of the hub's listed instances
def test_key_off_a_window_turn_is_the_call_of_before(home, keys):
    if keys:
        (home / "profiles" / "compta" / "config.yaml").write_text(keys, encoding="utf-8")
    call, calls = model("oui", "projet")
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "projet"
    assert of(calls, "question") == []
    assert of(calls, "classifier") == [
        {
            "task": "nora_chat_routing",
            "messages": [
                {"role": "system", "content": router._CLASSIFIER_SYSTEM},
                {"role": "user", "content": router._window_choice_line(TITLE) + "\n" + TASKS},
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "timeout": 8.0,
            "main_runtime": None,
        }
    ]


def test_key_on_a_turn_without_a_window_is_unchanged(home):
    call, before = model("oui", "ventes")
    assert router.classify(STOCK, call_llm_fn=call, main_runtime=None) == "ventes"
    key_on(home)
    router._router_flags_seen.clear()
    call, after = model("oui", "ventes")
    assert router.classify(STOCK, call_llm_fn=call, main_runtime=None) == "ventes"
    assert of(after, "classifier") == of(before, "classifier") and of(after, "question") == []


def test_oui_keeps_the_turn_at_the_window(home):
    key_on(home)
    call, calls = model("oui", "projet")
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "DIRECT" and isinstance(said, router._WindowChoice)
    (asked,) = of(calls, "question")
    assert asked["messages"][1]["content"] == f"[Fenêtre « {TITLE} ».]\n{TASKS}"
    assert asked["max_tokens"] == 8 and asked["temperature"] == 0.0 and asked["task"] == "nora_chat_routing"


def test_non_takes_the_word_of_a_turn_without_a_window(home):
    key_on(home)
    call, calls = model("non", "analyse")
    said = router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "analyse" and not isinstance(said, router._WindowChoice)
    (classified,) = of(calls, "classifier")
    assert classified["messages"] == [
        {"role": "system", "content": router._classifier_system(False, False)},
        {"role": "user", "content": STOCK},
    ], "the classifier of a turn without a window: no window line"


@pytest.mark.parametrize("answer", ["peut-être", "", "ouioui", "fenetre", RuntimeError("box down")])
def test_an_unreadable_or_failed_question_falls_back_to_direct(home, answer):
    key_on(home)
    call, _ = model(answer, "projet")
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert said == "DIRECT" and not isinstance(said, router._WindowChoice)


def test_oui_does_not_wait_for_the_classifier(home):
    key_on(home)
    call, _ = model("oui", "projet", classifier_takes=1.5)
    started = time.monotonic()
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE)
    assert isinstance(said, router._WindowChoice)
    assert time.monotonic() - started < 1.0


def test_the_two_calls_run_at_the_same_time(home):
    key_on(home)
    call, calls = model("non", "analyse", question_takes=0.8, classifier_takes=0.8)
    started = time.monotonic()
    assert router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE) == "analyse"
    assert time.monotonic() - started < 1.4, "one after the other would take 1.6 s"
    assert len(of(calls, "question")) == 1 and len(of(calls, "classifier")) == 1


def test_a_failed_question_does_not_wait_for_the_classifier(home):
    key_on(home)
    call, _ = model(RuntimeError("box down"), "projet", classifier_takes=1.5)
    started = time.monotonic()
    assert router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE) == "DIRECT"
    assert time.monotonic() - started < 1.0


def test_a_question_that_hangs_is_cut_at_its_timeout(home):
    key_on(home)
    call, _ = model("oui", "projet", question_takes=4.0)
    started = time.monotonic()
    said = router.classify(TASKS, call_llm_fn=call, main_runtime=None, window=TITLE, timeout=0.2)
    assert said == "DIRECT" and not isinstance(said, router._WindowChoice)
    assert time.monotonic() - started < 3.2, "the question's own timeout plus 2 s, never the 4 s of the hung call"


def test_non_then_a_failed_classifier_is_direct_never_the_pole_of_the_turn_before(home):
    key_on(home)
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
    key_on(home)
    call, calls = model("non", "projet")
    token = REQUEST.set("req-0042")
    try:
        router.classify(STOCK, call_llm_fn=call, main_runtime=None, window=TITLE)
    finally:
        REQUEST.reset(token)
    assert sorted(kwargs["seen"] for _, kwargs in calls) == ["req-0042", "req-0042"]


def test_the_previous_turn_reaches_both_calls(home):
    key_on(home)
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


@pytest.mark.parametrize("value", ["1", "'true'", "'yes'", '"on"'])
def test_only_the_boolean_true_switches_it_on(home, value):
    (home / "profiles" / "rh" / "config.yaml").write_text(
        f"neoffice:\n  router_window_question: {value}\n", encoding="utf-8"
    )
    assert router._router_flag(router._ROUTER_WINDOW_QUESTION_FLAG) is False
