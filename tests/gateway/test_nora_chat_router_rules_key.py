"""The rules of the poles by action and object in the classifier's prompt (neoffice-maintenance#3766).

//// Neoffice — added file (no upstream equivalent).
Inkling 2 Mini sent the requests that read or count invoices to ventes, a stock level asked in text to analyse, and a question on the
company's data to 'direct'. The rules added to the classifier's prompt (_ROUTER_RULES) and a short thought before the word were measured
on the 481 real requests of the truth set, each first behind its key. Since 16.12.2026 (rule N4 of the Nora chantier: no feature key)
the rules are in the prompt of every turn without a window, whatever the specialists' config.yaml says or with no Hermes home at all,
and the written lead of router_think is deleted (477 of the 481 with the rules alone, 463 with the rules and the lead): the reply is
one word, read as before that key.
"""

from types import SimpleNamespace

import pytest

from gateway import nora_chat_router as router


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


def profile(home, pole, text):
    path = home / "profiles" / pole / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def model_that_says(*replies):
    """A classifier model that answers ``replies`` in turn and keeps the keyword arguments of each call."""
    calls, answers = [], list(replies)

    def model(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answers.pop(0)))]
        )

    return model, calls


SENTENCE = "Combien de notes de crédit avons-nous émises en février ?"  # invented; the fast path does not take it


def law(text=None):
    """The prompt of a turn without a window before the rules: the law of work (15.12.2026, _ROUTER_LAW_RULES) has no key."""
    return router._with_router_law(router._CLASSIFIER_SYSTEM if text is None else text)


def test_every_anchor_is_in_the_prompt_once():
    for anchor, added, where in router._ROUTER_RULES:
        assert router._CLASSIFIER_SYSTEM.count(anchor) == 1, anchor
        assert where in ("after", "before") and added.strip()


# //// Neoffice — 16.12.2026: the rules with no key (rule N4); the tests of the keys off, of the reader of router_rules and of
# //// router_think are deleted, the two below say the new fact: no key in any profile, the rules are in the prompt, and one word.
def test_no_key_the_prompt_and_the_call_carry_the_law_and_the_rules(home):
    profile(home, "compta", "neoffice:\n  session_read_memo: true\n")
    assert router._classifier_system() == router._with_router_rules(law())
    model, calls = model_that_says("compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    assert calls == [
        {
            "task": "nora_chat_routing",
            "messages": [
                {"role": "system", "content": router._with_router_rules(law())},
                {"role": "user", "content": SENTENCE},
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "timeout": 8.0,
            "main_runtime": None,
        }
    ]


def test_no_profiles_an_unreadable_one_a_key_false_or_no_home_still_carry_the_rules(home, monkeypatch):
    assert router._classifier_system() == router._with_router_rules(law())
    profile(home, "ventes", "neoffice: [router_rules\n")  # not YAML
    profile(home, "compta", "neoffice:\n  router_rules: false\n")
    assert router._classifier_system() == router._with_router_rules(law())
    monkeypatch.setattr(
        "hermes_constants.get_hermes_home",
        lambda: (_ for _ in ()).throw(RuntimeError("no home")),
    )
    assert router._classifier_system() == router._with_router_rules(law())


def test_the_rules_add_their_lines_and_take_nothing_away(home):
    said = router._classifier_system()
    assert said != law()
    back = said
    for anchor, added, where in router._ROUTER_RULES:
        assert said.count(anchor + added if where == "after" else added + anchor) == 1
        back = back.replace(added, "", 1)
    assert back == law(), "the rules are all that was added to the prompt of the law"


def test_rules_and_the_room_charge_together(home):
    profile(
        home,
        "resto",
        f"tools:\n  tool_search:\n    eager:\n    - {router._ROOM_CHARGE_TOOL}\n",
    )
    said = router._classifier_system()
    assert router._ROOM_CHARGE_LINE in said
    assert all(added in said for _, added, _ in router._ROUTER_RULES)


def test_a_rule_whose_anchor_is_gone_is_left_out_alone(home, monkeypatch):
    first_anchor, first_added, _ = router._ROUTER_RULES[0]
    monkeypatch.setattr(
        router,
        "_CLASSIFIER_SYSTEM",
        router._CLASSIFIER_SYSTEM.replace(first_anchor, "(une ligne changée)"),
    )
    said = router._classifier_system()
    assert first_added not in said
    assert all(added in said for _, added, _ in router._ROUTER_RULES[1:])


def test_classify_sends_the_rules_to_the_model(home):
    model, calls = model_that_says("compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    assert calls[0]["messages"][0]["content"] == router._with_router_rules(law())
    assert calls[0]["max_tokens"] == 8 and "reasoning_config" not in calls[0]


def test_the_reply_is_read_as_before_the_lead(home):
    model, calls = model_that_says("<think>ventes</think> compta", "lire les ventes => compta")
    assert (
        router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "ventes"
    ), "the first word, as before router_think"
    assert (
        router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "ventes"
    ), "no arrow is looked for any more"
    assert all(call["max_tokens"] == 8 for call in calls)
