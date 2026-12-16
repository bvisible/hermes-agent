"""The law of work in the classifier's prompt, and the memory rule that asks before it decides (15.12.2026).

//// Neoffice — added file (no upstream equivalent).
Questions of Swiss employment law, asked without any document of Neoffice (what an employer or an employee may or must do), left
the rh pole: the model sent them to support (« aide à l'utilisation ») or answered « direct » (« une réponse en une phrase »), and
one that happened to contain the verb « retenir » never reached the model at all, the memory rule (_MEMORY_RE) sent it to DIRECT.
The classifier's prompt now names the law of work under rh and says that such a question is never 'direct' nor an help request
(_ROUTER_LAW_RULES), and the memory rule asks the model one closed question before it decides (_memory_gate). Rule N4 of the Nora
chantier: no key, one path; it leaves when its tests pass and the measure on the real requests says it does at least as well as
before. A turn from a window is decided by the window question (#3783, at every site since 16.12.2026): the classifier asked
beside it is the one of a turn without a window, the law and the rules of #3766 included. All sentences below are invented.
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
    """A model that answers ``replies`` in turn and keeps the keyword arguments of each call."""
    calls, answers = [], list(replies)

    def model(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answers.pop(0)))])

    return model, calls


def with_law(text=None):
    return router._with_router_law(router._CLASSIFIER_SYSTEM if text is None else text)


SENTENCE = "Combien de notes de crédit avons-nous émises en février ?"  # the fast path does not take it
MEMORY = "Retiens ce code d'accès : 4471-bleu."  # only the memory rule takes it
MEMORY_THEN_A_RULE = "Pour une absence non payée, quel nombre de jours de congé retenez-vous au prorata ?"  # a word rule of rh follows
MEMORY_WORD_ONLY = "Je retiens la part de l'employé à l'assurance chômage : sur quelle base la calcule-t-on ?"  # nothing follows
MEMORY_ANSWER = "Retiens la table douze."  # the answer to the question of a desk
ASKED = {"msg": "Quelle est la table du client ?", "pole": "resto", "asked": True}


# ── the law in the prompt ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_every_law_anchor_is_in_the_prompt_once():
    for anchor, added, where in router._ROUTER_LAW_RULES:
        assert router._CLASSIFIER_SYSTEM.count(anchor) == 1, anchor
        assert where in ("after", "before") and added.strip()
        assert added not in router._CLASSIFIER_SYSTEM


def test_the_law_adds_its_lines_without_hiding_an_anchor_of_the_rules():
    said = with_law()
    back = said
    for anchor, added, where in router._ROUTER_LAW_RULES:
        assert said.count(anchor + added if where == "after" else added + anchor) == 1
        back = back.replace(added, "", 1)
    assert back == router._CLASSIFIER_SYSTEM, "the law is all that was added"
    for anchor, _, _ in router._ROUTER_RULES:
        assert said.count(anchor) == 1, "the rules still find their anchor once"


def test_the_law_says_what_it_is_for_in_each_place_it_is_added():
    said = with_law()
    law_line, no_direct_line, request_line, support_line = (added for _, added, _ in router._ROUTER_LAW_RULES)
    assert "DROIT DU TRAVAIL" in law_line and "employeur" in law_line
    assert "jamais 'direct'" in no_direct_line
    assert "jamais une capacité" in request_line
    assert "jamais un conseil de droit" in support_line
    assert all(line in said for line in (law_line, no_direct_line, request_line, support_line))


def test_a_law_line_whose_anchor_is_gone_is_left_out_alone(monkeypatch):
    first_anchor, first_added, _ = router._ROUTER_LAW_RULES[0]
    monkeypatch.setattr(
        router, "_CLASSIFIER_SYSTEM", router._CLASSIFIER_SYSTEM.replace(first_anchor, "(une ligne changée)")
    )
    said = router._with_router_law(router._CLASSIFIER_SYSTEM)
    assert first_added not in said
    assert all(added in said for _, added, _ in router._ROUTER_LAW_RULES[1:])


# //// Neoffice — 16.12.2026: the rules of #3766 are read as on at every site and the written lead is deleted (rule N4 of the Nora
# //// chantier): the prompt of a turn without a window is the law and the rules, with no key in any profile.
def test_a_turn_without_a_window_carries_the_law_and_the_rules(home):
    assert router._classifier_system() == router._with_router_rules(with_law())
    assert router._classifier_system() != router._CLASSIFIER_SYSTEM


# //// Neoffice — 16.12.2026: the test of the prompt asked for a window (`_classifier_system(window=True)`, the prompt of before the
# //// law) is deleted with that prompt: every turn from a window takes the window question, read as on at every site since
# //// 16.12.2026 with no key (rule N4 of the Nora chantier), and its classifier is the one of a turn without a window.


def test_the_law_and_the_rules_together(home):
    said = router._classifier_system()
    assert said == router._with_router_rules(with_law())
    assert all(added in said for _, added, _ in router._ROUTER_LAW_RULES)
    assert all(added in said for _, added, _ in router._ROUTER_RULES)


def test_the_law_and_the_room_charge_together(home):
    profile(
        home,
        "resto",
        f"tools:\n  tool_search:\n    eager:\n    - {router._ROOM_CHARGE_TOOL}\n",
    )
    said = router._classifier_system()
    assert router._ROOM_CHARGE_LINE in said
    assert all(added in said for _, added, _ in router._ROUTER_LAW_RULES)


def test_classify_sends_the_law_to_the_model(home):
    model, calls = model_that_says("compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    assert calls[0]["messages"][0]["content"] == router._with_router_rules(with_law())  # //// Neoffice — 16.12.2026: and the rules
    assert calls[0]["max_tokens"] == 8


# ── the memory rule asks before it decides ──────────────────────────────────────────────────────────────────────────────


def test_the_gate_asks_one_closed_question_about_the_message_alone(home):
    model, calls = model_that_says("oui")
    assert router.classify(MEMORY, call_llm_fn=model, main_runtime=None) == "DIRECT"
    assert calls == [
        {
            "task": "nora_chat_routing",
            "messages": [
                {"role": "system", "content": router._MEMORY_GATE_SYSTEM},
                {"role": "user", "content": MEMORY},
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "timeout": 5.0,
            "main_runtime": None,
        }
    ]
    assert "UN SEUL mot" in router._MEMORY_GATE_SYSTEM and "oui" in router._MEMORY_GATE_SYSTEM


@pytest.mark.parametrize("answer", ["oui", "Oui.", "oui, c'est de la mémoire"])
def test_a_yes_keeps_the_memory_rule_and_nothing_else_is_asked(home, answer):
    model, calls = model_that_says(answer)
    assert router.classify(MEMORY, call_llm_fn=model, main_runtime=None) == "DIRECT"
    assert router.classify(MEMORY_WORD_ONLY, call_llm_fn=model_that_says("oui")[0], main_runtime=None) == "DIRECT"
    assert len(calls) == 1


@pytest.mark.parametrize("answer", ["peut-être", "", "voilà", "42"])
def test_an_answer_that_is_neither_keeps_the_memory_rule(home, answer):
    model, calls = model_that_says(answer)
    assert router.classify(MEMORY_THEN_A_RULE, call_llm_fn=model, main_runtime=None) == "DIRECT"
    assert len(calls) == 1


def test_a_gate_that_fails_keeps_the_memory_rule(home):
    seen = []

    def down(**kwargs):
        seen.append(kwargs)
        raise RuntimeError("the model is down")

    assert router.classify(MEMORY_THEN_A_RULE, call_llm_fn=down, main_runtime=None) == "DIRECT"
    assert len(seen) == 1, "the classifier is not asked after a failed gate"


def test_a_no_lets_the_rules_go_on(home):
    model, calls = model_that_says("non")
    assert router.classify(MEMORY_THEN_A_RULE, call_llm_fn=model, main_runtime=None) == "rh"
    assert len(calls) == 1, "the word rule of rh decided, the classifier was not needed"


def test_a_no_on_a_message_no_rule_takes_goes_to_the_classifier(home):
    model, calls = model_that_says("non", "rh")
    assert router.classify(MEMORY_WORD_ONLY, call_llm_fn=model, main_runtime=None) == "rh"
    assert len(calls) == 2
    assert calls[1]["messages"][0]["content"] == router._with_router_rules(with_law())  # //// Neoffice — 16.12.2026: and the rules
    assert calls[1]["messages"][1]["content"] == MEMORY_WORD_ONLY


def test_a_no_leaves_an_answer_with_the_desk_that_asked(home):
    model, calls = model_that_says("non")
    assert router.classify(MEMORY_ANSWER, call_llm_fn=model, main_runtime=None, prior=ASKED) == "resto"
    assert len(calls) == 1
    model, calls = model_that_says("oui")
    assert router.classify(MEMORY_ANSWER, call_llm_fn=model, main_runtime=None, prior=ASKED) == "DIRECT"


def test_the_gate_is_asked_only_where_the_memory_rule_decides(home):
    # a pole the person names is read before the memory rule
    model, calls = model_that_says()
    assert router.classify("Retiens ce numéro pour le pôle compta : 4471.", call_llm_fn=model, main_runtime=None) == "compta"
    assert calls == []
    # a recurring request is not the memory rule's
    model, calls = model_that_says("recurrent")
    router.classify("Chaque lundi, retiens le code 4471.", call_llm_fn=model, main_runtime=None)
    assert len(calls) == 1 and calls[0]["messages"][0]["content"] != router._MEMORY_GATE_SYSTEM
    # no word of the memory rule: the classifier only
    model, calls = model_that_says("compta")
    router.classify(SENTENCE, call_llm_fn=model, main_runtime=None)
    assert len(calls) == 1 and calls[0]["messages"][0]["content"] != router._MEMORY_GATE_SYSTEM


# //// Neoffice — 16.12.2026: the half of a turn from a window is deleted: since the window question is asked at every site (rule N4),
# //// the classifier beside it is the one of a turn without a window, which asks the gate where the memory rule decides.
def test_a_turn_asked_again_for_a_pole_is_not_asked(home):
    model, calls = model_that_says("ventes")
    assert router.classify(MEMORY, call_llm_fn=model, main_runtime=None, exclude_direct=True) == "ventes"
    assert len(calls) == 1 and calls[0]["messages"][0]["content"] == router._with_router_rules(with_law())


def test_the_fast_path_without_a_gate_is_the_rule_of_before():
    assert router._fast_path(MEMORY, None) == "DIRECT"
    assert router._fast_path(MEMORY_THEN_A_RULE, None) == "DIRECT"
    assert router._fast_path(MEMORY_ANSWER, ASKED) == "DIRECT"


def test_the_fast_path_asks_its_gate_only_for_a_message_of_the_memory_rule():
    asked = []

    def gate(message):
        asked.append(message)
        return False

    assert router._fast_path(SENTENCE, None, memory_gate=gate) is None
    assert asked == []
    assert router._fast_path(MEMORY_THEN_A_RULE, None, memory_gate=gate) == "rh"
    assert router._fast_path(MEMORY_WORD_ONLY, None, memory_gate=gate) is None
    assert router._fast_path(MEMORY_ANSWER, ASKED, memory_gate=gate) == "resto"
    assert asked == [MEMORY_THEN_A_RULE, MEMORY_WORD_ONLY, MEMORY_ANSWER]
    assert router._fast_path(MEMORY, None, memory_gate=lambda message: True) == "DIRECT"
