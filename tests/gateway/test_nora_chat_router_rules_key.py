"""The rules of the poles by action and object, and a written lead before the word, each behind its key (neoffice-maintenance#3766).

//// Neoffice — added file (no upstream equivalent).
Inkling 2 Mini sent the requests that read or count invoices to ventes, a stock level asked in text to analyse, and a question on the
company's data to 'direct'. The rules added to the classifier's prompt (_ROUTER_RULES) and a short thought before the word were measured
on the 481 real requests of the truth set. Rule N4 of the Nora chantier: nothing changes at a client without a key. The router reads
``neoffice: {router_rules: true}`` and ``{router_think: true}`` in the specialists' config.yaml, written by the sync from the site keys
hermes_router_rules and hermes_router_think: with both off, or the profiles unreadable, the prompt and the call are those of before, to
the byte. Since 04.12.2026 router_think asks for a written lead (a few words, « => », the word) instead of the model's thought, which
the fleet's proxy switches off on every call.
"""

import os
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


def test_every_anchor_is_in_the_prompt_once():
    for anchor, added, where in router._ROUTER_RULES:
        assert router._CLASSIFIER_SYSTEM.count(anchor) == 1, anchor
        assert where in ("after", "before") and added.strip()


def test_keys_off_the_prompt_and_the_call_of_before(home):
    profile(home, "compta", "neoffice:\n  session_read_memo: true\n")
    assert router._classifier_system() == router._CLASSIFIER_SYSTEM
    model, calls = model_that_says("compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    assert calls == [
        {
            "task": "nora_chat_routing",
            "messages": [
                {"role": "system", "content": router._CLASSIFIER_SYSTEM},
                {"role": "user", "content": SENTENCE},
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "timeout": 8.0,
            "main_runtime": None,
        }
    ]


def test_no_profiles_an_unreadable_one_or_no_home_is_off(home, monkeypatch):
    assert router._router_flag(router._ROUTER_RULES_FLAG) is False
    profile(home, "ventes", "neoffice: [router_rules\n")  # not YAML
    assert router._classifier_system() == router._CLASSIFIER_SYSTEM
    monkeypatch.setattr(
        "hermes_constants.get_hermes_home",
        lambda: (_ for _ in ()).throw(RuntimeError("no home")),
    )
    assert router._router_flag(router._ROUTER_RULES_FLAG) is False
    assert router._classifier_system() == router._CLASSIFIER_SYSTEM


@pytest.mark.parametrize(
    "value", ["1", "'true'", "'yes'", '"on"']
)  # not booleans; YAML 1.1 reads a bare yes or on as true
def test_only_the_boolean_true_switches_it_on(home, value):
    profile(
        home, "compta", f"neoffice:\n  router_rules: {value}\n  router_think: {value}\n"
    )
    assert router._router_flag(router._ROUTER_RULES_FLAG) is False
    assert router._router_flag(router._ROUTER_THINK_FLAG) is False


def test_rules_on_add_their_lines_and_take_nothing_away(home):
    profile(home, "rh", "neoffice:\n  router_rules: true\n")
    said = router._classifier_system()
    assert said != router._CLASSIFIER_SYSTEM
    back = said
    for anchor, added, where in router._ROUTER_RULES:
        assert said.count(anchor + added if where == "after" else added + anchor) == 1
        back = back.replace(added, "", 1)
    assert back == router._CLASSIFIER_SYSTEM, "the rules are all that was added"


def test_rules_and_the_room_charge_together(home):
    profile(home, "compta", "neoffice:\n  router_rules: true\n")
    profile(
        home,
        "resto",
        f"tools:\n  tool_search:\n    eager:\n    - {router._ROOM_CHARGE_TOOL}\n",
    )
    said = router._classifier_system()
    assert router._ROOM_CHARGE_LINE in said
    assert all(added in said for _, added, _ in router._ROUTER_RULES)


def test_a_rule_whose_anchor_is_gone_is_left_out_alone(home, monkeypatch):
    profile(home, "compta", "neoffice:\n  router_rules: true\n")
    first_anchor, first_added, _ = router._ROUTER_RULES[0]
    monkeypatch.setattr(
        router,
        "_CLASSIFIER_SYSTEM",
        router._CLASSIFIER_SYSTEM.replace(first_anchor, "(une ligne changée)"),
    )
    said = router._classifier_system()
    assert first_added not in said
    assert all(added in said for _, added, _ in router._ROUTER_RULES[1:])


def test_the_memo_follows_the_file(home):
    path = profile(home, "support", "neoffice:\n  router_rules: true\n")
    assert router._classifier_system() != router._CLASSIFIER_SYSTEM
    path.write_text("neoffice:\n  router_rules: false\n", encoding="utf-8")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000))
    assert router._classifier_system() == router._CLASSIFIER_SYSTEM, (
        "switched off at a sync: the rules go"
    )


def test_classify_sends_the_rules_to_the_model(home):
    profile(home, "projet", "neoffice:\n  router_rules: true\n")
    model, calls = model_that_says("compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    assert calls[0]["messages"][0]["content"] == router._with_router_rules(
        router._CLASSIFIER_SYSTEM
    )
    assert calls[0]["max_tokens"] == 8 and "reasoning_config" not in calls[0]


def test_a_turn_from_a_window_gets_the_prompt_of_before_the_rules(home):
    """neoffice-maintenance#3783: with the rules on, the questions about a window's own work (its tasks, its duration) went to the
    projet pole, which cannot see the window, where the window's choice line of #3601 kept them. A turn from a window gets the
    classifier's prompt of before the rules, to the byte; a turn without a window keeps the rules."""
    profile(home, "projet", "neoffice:\n  router_rules: true\n")
    model, calls = model_that_says("fenetre", "compta")
    question = "Quelles tâches ajouter pour ce service annuel ?"  # invented, the shape of the 5 cases of #3783
    assert (
        router.classify(
            question,
            call_llm_fn=model,
            main_runtime=None,
            window="Nouvelle intervention",
            window_line=True,
        )
        == "DIRECT"
    )
    assert calls[0]["messages"][0]["content"] == router._CLASSIFIER_SYSTEM
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    assert calls[1]["messages"][0]["content"] == router._with_router_rules(
        router._CLASSIFIER_SYSTEM
    )


def test_the_one_word_sentence_is_in_the_prompt_once():
    for one_word, lead in router._ROUTER_LEAD:
        assert router._CLASSIFIER_SYSTEM.count(one_word) == 1, one_word
        assert "=>" in lead and lead not in router._CLASSIFIER_SYSTEM


def test_think_on_asks_the_written_lead_and_room_for_it(home):
    profile(home, "analyse", "neoffice:\n  router_think: true\n")
    model, calls = model_that_says("compter des notes de crédit => compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    said = calls[0]["messages"][0]["content"]
    assert said == router._with_router_lead(router._CLASSIFIER_SYSTEM), "the lead does not bring the rules"
    assert router._ROUTER_LEAD[0][0] not in said and router._ROUTER_LEAD[0][1] in said
    assert said.endswith(router._ROUTER_LEAD_END)
    assert calls[0]["max_tokens"] == router._ROUTER_LEAD_MAX_TOKENS
    # the proxy switches a thought off: none is asked, and nothing is left for it to strip
    assert "reasoning_config" not in calls[0] and "extra_body" not in calls[0]


def test_think_and_rules_on_together(home):
    profile(home, "compta", "neoffice:\n  router_rules: true\n  router_think: true\n")
    model, calls = model_that_says("lire le solde d'un compte => compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    assert calls[0]["messages"][0]["content"] == router._with_router_lead(
        router._with_router_rules(router._CLASSIFIER_SYSTEM)
    )


def test_think_on_reads_the_word_after_the_last_arrow(home):
    profile(home, "compta", "neoffice:\n  router_think: true\n")
    # pole words in the lead, before the arrow, are not the answer
    model, _ = model_that_says("lire les factures de vente du mois, pas les ventes => compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"
    model, _ = model_that_says("saluer => direct")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "DIRECT"


def test_think_on_a_reply_without_the_arrow_is_read_whole(home):
    profile(home, "compta", "neoffice:\n  router_think: true\n")
    model, _ = model_that_says("compta")
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"


def test_think_on_reads_the_word_after_a_thought_left_in_the_text(home):
    profile(home, "compta", "neoffice:\n  router_think: true\n")
    model, _ = model_that_says(
        "<think>des factures de vente, ventes ou compta ? lire = compta</think>\nlire des factures => compta"
    )
    assert router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "compta"


def test_think_off_reads_the_reply_as_before(home):
    model, calls = model_that_says("<think>ventes</think> compta", "lire les ventes => compta")
    assert (
        router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "ventes"
    ), "the first word, as before the key"
    assert (
        router.classify(SENTENCE, call_llm_fn=model, main_runtime=None) == "ventes"
    ), "no arrow is looked for without the key"
    assert all(call["max_tokens"] == 8 for call in calls)


def test_a_turn_from_a_window_gets_no_lead(home):
    """Like the rules (#3783): a turn from a window gets the prompt of before, to the byte, and one word."""
    profile(home, "projet", "neoffice:\n  router_think: true\n")
    model, calls = model_that_says("fenetre")
    question = "Combien de temps prévoir pour ce service ?"  # invented
    assert (
        router.classify(question, call_llm_fn=model, main_runtime=None, window="Nouvelle intervention", window_line=True)
        == "DIRECT"
    )
    assert calls[0]["messages"][0]["content"] == router._CLASSIFIER_SYSTEM
    assert calls[0]["max_tokens"] == 8


def test_a_lead_whose_sentence_is_gone_leaves_the_prompt_alone(home, monkeypatch):
    profile(home, "compta", "neoffice:\n  router_think: true\n")
    changed = router._CLASSIFIER_SYSTEM.replace(router._ROUTER_LEAD[0][0], "(une ligne changée)")
    monkeypatch.setattr(router, "_CLASSIFIER_SYSTEM", changed)
    assert router._classifier_system(lead=True) == changed


def test_think_on_empty_twice_degrades_as_before(home):
    profile(home, "compta", "neoffice:\n  router_think: true\n")
    model, calls = model_that_says("", "=>")
    prior = {"msg": "et la TVA ?", "pole": "compta"}
    assert (
        router.classify(SENTENCE, call_llm_fn=model, main_runtime=None, prior=prior)
        == "compta"
    )
    assert len(calls) == 2 and all(call["max_tokens"] == router._ROUTER_LEAD_MAX_TOKENS for call in calls)
