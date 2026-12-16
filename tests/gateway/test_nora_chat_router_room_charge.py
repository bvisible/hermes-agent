"""The classifier names « a table on a hotel room » to the router only where the restaurant pole holds the tool (NeoHôtel lot 6, 28.11.2026).

//// Neoffice — added file (no upstream equivalent).
« Mets la table 5 sur la chambre 12 » was answered 'direct' by the classifier: the orchestrator made the task itself, no pole was remembered and
the person's « oui » went 'direct' too (an empty promise, nothing written). Named under the restaurant, the first turn is the router's, the
question stays the pole's and the yes reaches it. Rule N4 of the Nora chantier: nothing changes at a client without its key. The sync lists the tool
among the restaurant pole's loaded tools only where the site key nora_resto_room_charge is on, so the router reads that: with the tool absent,
or the profile unreadable, the prompt is `_CLASSIFIER_SYSTEM` with the law of work and the rules of #3766 (neither has a key) to the
byte.
"""

from types import SimpleNamespace

import pytest

from gateway import nora_chat_router as router


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A Hermes home whose restaurant profile is written by the test; the router's memo of the file is forgotten."""
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setitem(router._room_charge_seen, "stamp", None)
    monkeypatch.setitem(router._room_charge_seen, "held", False)
    (tmp_path / "profiles" / "resto").mkdir(parents=True)
    return tmp_path


def profile(home, text):
    (home / "profiles" / "resto" / "config.yaml").write_text(text, encoding="utf-8")


def law():
    """The prompt of a turn without a window and without the room charge: the law of work (15.12.2026) has no key."""
    # //// Neoffice — 16.12.2026: and the rules of #3766, read as on at every site with no key (rule N4 of the Nora chantier)
    return router._with_router_rules(router._with_router_law(router._CLASSIFIER_SYSTEM))


def test_the_anchor_is_in_the_prompt_once_and_after_the_restaurant_lines():
    text = router._CLASSIFIER_SYSTEM
    assert text.count(router._ROOM_CHARGE_ANCHOR) == 1
    assert text.index("- resto :") < text.index(router._ROOM_CHARGE_ANCHOR)


def test_a_pole_without_the_tool_gets_the_prompt_of_before_to_the_byte(home):
    profile(home, "tools:\n  eager:\n    - frappe_resto_menu_propose\n")
    assert router._classifier_system() == law()


def test_no_profile_or_an_unreadable_one_is_the_prompt_of_before(home, monkeypatch):
    assert router._classifier_system() == law()  # no config.yaml
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: (_ for _ in ()).throw(RuntimeError("no home")))
    assert router._classifier_system() == law()


def test_a_pole_with_the_tool_gets_one_line_more_under_the_restaurant(home):
    profile(home, f"tools:\n  eager:\n    - {router._ROOM_CHARGE_TOOL}\n")
    said = router._classifier_system()
    assert said != law()
    assert said.replace(router._ROOM_CHARGE_LINE, "", 1) == law(), "the line is all that was added"
    assert said.index("- resto :") < said.index(router._ROOM_CHARGE_LINE) < said.index(router._ROOM_CHARGE_ANCHOR)
    assert "chambre" in router._ROOM_CHARGE_LINE and "table" in router._ROOM_CHARGE_LINE.lower()


def test_the_memo_follows_the_file(home):
    path = home / "profiles" / "resto" / "config.yaml"
    profile(home, f"- {router._ROOM_CHARGE_TOOL}\n")
    assert router._classifier_system() != law()
    profile(home, "- frappe_resto_menu_propose\n")
    import os

    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000))
    assert router._classifier_system() == law(), "switched off at a sync: the line goes with the tool"


def test_classify_sends_the_prompt_of_the_pole_to_the_model(home):
    seen = []

    def model(**kwargs):
        seen.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="resto"))])

    sentence = "Mets la table 91 sur la chambre 101."
    assert router.classify(sentence, call_llm_fn=model, main_runtime=None) == "resto"
    assert seen[-1] == law()
    profile(home, f"- {router._ROOM_CHARGE_TOOL}\n")
    assert router.classify(sentence, call_llm_fn=model, main_runtime=None) == "resto"
    assert router._ROOM_CHARGE_LINE in seen[-1] and len(seen) == 2
