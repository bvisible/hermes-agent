"""The classifier names « a table on a hotel room » under the restaurant, at every site (NeoHôtel lot 6, 28.11.2026).

//// Neoffice — added file (no upstream equivalent).
« Mets la table 5 sur la chambre 12 » was answered 'direct' by the classifier: the orchestrator made the task itself, no pole was remembered and
the person's « oui » went 'direct' too (an empty promise, nothing written). Named under the restaurant, the first turn is the router's, the
question stays the pole's and the yes reaches it. 16.12.2026: whatever the restaurant profile holds (rule N4 of the Nora chantier).
"""

from types import SimpleNamespace

from gateway import nora_chat_router as router

LINE = "Et mettre la note d'une TABLE sur la CHAMBRE d'un client logé à l'hôtel"


def test_the_line_stands_once_among_the_lines_of_the_restaurant():
    said = router._classifier_system()
    assert said.count(LINE) == 1
    assert said.index("- resto :") < said.index(LINE) < said.index("- support : emails (")


def test_classify_sends_the_line_to_the_model_with_no_restaurant_profile(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    seen = []

    def model(**kwargs):
        seen.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="resto"))])

    assert router.classify("Mets la table 91 sur la chambre 101.", call_llm_fn=model, main_runtime=None) == "resto"
    assert LINE in seen[-1] and len(seen) == 1
