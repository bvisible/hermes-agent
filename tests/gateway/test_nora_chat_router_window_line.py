# //// Neoffice — added file (no upstream equivalent): a question about what a window takes in stays with the window where nora
# //// says that its line in the window is on (`line_key`, neoffice-maintenance#3601).
"""Asked from a window, « Quelles tâches ajouter pour ce service annuel ? » went to the projet pole, which cannot see the window.

On osiris, 01.12.2026, the classifier was offered « fenetre » (nora had let the window through) and still chose a pole for a
question about what the window takes in: its tasks, its duration. Where the site's key `nora_window_line` is on as well, nora adds
`line_key` beside `window_key`; the classifier then gets a choice line v2 that names those questions as the window's. Without
`line_key` (a page cannot write it: nora takes it out), the prompt is the one of before, byte for byte.
"""

import pytest

from gateway import nora_chat_router as R
from tests.gateway.test_nora_chat_router_window import _LLM_CALLS, _PAGE, _asked, _route, _says, fresh_state  # noqa: F401

_LINE = {**_PAGE, "line_key": "nora_window_line"}
_QUESTION = "Quelles tâches ajouter pour ce service annuel de la chaudière ?"
# The window's choice line of before (plan 154), frozen as it was at ba6d55f991: without `line_key` the prompt is this, byte for byte.
_V1 = (
    "[La personne écrit depuis le tiroir de Nora, ouvert à côté d'une fenêtre de saisie du bureau « Nouvelle "
    'intervention ». Pour ce message, un mot de plus est permis : « fenetre ». Réponds « fenetre » si elle te '
    'demande de créer, de remplir, de compléter ou de corriger CE QUE CETTE FENÊTRE SERT À SAISIR (la fiche ou '
    'le document de la fenêtre, même sans dire « cette fenêtre »), ou si elle pose une question sur cette '
    "fenêtre, ses champs ou ce qu'il y manque. Si elle te demande un AUTRE travail de Neoffice (préparer ou "
    'envoyer un autre document, relancer, lire un chiffre ou des heures), réponds par le pôle qui le fait, '
    'comme sans fenêtre.]'
)
# What only the line v2 says (a question about what the window takes in, the work it prepares)
_ONLY_V2 = ("ce que cette fenêtre saisit", "le travail qu'elle prépare")


def test_the_line_counts_only_with_noras_two_words_and_a_window():
    assert R._window_line_of(_LINE) is True
    assert R._window_line_of(_PAGE) is False, "without line_key"
    assert R._window_line_of({**_LINE, "line_key": "nora_window_fill"}) is False
    page_wrote = {k: v for k, v in _LINE.items() if k != "window_key"}
    assert R._window_line_of(page_wrote) is False, "line_key without nora's window_key is no window"
    assert R._window_line_of(None) is False and R._window_line_of({"line_key": "nora_window_line"}) is False


def test_without_the_line_the_classifier_reads_the_choice_line_of_before_byte_for_byte():
    _, messages = _asked(_QUESTION, window="Nouvelle intervention")
    assert messages[1]["content"] == _V1 + "\n" + _QUESTION
    assert R._window_choice_line("Nouvelle intervention") == _V1
    _, same = _asked(_QUESTION, window="Nouvelle intervention", window_line=False)
    assert same == messages


def test_with_the_line_the_classifier_reads_the_line_v2_and_the_system_prompt_is_unchanged():
    _, messages = _asked(_QUESTION, window="Nouvelle intervention", window_line=True)
    v2 = R._window_choice_line("Nouvelle intervention", True)
    assert messages[0]["content"] == R._CLASSIFIER_SYSTEM
    assert messages[1]["content"] == v2 + "\n" + _QUESTION
    assert v2 != R._window_choice_line("Nouvelle intervention")
    assert "ce que cette fenêtre saisit" in v2 and "le travail qu'elle prépare" in v2
    assert "« Nouvelle intervention »" in v2 and "« fenetre »" in v2
    assert "un AUTRE travail de Neoffice" in v2, "the work of a pole is still the pole's"


def test_a_turn_from_a_window_with_noras_line_gives_the_classifier_the_line_v2(monkeypatch):
    _route(monkeypatch, _QUESTION, page=_LINE, call_llm_fn=_says("fenetre"))
    prompt = _LLM_CALLS[0]["messages"][1]["content"]
    assert all(words in prompt for words in _ONLY_V2), prompt[:300]
    assert prompt.endswith("\n" + _QUESTION)


def test_a_turn_from_a_window_without_noras_line_gives_the_classifier_the_line_of_before(monkeypatch):
    _route(monkeypatch, _QUESTION, page=_PAGE, call_llm_fn=_says("fenetre"))
    assert _LLM_CALLS[0]["messages"][1]["content"] == _V1.replace("Nouvelle intervention", "Nouveau client") + "\n" + _QUESTION


@pytest.mark.parametrize("pole", ["ventes", "compta", "projet"])
def test_with_the_line_the_work_of_a_pole_still_goes_to_its_pole(monkeypatch, pole):
    decision = _route(monkeypatch, "Prépare une facture pour la cliente Dupont", page=_LINE, call_llm_fn=_says(pole))
    assert decision["category"] == pole


def test_the_reminder_after_an_empty_answer_is_the_same_with_the_line():
    _LLM_CALLS.clear()
    R.classify("Prépare quelque chose", call_llm_fn=_says("", "ventes"), main_runtime=None, window="Nouveau client",
               window_line=True)
    assert _LLM_CALLS[1]["messages"][1]["content"].rstrip().endswith("direct, fenetre.]")
