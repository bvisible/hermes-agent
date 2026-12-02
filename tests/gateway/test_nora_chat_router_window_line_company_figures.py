# //// Neoffice — added file (no upstream equivalent): a price, an amount owed or a stock level asked from a window stays
# //// with the pole that holds it where nora says that its line in the window is on (`line_key`, neoffice-maintenance#3697).
"""« Quel prix pour ce travail ? » asked from a window went to the window on every pass (6 of 6), where it had gone to the projet pole.

On osiris, 02.12.2026, the line v2 of the choice (#3601) named « le travail qu'elle prépare » among what the window takes in, and the
classifier read a price as part of that work. A price, an amount owed or a stock level is a figure of the company: the pole that holds
it reads it, even when the question talks about the window's client or work. Only the line v2 says so; without `line_key` the choice
line is the one of before, byte for byte (frozen in test_nora_chat_router_window_line.py).
"""

from gateway import nora_chat_router as R
from tests.gateway.test_nora_chat_router_window import _LLM_CALLS, _PAGE, _asked, _route, _says, fresh_state  # noqa: F401

_LINE = {**_PAGE, "line_key": "nora_window_line"}
_TITLE = "Nouvelle intervention"
_QUESTION = "Quel prix pour ce travail ?"
_FIGURES = (
    "Un prix, un montant dû ou un niveau de stock est un chiffre de l'entreprise : réponds par le pôle qui le lit, "
    "même si la question parle du client ou du travail de la fenêtre."
)


def test_the_line_v2_says_that_a_price_an_amount_owed_or_a_stock_level_stays_with_its_pole():
    v2 = R._window_choice_line(_TITLE, True)
    assert _FIGURES in v2, v2
    # It stands after what the window takes in (which it limits) and before the work of another pole (which it joins).
    assert v2.index("le travail qu'elle prépare") < v2.index(_FIGURES) < v2.index("un AUTRE travail de Neoffice")
    # The rest of the line v2 is still there: the window keeps its questions and its fills.
    assert "ce que cette fenêtre saisit" in v2 and "CE QUE CETTE FENÊTRE SERT À SAISIR" in v2
    assert f"« {_TITLE} »" in v2 and "« fenetre »" in v2


def test_the_choice_line_of_before_does_not_say_it():
    assert _FIGURES not in R._window_choice_line(_TITLE)
    assert "un montant dû" not in R._window_choice_line(_TITLE)
    _, messages = _asked(_QUESTION, window=_TITLE)
    assert "un montant dû" not in messages[1]["content"]


def test_a_turn_from_a_window_with_noras_line_gives_the_classifier_the_sentence(monkeypatch):
    _route(monkeypatch, _QUESTION, page=_LINE, call_llm_fn=_says("projet"))
    prompt = _LLM_CALLS[0]["messages"][1]["content"]
    assert _FIGURES in prompt, prompt[:400]
    assert prompt.endswith("\n" + _QUESTION)


def test_a_turn_from_a_window_without_noras_line_does_not(monkeypatch):
    _route(monkeypatch, _QUESTION, page=_PAGE, call_llm_fn=_says("projet"))
    prompt = _LLM_CALLS[0]["messages"][1]["content"]
    assert _FIGURES not in prompt and "un montant dû" not in prompt, prompt[:400]


def test_the_price_of_a_job_goes_to_the_pole_the_classifier_chooses_with_the_line(monkeypatch):
    decision = _route(monkeypatch, _QUESTION, page=_LINE, call_llm_fn=_says("projet"))
    assert decision["category"] == "projet"
