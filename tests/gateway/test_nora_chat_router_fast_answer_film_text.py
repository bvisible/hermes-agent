# //// Neoffice — added file (no upstream equivalent): a fast answer's company line stays out of the conversation's film (#3845).
"""On a site that keeps several companies, nora ends a direct answer with « Société : <the site's company>. » (#841). The film
carried that line to the poles, which read every NORA line as a fact of the conversation: « Commande-en 10 chez le fournisseur »
after it took the site's own company for the supplier. With nora_film_company_apart on, nora returns film_text beside text; the
film keeps film_text. Without it, the film keeps the text, as before. The names here are invented.
"""
import io
import json

import pytest

from gateway import nora_chat_router as R

_EXTRA = {"callback_url": "https://erp.example.test/api/method/nora.api.v2.hermes_callback.deliver",
          "callback_token": "tok", "conversation_id": "conv"}
TEXT = "Raccord coudé 1/2 (TEST-RACCORD) : aucun stock.\nSociété : Exemple Holding SA."
FILM = ("Raccord coudé 1/2 (TEST-RACCORD) : aucun stock.\n[Figures of the site's own company, Exemple Holding SA: never a "
        "customer or supplier of this conversation.]")


@pytest.fixture(autouse=True)
def fresh_film():
    R._CONV_HISTORY.clear()
    yield
    R._CONV_HISTORY.clear()


def _answer(monkeypatch, reply):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: io.BytesIO(json.dumps({"message": reply}).encode()))
    return R._fast_answer("Il nous reste combien de raccords ?", "staff@example.test", dict(_EXTRA))


def test_the_text_is_what_the_person_reads_and_the_film_text_what_the_film_keeps(monkeypatch):
    hit = _answer(monkeypatch, {"answered": True, "text": TEXT, "film_text": FILM})
    assert hit == TEXT and isinstance(hit, str)
    assert R._for_the_film(hit) == FILM


def test_without_film_text_the_film_keeps_the_text_as_before(monkeypatch):
    hit = _answer(monkeypatch, {"answered": True, "text": TEXT})
    assert hit == TEXT
    assert R._for_the_film(hit) == TEXT
    R.note_nora_reply("conv", R._for_the_film(hit))
    assert R._CONV_HISTORY["conv"] == ["NORA: " + " ".join(TEXT.split())]


def test_the_film_never_shows_the_company_line_as_a_fact_when_nora_gives_film_text(monkeypatch):
    hit = _answer(monkeypatch, {"answered": True, "text": TEXT, "film_text": FILM})
    R.note_nora_reply("conv", R._for_the_film(hit))
    entry = R._CONV_HISTORY["conv"][-1]
    assert "Société : Exemple Holding SA." not in entry
    assert "never a customer or supplier of this conversation" in entry


def test_an_empty_film_text_keeps_the_text(monkeypatch):
    hit = _answer(monkeypatch, {"answered": True, "text": TEXT, "film_text": "  "})
    assert R._for_the_film(hit) == TEXT


def test_no_answer_is_still_none(monkeypatch):
    assert _answer(monkeypatch, {"answered": False}) is None


def _route(monkeypatch, hit):
    import sys
    import types
    from types import SimpleNamespace
    import urllib.request

    kanban_db = types.SimpleNamespace(create_task=lambda conn, **kw: "t_test")
    connect = types.SimpleNamespace(connect=lambda board=None: SimpleNamespace(close=lambda: None))
    notify = types.SimpleNamespace(add_notify_sub=lambda *a, **kw: None)
    pkg = sys.modules.get("hermes_cli") or types.ModuleType("hermes_cli")
    monkeypatch.setitem(sys.modules, "hermes_cli", pkg)
    for name, mod in (("kanban_db", kanban_db), ("kanban_db_connect", connect), ("kanban_db_notify", notify)):
        monkeypatch.setattr(pkg, name, mod, raising=False)
        monkeypatch.setitem(sys.modules, f"hermes_cli.{name}", mod)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(json.dumps({"message": "ok"}).encode()))
    monkeypatch.setattr(R, "_asks_fast_answer", lambda *a, **k: True)
    monkeypatch.setattr(R, "_fast_answer", lambda *a, **k: hit)
    classifier = lambda **_kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ventes"))])  # noqa: E731
    return R.route_chat_message(
        message="Il nous reste combien de raccords coudés ?", session_chat_id="webhook:nora_chat:test", conversation_id="conv",
        thread_id=None, user_id="u", notifier_profile="default", idempotency_key="k", call_llm_fn=classifier,
        main_runtime=None, deliver_extra=dict(_EXTRA), chat_user="staff@example.test", language="fr", page_context=None,
        nora_spoke=True)


def test_the_router_records_the_film_text_of_a_fast_answer(monkeypatch):
    hit = R._FastHit(TEXT)
    hit.film = FILM
    decision = _route(monkeypatch, hit)
    assert decision.get("fast") and decision.get("ack") == TEXT
    film = " ".join(R._CONV_HISTORY.get("conv", []))
    assert "Société : Exemple Holding SA." not in film
    assert "never a customer or supplier of this conversation" in film


def test_the_router_records_the_text_when_nora_gives_no_film_text(monkeypatch):
    decision = _route(monkeypatch, TEXT)
    assert decision.get("fast")
    assert ("NORA: " + " ".join(TEXT.split())) in R._CONV_HISTORY.get("conv", [])
