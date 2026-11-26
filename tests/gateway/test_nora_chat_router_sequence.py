# //// Neoffice — added file (no upstream equivalent): a request about a sequence of reminders goes to the pole that writes it (#3404).
"""A request about a sequence of reminders goes to the pole that writes it, compta or ventes, without the classifier.

The rule plays only for a pole whose profile loads frappe_sequence_propose, which the sync writes only where the site key
nora_sequence_writer is on: with no such pole, every request routes as it did before the rule. The sentences are invented.
"""
import pytest
import yaml

import hermes_cli.profiles as profiles
from gateway import nora_chat_router as R

COMPTA = [
    "Crée-moi une séquence de relance : la lettre par e-mail tout de suite, puis un SMS si c'est toujours pas payé une semaine après.",
    "Écris-moi une séquence de relance pour les factures impayées : un e-mail courtois après 5 jours.",
    "Prépare une séquence pour les relances : la lettre, puis une tâche pour moi après dix jours.",
    "Mets en place une séquence de relance pour les factures en retard : un e-mail à 3 jours, un SMS à 10 jours et une tâche pour moi à 20 jours.",
    "J'aimerais une séquence de rappels de paiement : un premier e-mail aimable, puis un plus ferme une semaine plus tard.",
    "Peux-tu préparer une séquence de relance pour le deuxième niveau de relance seulement ?",
    "Nouvelle séquence de relance : la lettre par e-mail le jour même, et un SMS cinq jours après si c'est encore impayé.",
    "Écris une séquence qui relance automatiquement les clients qui n'ont pas payé : un e-mail après 7 jours, un autre après 14 jours.",
    "Crée une séquence pour les factures impayées : chaque semaine un e-mail jusqu'au paiement.",
    "Set up a reminder sequence for unpaid invoices: an email after 5 days, then a text message after 12 days.",
]
VENTES = [
    "Crée une séquence pour la fin des abonnements : un e-mail un mois avant, puis un SMS une semaine avant.",
    "Je veux une séquence de rappel avant le renouvellement des abonnements : un e-mail quinze jours avant.",
    "Fais-moi une séquence de bienvenue pour les nouveaux abonnés : un e-mail le premier jour.",
    "Je voudrais une séquence pour les abonnements qui arrivent à échéance : un e-mail trois semaines avant la fin.",
    "Prépare une séquence de rappel d'abonnement : un SMS la veille de la fin de l'abonnement.",
    "Crée une séquence de renouvellement : un e-mail 30 jours avant la fin de l'abonnement, puis un deuxième 7 jours avant.",
    "Une séquence pour les abonnés dont l'abonnement vient de se terminer : un e-mail le lendemain pour leur proposer de renouveler.",
    "Fais une séquence pour les abonnements du plan Mensuel : un e-mail chaque mois avant le renouvellement.",
    "Erstelle eine Sequenz für ablaufende Abonnements: eine E-Mail zwei Wochen vor dem Ende.",
    "Écris-moi une séquence de bienvenue pour les nouveaux abonnements : un e-mail le jour du début et un SMS trois jours après.",
]
ALL = [(s, "compta") for s in COMPTA] + [(s, "ventes") for s in VENTES]


@pytest.fixture
def poles(tmp_path, monkeypatch):
    """Write the profiles of compta and ventes, the tool loaded by the poles named; return the writer."""

    def write(*holding):
        for pole in ("compta", "ventes"):
            folder = tmp_path / "profiles" / pole
            folder.mkdir(parents=True, exist_ok=True)
            eager = [f"mcp__neoffice_{pole}__frappe_revenue_summary"]
            if pole in holding:
                eager += [f"mcp__neoffice_{pole}__frappe_sequence_facts", f"mcp__neoffice_{pole}__frappe_sequence_propose"]
            (folder / "config.yaml").write_text(yaml.safe_dump({"tools": {"tool_search": {"eager": eager}}}), encoding="utf-8")

    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: tmp_path / "profiles" / name)
    kept = getattr(R, "_SEQUENCE_WRITERS", {})
    kept.clear()
    yield write
    kept.clear()


def _classify(text):
    asked = []

    def classifier(**kwargs):
        asked.append(kwargs)
        return "DIRECT"

    return R.classify(text, call_llm_fn=classifier, main_runtime=None), asked


@pytest.mark.parametrize("text,pole", ALL)
def test_a_request_about_a_sequence_reaches_the_pole_that_writes_it_without_the_classifier(poles, text, pole):
    poles("compta", "ventes")
    routed, asked = _classify(text)
    assert routed == pole
    assert asked == []


@pytest.mark.parametrize("text,pole", ALL)
def test_with_the_key_off_no_pole_holds_the_tool_and_the_routing_is_the_one_before_the_rule(poles, monkeypatch, text, pole):
    poles()
    assert R._sequence_pole(text) is None
    with_rule = R._fast_path(text, None)
    monkeypatch.setattr(R, "_sequence_pole", lambda msg: None)
    assert R._fast_path(text, None) == with_rule


def test_only_the_pole_that_holds_the_tool_is_given_its_requests(poles):
    poles("compta")
    assert R._sequence_pole(COMPTA[0]) == "compta"
    assert R._sequence_pole(VENTES[0]) is None


def test_what_is_due_is_compta_s_even_for_a_subscription(poles):
    poles("compta", "ventes")
    assert R._sequence_pole("Une séquence de relance pour les factures d'abonnement impayées : un e-mail après 10 jours.") == "compta"
    assert R._sequence_pole("Une séquence de relance pour le renouvellement des abonnements : un e-mail un mois avant.") == "ventes"


@pytest.mark.parametrize(
    "text",
    [
        "Change la séquence de numérotation des factures pour commencer à 2027-001.",
        "Quelle est la séquence des numéros de facture ?",
        "Combien d'abonnements actifs avons-nous ?",
        "Envoie un rappel de paiement aux clients dont la facture a plus de 90 jours de retard.",
        "Crée un rappel de paiement pour le premier client de la liste",
        "Une séquence de photos pour la présentation du chantier.",
    ],
)
def test_a_request_with_no_sequence_of_reminders_is_not_taken(poles, text):
    poles("compta", "ventes")
    assert R._sequence_pole(text) is None


def test_the_profile_is_read_again_when_it_changes(poles):
    poles()
    assert R._sequence_pole(COMPTA[0]) is None
    poles("compta")
    assert R._sequence_pole(COMPTA[0]) == "compta"
