# //// Neoffice — added file (no upstream equivalent): the window's choice line v2 carries no sentence about a price, an amount
# //// owed or a stock level. One was added for neoffice-maintenance#3697 and removed after its measure: it changed none of the
# //// cases it was added for and moved another question to the wrong pole.
"""The line v2 of the choice (#3601) says what the window takes in and what stays a pole's work, and names no company figure.

Measured on 03.12.2026 on the instance's classifier (neoffice-maintenance#3697), with and without a sentence saying that a price, an
amount owed or a stock level stays with its pole: « Quel prix pour ce travail ? » went to the window 3 times of 3 both ways, and
« Combien de véhicules sont au garage aujourd'hui ? » left the projet pole for compta with the sentence (4 of 4; projet 4 of 4 without).
A new sentence in this line is measured on the classifier before it is kept.
"""

from gateway import nora_chat_router as R

_TITLE = "Nouvelle intervention"


def test_the_line_v2_names_no_company_figure():
    v2 = R._window_choice_line(_TITLE, True)
    assert "un montant dû" not in v2 and "niveau de stock" not in v2, v2


def test_the_line_v2_goes_from_what_the_window_takes_in_to_the_work_of_another_pole():
    v2 = R._window_choice_line(_TITLE, True)
    assert "ses champs ou ce qu'il y manque. Si elle te demande un AUTRE " in v2, v2
