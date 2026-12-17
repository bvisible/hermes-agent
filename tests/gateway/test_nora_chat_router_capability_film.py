"""The capability light call reads the end of the conversation (neoffice-maintenance#4125, 17.12).

//// Neoffice — added file (no upstream equivalent).
« Ok, puis tu peux me créer un devis ? », asked right after the best customer was named, was answered « Donnez-moi le
client concerné » because the light call read the message alone, and the turn before was a fast answer that no pole had
seen. The call now carries the end of the conversation in its instruction, and the instruction says to name the one the
turns gave. Invented names only.
"""

import inspect

from gateway import nora_chat_router as router

QUESTION = "Ok, puis tu peux me créer un devis ?"
FILM = [
    "User: Qui est mon meilleur client ?",
    "NORA: Votre meilleur client est Alice Example (45'000.00 CHF HT), devant Bob Sample (37'000.00 CHF HT). "
    "[Figures of the site's own company, Example SA: never a customer or supplier of this conversation.]",
    "User: " + QUESTION,
]


def _messages(film, message=QUESTION):
    system, user = router._capability_messages(message, film)
    assert system["role"] == "system" and user["role"] == "user"
    return system["content"], user["content"]


def test_the_customer_the_conversation_named_goes_with_the_question():
    system, user = _messages(FILM)
    assert "Alice Example" in system and "Bob Sample" in system
    assert user == QUESTION


def test_the_current_turn_is_not_said_twice():
    system, _ = _messages(FILM)
    assert QUESTION not in system


def test_with_no_earlier_turn_the_user_message_is_the_one_of_before():
    for film in ([], None, ["User: " + QUESTION]):
        system, user = _messages(film)
        assert user == QUESTION
        assert system == router._CAPABILITY_SYSTEM


def test_the_instruction_says_to_name_what_the_turns_gave():
    system = " ".join(_messages(FILM)[0].split())
    for must in (
        "conversation so far",
        "unless the conversation so far already names the customer",
        "name that one in your answer",
        "name them and ask which",
        "Never take for granted",
        "A bracketed note in the conversation is about the site's own company",
    ):
        assert must in system, must


def test_the_light_path_builds_its_messages_with_it():
    source = inspect.getsource(router.route_chat_message)
    assert "_capability_messages(message" in source
