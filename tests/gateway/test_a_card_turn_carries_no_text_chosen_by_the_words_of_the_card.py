# //// Neoffice — added file (no upstream equivalent): a pole's card turn is never worded by the words of its card.
"""N1 (Nora decides, the code verifies): the text a pole receives for a card is the same bare line for every card,
whatever the card says. The fork used to append a protocol to the accounting pole's turn when a regular expression found
« dans quel compte » in the card; that protocol now lives in the pole's skill, which the model opens by its description."""
import inspect
import json
from contextlib import closing
from types import SimpleNamespace

import pytest

CARDS = [
    ("compta", "Dans quel compte imputer une facture d'électricité ?", ""),
    ("compta", "Où imputer le leasing de la camionnette ?", "Quel compte pour la mensualité ?"),
    ("compta", "Combien de factures sont ouvertes ?", ""),
    ("ventes", "Dans quel compte imputer une facture d'électricité ?", ""),
]


@pytest.mark.parametrize("assignee,title,body", CARDS)
def test_a_card_turn_carries_no_text_chosen_by_the_words_of_the_card(tmp_path, monkeypatch, assignee, title, body):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import SessionActor
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    profile = tmp_path / assignee
    profile.mkdir()
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'pyproject.toml').write_text('[project]\nname = "task"\n')
    kb.create_board('owned')
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title=title, body=body, assignee=assignee, workspace_kind='dir',
                                 workspace_path=str(workspace))
        kb.recompute_ready(conn)
        task = kb.claim_task(conn, task_id)
    actor = SessionActor('owner', str(profile), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(profile)), actor=actor, native_owner=True)
    params = dict(board='owned', task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
    from gateway.session_kanban import build_kanban_policy
    config = {'model': {'default': 'loop-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal', 'file']},
              'agent': {'coding_context': 'focus'}}
    policy, _secrets = build_kanban_policy(connection, params, config)
    context = json.loads(policy.kanban_json)
    # run_task submits `context['neoffice_prompt'] or 'work kanban task <id>'`: whatever the card says, nothing else.
    assert (context.get('neoffice_prompt') or f'work kanban task {task.id}') == f'work kanban task {task.id}'
    assert 'PROTOCOLE' not in policy.kanban_json


def test_no_helper_builds_a_card_prompt_from_the_card():
    from gateway import session_kanban
    from hermes_cli import kanban_db_dispatch
    assert 'neoffice_prompt' not in inspect.getsource(session_kanban)
    assert not hasattr(kanban_db_dispatch, '_neoffice_worker_prompt')
