# //// Neoffice — added file (no upstream equivalent): the tests of the startup settings every worker turns on (#3081).
"""What every worker turns on at its start: the session read memo and the version cache.

Proved here: the WIRING in execute(). Whatever the policy's config says, and without reading it, the store of that worker and the
version cache of that process are on."""
# //// Neoffice — 16.12.2026: both read as on at every site, with no feature key (rule N4 of the Nora chantier). The tests of the
# //// reader of the profile's `neoffice:` section and of the key off are deleted with that reader.
from types import SimpleNamespace

import pytest

from agent import managed_worker as worker
from hermes_cli import neoffice_version_cache as cache


class Stop(Exception):
    pass


def run_execute(tmp_path, monkeypatch, config):
    """Plays worker.execute() up to the line after restore_policy; returns the store the worker built."""
    built = []

    class Store:
        read_memo_enabled = False

        def __init__(self, *args):
            built.append(self)

    frame = {'scope': {'session_id': 'sid', 'execution_id': 'x', 'epoch': 1}, 'home': str(tmp_path), 'policy': {}, 'route': 'r'}
    monkeypatch.setattr(worker, 'bind_worker_policy', lambda frame: None)
    monkeypatch.setattr('agent.runtime_session_store.WorkerRPC', lambda home: lambda *a, **k: {'owner_epoch': 1})
    monkeypatch.setattr('agent.runtime_session_store.RuntimeSessionStore', Store)
    monkeypatch.setattr('gateway.session_kanban.bind_worker_context', lambda frame: None)
    monkeypatch.setattr('tools.process_registry.process_registry.recover_from_checkpoint', lambda: None)
    read = config if callable(config) else (lambda: config)
    monkeypatch.setattr('gateway.session_policy.restore_policy', lambda data: SimpleNamespace(config=read))

    def stop(policy):
        raise Stop()
    monkeypatch.setattr('gateway.session_policy.register_worker_hooks', stop)
    with pytest.raises(Stop):
        worker.execute(frame, SimpleNamespace(send=lambda kind, **payload: None))
    assert len(built) == 1
    return built[0]


@pytest.fixture(autouse=True)
def cache_off(monkeypatch):
    monkeypatch.setattr(cache, '_enabled', False)


@pytest.mark.parametrize('config', [{'neoffice': {'session_read_memo': True, 'version_cache': True}}, {}, {'neoffice': {}},
                                    {'neoffice': 'text'}, {'neoffice': {'session_read_memo': False, 'version_cache': False}}])
def test_execute_turns_both_on_whatever_the_profile_says(tmp_path, monkeypatch, config):
    store = run_execute(tmp_path, monkeypatch, config)
    assert store.read_memo_enabled is True and cache.is_enabled() is True


def test_execute_reads_no_config_for_them(tmp_path, monkeypatch):
    def unreadable():
        raise AssertionError('the profile config was read')

    store = run_execute(tmp_path, monkeypatch, unreadable)
    assert store.read_memo_enabled is True and cache.is_enabled() is True
