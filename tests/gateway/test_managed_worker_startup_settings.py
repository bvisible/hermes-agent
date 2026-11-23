# //// Neoffice — added file (no upstream equivalent): the tests of the startup settings a worker reads from its profile (#3081).
"""What the worker turns on from the profile's `neoffice:` section: the session read memo and the version cache.

Two things are proved: the reader (anything but the boolean True is off, a `neoffice` that is no mapping is off and never an error), and
the WIRING in execute(): the key that the policy's config carries reaches the store of that worker and the version cache of that process."""
from types import SimpleNamespace

import pytest

from agent import managed_worker as worker
from hermes_cli import neoffice_version_cache as cache


@pytest.mark.parametrize('reader,name', [(worker.session_read_memo_on, 'session_read_memo'), (worker.version_cache_on, 'version_cache')])
def test_only_the_boolean_true_is_on(reader, name):
    assert reader({'neoffice': {name: True}}) is True
    for config in (None, {}, [], 'text', 3, {'neoffice': None}, {'neoffice': {}}, {'neoffice': 'text'}, {'neoffice': [name]},
                   {'neoffice': {name: False}}, {'neoffice': {name: 'true'}}, {'neoffice': {name: 1}}, {'neoffice': {name: None}},
                   {'other': {name: True}}):
        assert reader(config) is False, config


def test_the_two_flags_are_independent():
    assert worker.session_read_memo_on({'neoffice': {'version_cache': True}}) is False
    assert worker.version_cache_on({'neoffice': {'session_read_memo': True}}) is False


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
    monkeypatch.setattr('gateway.session_policy.restore_policy', lambda data: SimpleNamespace(config=lambda: config))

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


def test_execute_turns_on_what_the_profile_asks(tmp_path, monkeypatch):
    store = run_execute(tmp_path, monkeypatch, {'neoffice': {'session_read_memo': True, 'version_cache': True}})
    assert store.read_memo_enabled is True and cache.is_enabled() is True


def test_execute_turns_on_only_what_the_profile_asks(tmp_path, monkeypatch):
    store = run_execute(tmp_path, monkeypatch, {'neoffice': {'session_read_memo': True}})
    assert store.read_memo_enabled is True and cache.is_enabled() is False
    monkeypatch.setattr(cache, '_enabled', False)
    store = run_execute(tmp_path, monkeypatch, {'neoffice': {'version_cache': True}})
    assert store.read_memo_enabled is False and cache.is_enabled() is True


@pytest.mark.parametrize('config', [{}, {'neoffice': {}}, {'neoffice': 'text'}, {'neoffice': {'session_read_memo': 'true'}}])
def test_execute_turns_nothing_on_without_the_boolean(tmp_path, monkeypatch, config):
    store = run_execute(tmp_path, monkeypatch, config)
    assert store.read_memo_enabled is False and cache.is_enabled() is False
