# //// Neoffice — added file (no upstream equivalent): the tests of the read memo of a worker's session row (#3081).
"""The read memo of a worker's own session row (#3081, Neoffice): a repeated read costs one round trip to the owner, not one each.

Off (a store that no worker start turned on), every read goes to the owner exactly as before: the same calls and the same journal. On
(every worker since 16.12.2026, no feature key), a read repeated inside the window is served from memory until anything else is
written, what the caller gets is always a copy, and nothing is served while a write failed or waits for its receipt (the read then
takes upstream's path, which raises)."""
import copy

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError

ROW = {'id': 's', 'title': 'a title', 'compression_fallback_streak': 0, 'nested': {'k': [1, 2]}}


class Owner:
    """A stand-in for the owner: records every persist operation and answers reads with the row it holds."""

    def __init__(self):
        self.calls = []
        self.row = copy.deepcopy(ROW)
        self.busy = set()          # operations that fail while the owner is "busy"

    def __call__(self, method, **params):
        operation = params.get('operation')
        self.calls.append((method, operation))
        if operation in self.busy:
            raise TimeoutError('owner busy')
        if operation == 'compression.context':
            return {'session': copy.deepcopy(self.row)}
        if operation == 'compression.lineage':
            return {'readable_ids': ['s'], 'lineage': ['s'], 'root': 's'}
        return {'value': None}


def make(tmp_path, memo, owner=None):
    owner = owner or Owner()
    store = RuntimeSessionStore(owner, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    store.read_memo_enabled = memo
    return store, owner


def reads(owner):
    return [c for c in owner.calls if c[1] == 'compression.context']


def test_off_every_read_goes_to_the_owner_as_before(tmp_path):
    store, owner = make(tmp_path, memo=False)
    try:
        for _ in range(3):
            assert store.get_session('s') == ROW
        assert owner.calls == [('worker.persist', 'compression.context')] * 3   # what upstream sends: golden of the unmodified code
        assert store.journal['pending'] == []
        assert store.read_memo_enabled is False and store._read_memo is None
    finally:
        store.close()


def test_on_a_repeated_read_is_one_round_trip(tmp_path):
    store, owner = make(tmp_path, memo=True)
    try:
        for _ in range(7):
            assert store.get_session('s') == ROW
        assert len(reads(owner)) == 1
    finally:
        store.close()


def test_on_what_the_caller_gets_is_a_copy(tmp_path):
    store, owner = make(tmp_path, memo=True)
    try:
        first = store.get_session('s')
        first['nested']['k'].append(99)
        first['title'] = 'changed by the caller'
        again = store.get_session('s')
        assert again == ROW                     # the memo was not touched through the first copy
        again['title'] = 'changed again'
        assert store.get_session('s') == ROW    # nor through the one served from memory
    finally:
        store.close()


def test_on_a_write_goes_to_the_owner_and_the_next_read_too(tmp_path):
    store, owner = make(tmp_path, memo=True)
    try:
        store.get_session('s')
        owner.row['title'] = 'written meanwhile'
        store.update_system_prompt('s', 'a new prompt')           # any operation but a read
        assert store.get_session('s')['title'] == 'written meanwhile'
        assert len(reads(owner)) == 2
    finally:
        store.close()


def test_on_an_operation_the_memo_does_not_know_counts_as_a_write(tmp_path):
    """An upstream rename can only cost the gain: a name that is not in READ_ONLY_OPERATIONS drops the memo."""
    store, owner = make(tmp_path, memo=True)
    try:
        store.get_session('s')
        store._apply('some.new.upstream.operation', {})
        assert store._read_memo is None
        store.get_session('s')
        assert len(reads(owner)) == 2
    finally:
        store.close()


def test_the_names_the_memo_knows_are_the_ones_the_store_sends(tmp_path):
    """The merge alarm: if upstream renames what get_session or the lineage read sends, this fails in the fork's CI, not in a pole."""
    store, owner = make(tmp_path, memo=False)
    try:
        store.get_session('s')
        store.get_compression_lineage('s')
        assert [c[1] for c in owner.calls] == list(store.READ_ONLY_OPERATIONS)
    finally:
        store.close()


def test_on_a_read_of_the_lineage_does_not_drop_the_memo(tmp_path):
    store, owner = make(tmp_path, memo=True)
    try:
        store.get_session('s')
        store.get_compression_lineage('s')
        store.get_session('s')
        assert len(reads(owner)) == 1
    finally:
        store.close()


def test_on_the_memo_lasts_its_window_and_not_longer(tmp_path, monkeypatch):
    import time
    clock = [1000.0]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    store, owner = make(tmp_path, memo=True)
    try:
        store.get_session('s')
        clock[0] += store.READ_MEMO_TTL_S - 0.1
        store.get_session('s')
        assert len(reads(owner)) == 1
        clock[0] += 0.2
        store.get_session('s')
        assert len(reads(owner)) == 2
    finally:
        store.close()


def test_on_a_failed_read_leaves_nothing_behind(tmp_path):
    owner = Owner()
    owner.busy = {'compression.context'}
    store, _ = make(tmp_path, memo=True, owner=owner)
    try:
        with pytest.raises(TimeoutError):
            store.get_session('s')
        assert store._read_memo is None
        owner.busy = set()
        store.retry_pending()
        assert store.get_session('s') == ROW
    finally:
        store.close()


def test_on_a_failed_lineage_read_is_not_hidden_by_the_memo(tmp_path):
    """S1 of the review: a read of the row, then a failed read of the lineage (owner busy): upstream's next get_session raises; so must this."""
    for memo in (False, True):
        owner = Owner()
        store, _ = make(tmp_path / f'memo-{memo}', memo=memo, owner=owner)
        try:
            assert store.get_session('s') == ROW
            owner.busy = {'compression.lineage'}
            with pytest.raises(TimeoutError):
                store.get_compression_lineage('s')
            assert store.failure and store.journal['pending']
            with pytest.raises(WorkerPersistenceError):
                store.get_session('s')                   # the same error with the memo as without
            owner.busy = set()
            store.retry_pending()
            assert store.get_session('s') == ROW         # and after the retry the read works again
        finally:
            store.close()


def test_on_a_pending_receipt_is_not_hidden_by_the_memo(tmp_path):
    owner = Owner()
    store, _ = make(tmp_path, memo=True, owner=owner)
    try:
        store.get_session('s')
        store.journal['pending'].append({'sequence': 99, 'operation': 'usage.main', 'payload': {}})
        with pytest.raises(WorkerPersistenceError):
            store.get_session('s')
        assert store._read_memo is None
    finally:
        store.journal['pending'].clear()
        store.close()


def test_on_a_row_that_is_not_a_mapping_is_not_kept(tmp_path):
    owner = Owner()
    store, _ = make(tmp_path, memo=True, owner=owner)
    try:
        owner.row = None
        assert store.get_session('s') is None
        assert store._read_memo is None
        assert store.get_session('s') is None and len(reads(owner)) == 2
    finally:
        store.close()


def test_on_another_session_is_never_served_from_the_memo(tmp_path):
    owner = Owner()
    store, _ = make(tmp_path, memo=True, owner=owner)
    try:
        store.get_session('s')
        with pytest.raises(WorkerPersistenceError):
            store.get_session('another')        # upstream refuses a session that is not the lineage's: so does the memo path
    finally:
        store.close()
