# //// Neoffice — added file (no upstream equivalent)
"""A gateway's stop and start leave the receipts of ended conversations unread (neoffice-maintenance#3049).

Every local session keeps its receipt for good. The stop loaded them all one by one to look for ACP sessions to end, and
the start read every value to find the open ones: with 22 000 receipts over nine stores the stop outlasted its 60 s
watchdog and the start took 4 min 30. Real authority and SQLite; the selection is held to upstream's own query.
"""
import pytest

from tests.gateway.test_local_session_orphan_end import _create, _owner, _viewer

# Upstream's boot query, as it stands before this change: it reads every receipt's value.
UPSTREAM_BOOT_SQL = (
    "SELECT m.key FROM state_meta m LEFT JOIN sessions s "
    "ON s.id = CASE WHEN json_valid(m.value) THEN json_extract(m.value, '$.entry.session_id') END "
    "WHERE m.key LIKE ? AND (s.ended_at IS NULL OR s.end_reason = 'compression' "
    "OR EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id = substr(m.key, ?) "
    "AND a.status IN ('queued','started','unknown')) "
    "OR EXISTS (SELECT 1 FROM state_meta c WHERE c.key = ? || substr(m.key, ?)))")


def _end(authority, sid, target=None, reason='cli_close'):
    from hermes_state_local import end_idle_local_session
    assert end_idle_local_session(authority.db, epoch=authority.epoch, session_id=sid, target_id=target or sid,
                                  reason=reason)


async def _every_kind(authority):
    """One local session of each kind boot tells apart: ``{kind: owner id}``."""
    from gateway.session_contract import Submission
    from gateway.session_viewer_close import CLOSE_PREFIX
    from hermes_state_local import local_receipt

    kinds = {name: _create(authority, name).session_id for name in (
        'open', 'ended', 'reset then open', 'reset then ended', 'ended with input', 'ended with a close',
        'compressed away')}
    store = authority.runner.session_store
    for name in ('reset then open', 'reset then ended'):
        store.reset_session(authority.sessions[kinds[name]].route)
    _end(authority, kinds['ended'])
    _end(authority, kinds['reset then ended'],
         local_receipt(authority.db, kinds['reset then ended'])['entry']['session_id'])
    _end(authority, kinds['ended with a close'])
    authority.db.set_meta(CLOSE_PREFIX + kinds['ended with a close'], '{}')
    _end(authority, kinds['compressed away'], reason='compression')
    authority._schedule = lambda ref: None
    from gateway.session_contract import SessionRef
    ref = SessionRef(authority.profile_id, kinds['ended with input'])
    await authority.submit(_viewer(authority).actor, Submission('waits', ref, {'text': 'later'}, 'queue'))
    with authority.db._read_ctx() as conn:
        assert conn.execute('SELECT 1 FROM session_admissions WHERE target_session_id=?', (ref.session_id,)).fetchone()
    authority.db._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET ended_at=1.0, end_reason='cli_close' WHERE id=?", (ref.session_id,)))
    return kinds


@pytest.mark.asyncio
async def test_the_receipts_boot_restores_are_the_ones_upstream_finds(tmp_path, monkeypatch):
    from gateway.session_local_recovery import local_receipt_ids
    from gateway.session_viewer_close import CLOSE_PREFIX
    from hermes_state_local import POLICY_PREFIX

    authority, _ = await _owner(tmp_path, monkeypatch)
    kinds = await _every_kind(authority)
    start = len(POLICY_PREFIX) + 1
    with authority.db._read_ctx() as conn:
        upstream = {row[0][len(POLICY_PREFIX):] for row in conn.execute(
            UPSTREAM_BOOT_SQL, (POLICY_PREFIX + '%', start, CLOSE_PREFIX, start))}
    found = local_receipt_ids(authority)
    assert len(found) == len(set(found)) and set(found) == upstream
    assert upstream == set(kinds.values()) - {kinds['ended'], kinds['reset then ended']}


@pytest.mark.asyncio
async def test_the_stop_opens_no_receipt_of_an_ended_conversation(tmp_path, monkeypatch):
    from gateway import session_acp_lifecycle
    from hermes_state_local import local_receipt

    authority, _ = await _owner(tmp_path, monkeypatch)
    live = _create(authority, 'ongoing').session_id
    moved = _create(authority, 'moved on').session_id
    authority.runner.session_store.reset_session(authority.sessions[moved].route)
    for number in range(5):
        _end(authority, _create(authority, f'finished {number}').session_id)
    opened = []
    monkeypatch.setattr(session_acp_lifecycle, 'local_receipt',
                        lambda db, sid: (opened.append(sid), local_receipt(db, sid))[1])
    assert session_acp_lifecycle.end_idle_acp_sessions(authority) == 0
    assert sorted(opened) == sorted([live, moved])


@pytest.mark.asyncio
async def test_a_store_with_no_messaging_session_reads_no_receipt_for_a_handoff(tmp_path, monkeypatch):
    import hermes_state_local
    from gateway.session_local_recovery import release_handed_off_receipts

    authority, _ = await _owner(tmp_path, monkeypatch)
    _create(authority, 'ongoing')
    asked = []
    monkeypatch.setattr(hermes_state_local, 'moved_receipts', lambda conn, *ids: (asked.append(1), {})[1])
    release_handed_off_receipts(authority.db, epoch=authority.epoch)
    assert asked == []
    authority.db.create_session('chat', 'telegram')
    release_handed_off_receipts(authority.db, epoch=authority.epoch)
    assert asked == [1]
