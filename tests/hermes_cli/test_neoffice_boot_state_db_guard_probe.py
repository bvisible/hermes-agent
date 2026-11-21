"""The boot guard bounds its integrity check: a big state.db gets the cheap probe, a small one the full walk (#3191).

//// Neoffice — added file (no upstream equivalent)

A database whose data pages are damaged but whose header and schema are intact tells the two paths apart: only a full
``PRAGMA integrity_check`` sees the damage. Real SQLite files, no mock of the check itself.
"""

import sqlite3

import pytest

from hermes_cli import post_update


@pytest.fixture()
def damaged_data_page_db(tmp_path, monkeypatch):
    """A state.db with an intact header and schema and one destroyed data page."""
    path = tmp_path / "state.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA page_size = 4096")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, body TEXT)")
    conn.executemany("INSERT INTO messages (body) VALUES (?)", [("x" * 300 + str(i),) for i in range(400)])
    conn.commit()
    conn.close()
    raw = bytearray(path.read_bytes())
    assert len(raw) > 8 * 4096, "the fixture needs several data pages"
    start = 5 * 4096  # a leaf page of the table, far from page 1 (header + schema)
    for offset in range(start + 16, start + 4096):
        raw[offset] = 0xA5
    path.write_bytes(bytes(raw))
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    return path


def test_the_probe_alone_does_not_see_a_damaged_data_page(damaged_data_page_db):
    """The premise of the other two tests: the damage is invisible to the header + schema probe."""
    from hermes_cli.backup import verify_sqlite_integrity

    assert verify_sqlite_integrity(damaged_data_page_db, max_bytes=1)["valid"] is True
    assert verify_sqlite_integrity(damaged_data_page_db)["valid"] is False


def test_a_database_above_the_boot_cap_gets_the_probe(damaged_data_page_db, monkeypatch):
    monkeypatch.setattr(post_update, "BOOT_STATE_DB_INTEGRITY_MAX_BYTES", 1, raising=False)
    assert post_update.step_state_db_guard() == {"ok": True}


def test_a_database_under_the_boot_cap_keeps_the_full_check(damaged_data_page_db, monkeypatch):
    monkeypatch.setattr(post_update, "BOOT_STATE_DB_INTEGRITY_MAX_BYTES", 64 << 20, raising=False)
    result = post_update.step_state_db_guard()
    assert result["ok"] is False
    assert "integrity" in result["error"] or "malformed" in result["error"]


def test_the_default_cap_is_small_next_to_a_pole_history():
    """A pole's history is 0.7 to 1.4 GB on a test instance: far above the cap, so a revision change no longer walks it."""
    assert post_update.BOOT_STATE_DB_INTEGRITY_MAX_BYTES == 64 << 20
