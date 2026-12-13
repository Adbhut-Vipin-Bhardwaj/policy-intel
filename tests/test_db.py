"""Unit tests for SQLite connection and schema initialization."""

from pathlib import Path
import pytest

from policy_intel.storage.db import SCHEMA_VERSION, get_connection, init_db


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    """Calling init_db twice creates the schema cleanly without errors."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='documents'")
        assert cursor.fetchone() is not None
        cursor.execute("PRAGMA user_version")
        assert cursor.fetchone()[0] == SCHEMA_VERSION


def test_get_connection_enables_pragmas(tmp_path: Path) -> None:
    """Connection enables foreign_keys and WAL journal mode."""
    db_path = tmp_path / "test.db"
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys")
        assert cursor.fetchone()[0] == 1
        cursor.execute("PRAGMA journal_mode")
        assert cursor.fetchone()[0] == "wal"


def test_init_db_rejects_newer_schema_version(tmp_path: Path) -> None:
    """init_db raises RuntimeError if DB user_version is ahead of code."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError):
        init_db(db_path)
