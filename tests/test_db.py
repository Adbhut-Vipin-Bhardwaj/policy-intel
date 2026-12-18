"""Unit tests for SQLite connection and schema initialization."""

from pathlib import Path
import pytest

from policy_intel.storage.db import (
    SCHEMA_VERSION,
    document_exists,
    get_connection,
    init_db,
    upsert_document,
)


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


def _sample_doc(**overrides: str | None) -> dict[str, str | None]:
    """Build a valid document payload with optional field overrides."""
    doc: dict[str, str | None] = {
        "source": "pib",
        "external_id": "2026001",
        "title": "Sample Policy Release",
        "subtitle": None,
        "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2026001",
        "raw_content_path": "data/raw/pib/2026-12-13/2026001.html",
        "raw_content_hash": "hash_v1",
        "parsed_content": "# Heading\n\nBody text.",
        "issuing_authority": "Ministry of Finance",
        "published_at": "2026-12-13T09:00:00Z",
    }
    doc.update(overrides)
    return doc


def test_document_exists_before_and_after_upsert(tmp_path: Path) -> None:
    """document_exists returns False before insert and True after upsert."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    doc = _sample_doc()

    with get_connection(db_path) as conn:
        assert document_exists(conn, "pib", "2026001") is False
        doc_id = upsert_document(conn, doc)
        assert isinstance(doc_id, int)
        assert document_exists(conn, "pib", "2026001") is True


def test_upsert_document_skips_unchanged_hash(tmp_path: Path) -> None:
    """Re-upserting with the same raw_content_hash skips updating the row."""
    db_path = tmp_path / "test.db"
    init_db(db_path)

    with get_connection(db_path) as conn:
        first_id = upsert_document(conn, _sample_doc())
        second_id = upsert_document(
            conn,
            _sample_doc(parsed_content="Should not overwrite"),
        )
        row = conn.execute(
            "SELECT COUNT(*) AS cnt, parsed_content FROM documents WHERE id = ?",
            (first_id,),
        ).fetchone()

        assert second_id == first_id
        assert row["cnt"] == 1
        assert row["parsed_content"] == "# Heading\n\nBody text."


def test_upsert_document_updates_when_hash_changes(tmp_path: Path) -> None:
    """Re-upserting with a new raw_content_hash updates content and keeps created_at."""
    db_path = tmp_path / "test.db"
    init_db(db_path)

    with get_connection(db_path) as conn:
        first_id = upsert_document(conn, _sample_doc())
        created_before = conn.execute(
            "SELECT created_at FROM documents WHERE id = ?", (first_id,)
        ).fetchone()["created_at"]

        second_id = upsert_document(
            conn,
            _sample_doc(raw_content_hash="hash_v2", parsed_content="Updated content"),
        )
        row = conn.execute(
            "SELECT COUNT(*) AS cnt, parsed_content, created_at, raw_content_hash "
            "FROM documents WHERE id = ?",
            (first_id,),
        ).fetchone()

        assert second_id == first_id
        assert row["cnt"] == 1
        assert row["parsed_content"] == "Updated content"
        assert row["raw_content_hash"] == "hash_v2"
        assert row["created_at"] == created_before
