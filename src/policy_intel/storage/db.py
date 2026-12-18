"""SQLite connection management, schema initialization, and migrations."""


from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

from policy_intel.config import DB_PATH

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 1
# Maps target version -> migration function (e.g. {2: _migrate_v1_to_v2})
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {}


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """
    Ensures db_path's parent dir exists, and provides a context manager
    that yields a SQLite connection ready for use.
    """
    conn = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        # Read rows like a dict
        conn.row_factory = sqlite3.Row
        # Allow reads when something is writing to DB
        conn.execute("PRAGMA journal_mode=WAL")
        # Use foreign keys
        conn.execute("PRAGMA foreign_keys=ON")
        # Wait for 5 seconds if DB is locked
        conn.execute("PRAGMA busy_timeout=5000")
        with conn: # For committing transactions
            yield conn
    finally:
        if conn is not None:
            conn.close()


def _get_user_version(conn: sqlite3.Connection) -> int:
    """
    Returns the current user_version of the DB, defaulting to 0 if not set.
    """
    user_version = conn.execute("PRAGMA user_version").fetchone()[0]
    if user_version is None:
        return 0
    return int(user_version)


def _set_user_version(conn: sqlite3.Connection, version: int) -> None:
    """
    Set the user_version pragma.
    """
    conn.execute(f"PRAGMA user_version = {int(version)}")


def init_db(db_path: Path = DB_PATH) -> None:
    """
    Initialise the database using SCHEMA_PATH and apply any pending migrations.
    """
    with get_connection(db_path) as conn:
        version = _get_user_version(conn)
        if version == 0:
            schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
            _set_user_version(conn, SCHEMA_VERSION)
            return

        if version > SCHEMA_VERSION:
            raise RuntimeError(f"Database version {version} is newer than schema version {SCHEMA_VERSION} in code")

        for target in range(version + 1, SCHEMA_VERSION + 1):
            MIGRATIONS[target](conn)
            _set_user_version(conn, target)


def document_exists(conn: sqlite3.Connection, source: str, external_id: str) -> bool:
    """Return True if a document with (source, external_id) is already stored."""
    row = conn.execute(
        "SELECT 1 FROM documents WHERE source = ? AND external_id = ? LIMIT 1",
        (source, external_id),
    ).fetchone()
    return row is not None


def upsert_document(conn: sqlite3.Connection, doc: dict[str, Any]) -> int:
    """Insert a document or update it only if raw_content_hash changed; return its row id."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {
        "source": doc["source"],
        "external_id": doc["external_id"],
        "title": doc.get("title"),
        "subtitle": doc.get("subtitle"),
        "url": doc["url"],
        "raw_content_path": doc["raw_content_path"],
        "raw_content_hash": doc["raw_content_hash"],
        "parsed_content": doc["parsed_content"],
        "issuing_authority": doc["issuing_authority"],
        "published_at": doc["published_at"],
        "created_at": now,
        "updated_at": now,
    }
    row = conn.execute(
        """
        INSERT INTO documents (
            source,
            external_id,
            title,
            subtitle,
            url,
            raw_content_path,
            raw_content_hash,
            parsed_content,
            issuing_authority,
            published_at,
            created_at,
            updated_at
        )
        VALUES (
            :source,
            :external_id,
            :title,
            :subtitle,
            :url,
            :raw_content_path,
            :raw_content_hash,
            :parsed_content,
            :issuing_authority,
            :published_at,
            :created_at,
            :updated_at
        )
        ON CONFLICT(source, external_id) DO UPDATE SET
            title = excluded.title,
            subtitle = excluded.subtitle,
            url = excluded.url,
            raw_content_path = excluded.raw_content_path,
            raw_content_hash = excluded.raw_content_hash,
            parsed_content = excluded.parsed_content,
            issuing_authority = excluded.issuing_authority,
            published_at = excluded.published_at,
            updated_at = excluded.updated_at
        WHERE documents.raw_content_hash != excluded.raw_content_hash
        RETURNING id
        """,
        params,
    ).fetchone()
    if row is not None:
        return int(row[0])

    existing = conn.execute(
        "SELECT id FROM documents WHERE source = ? AND external_id = ?",
        (doc["source"], doc["external_id"]),
    ).fetchone()
    if existing is None:
        raise RuntimeError(
            f"Failed to upsert or locate document ({doc['source']}, {doc['external_id']})"
        )
    return int(existing[0])
