"""SQLite connection management, schema initialization, and migrations."""


from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any

import sqlite_vec

from policy_intel.config import DB_PATH, EMBEDDING_DIM

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 3
# Maps target version -> migration function (e.g. {2: _migrate_v1_to_v2})
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {}


def _create_vec_table(conn: sqlite3.Connection, embedding_dim: int = EMBEDDING_DIM) -> None:
    """Create the sqlite-vec virtual table using the configured embedding dimension."""
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding float[{int(embedding_dim)}]
        )
        """
    )


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Add chunks, chunks_fts triggers, and chunks_vec for Milestone 2."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            UNIQUE(document_id, chunk_index)
        ) STRICT;

        CREATE INDEX IF NOT EXISTS idx_chunks_document_id
        ON chunks(document_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_text,
            content='chunks',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
        END;

        CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text) VALUES ('delete', old.id, old.chunk_text);
        END;

        CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text) VALUES ('delete', old.id, old.chunk_text);
            INSERT INTO chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
        END;
        """
    )
    _create_vec_table(conn, EMBEDDING_DIM)


def _migrate_v2_to_v3(conn: sqlite3.Connection) -> None:
    """Rebuild chunks_fts with Porter stemming without touching chunks or chunks_vec."""
    conn.executescript(
        """
        DROP TRIGGER IF EXISTS chunks_ai;
        DROP TRIGGER IF EXISTS chunks_ad;
        DROP TRIGGER IF EXISTS chunks_au;
        DROP TABLE IF EXISTS chunks_fts;

        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_text,
            content='chunks',
            content_rowid='id',
            tokenize='porter unicode61'
        );

        CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
        END;

        CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text) VALUES ('delete', old.id, old.chunk_text);
        END;

        CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text) VALUES ('delete', old.id, old.chunk_text);
            INSERT INTO chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
        END;

        INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');
        """
    )


MIGRATIONS[2] = _migrate_v1_to_v2
MIGRATIONS[3] = _migrate_v2_to_v3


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
        # Load sqlite-vec, then immediately disable extension loading for safety
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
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
            _create_vec_table(conn, EMBEDDING_DIM)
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


def replace_document_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    chunks: list[dict[str, Any]],
) -> list[int]:
    """Atomically replace all chunks, FTS entries, and vector embeddings for a document."""
    with conn:
        # vec0 virtual tables don't support ON DELETE CASCADE, so delete vec rows first
        conn.execute(
            "DELETE FROM chunks_vec WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)",
            (document_id,),
        )
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))

        chunk_ids: list[int] = []
        for chunk in chunks:
            row = conn.execute(
                """
                INSERT INTO chunks (document_id, chunk_index, chunk_text)
                VALUES (?, ?, ?)
                RETURNING id
                """,
                (document_id, chunk["chunk_index"], chunk["chunk_text"]),
            ).fetchone()
            chunk_id = int(row[0])
            conn.execute(
                "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, sqlite_vec.serialize_float32(chunk["embedding"])),
            )
            chunk_ids.append(chunk_id)

        return chunk_ids


def _build_document_filters(
    issuing_authority: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> tuple[list[str], list[Any]]:
    """Build parameterized WHERE clauses for document metadata filtering."""
    clauses: list[str] = []
    params: list[Any] = []
    if issuing_authority:
        clauses.append("d.issuing_authority = ?")
        params.append(issuing_authority)
    if date_from:
        clauses.append("d.published_at >= ?")
        params.append(date_from)
    if date_to:
        # Date-only upper bound must include the full day against UTC ISO timestamps
        upper_bound = f"{date_to}T23:59:59Z" if len(date_to) == 10 else date_to
        clauses.append("d.published_at <= ?")
        params.append(upper_bound)
    return clauses, params


def _build_fts_query(query: str) -> str:
    """Convert raw user text into a safe FTS5 OR query of quoted tokens."""
    tokens = re.findall(r"[A-Za-z0-9]+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def search_fts(
    conn: sqlite3.Connection,
    query: str,
    issuing_authority: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search chunks with FTS5 BM25 and optional metadata filters."""
    fts_query = _build_fts_query(query)
    if not fts_query or limit <= 0:
        return []

    clauses = ["chunks_fts MATCH ?"]
    params: list[Any] = [fts_query]
    filter_clauses, filter_params = _build_document_filters(
        issuing_authority=issuing_authority,
        date_from=date_from,
        date_to=date_to,
    )
    clauses.extend(filter_clauses)
    params.extend(filter_params)
    params.append(limit)

    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.external_id,
            d.title,
            d.issuing_authority,
            d.published_at,
            d.url,
            c.chunk_index,
            c.chunk_text,
            bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE {where_sql}
        ORDER BY bm25_score ASC
        LIMIT ?
        """,
        params,
    ).fetchall()
    return [dict(row) for row in rows]


def search_vec(
    conn: sqlite3.Connection,
    query_embedding: list[float],
    issuing_authority: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search chunks with sqlite-vec KNN and optional metadata pre-filtering."""
    if limit <= 0:
        return []

    filter_clauses, filter_params = _build_document_filters(
        issuing_authority=issuing_authority,
        date_from=date_from,
        date_to=date_to,
    )

    if filter_clauses:
        filter_sql = " AND ".join(filter_clauses)
        candidate_sql = f"""
            AND v.chunk_id IN (
                SELECT c.id
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE {filter_sql}
            )
        """
    else:
        candidate_sql = ""

    params: list[Any] = [sqlite_vec.serialize_float32(query_embedding), limit]
    params.extend(filter_params)

    rows = conn.execute(
        f"""
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.external_id,
            d.title,
            d.issuing_authority,
            d.published_at,
            d.url,
            c.chunk_index,
            c.chunk_text,
            v.distance
        FROM chunks_vec v
        JOIN chunks c ON c.id = v.chunk_id
        JOIN documents d ON d.id = c.document_id
        WHERE v.embedding MATCH ?
          AND k = ?
          {candidate_sql}
        ORDER BY v.distance ASC
        """,
        params,
    ).fetchall()
    return [dict(row) for row in rows]


def get_documents_for_indexing(
    conn: sqlite3.Connection,
    *,
    rebuild: bool = False,
) -> list[dict[str, Any]]:
    """Return documents needing chunking/embedding (all if rebuild=True)."""
    if rebuild:
        rows = conn.execute(
            "SELECT id, external_id, title, parsed_content FROM documents ORDER BY id ASC"
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT d.id, d.external_id, d.title, d.parsed_content
            FROM documents d
            WHERE NOT EXISTS (
                SELECT 1 FROM chunks c WHERE c.document_id = d.id
            )
            ORDER BY d.id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_document_by_id(
    conn: sqlite3.Connection,
    document_id: int,
) -> dict[str, Any] | None:
    """Return full metadata and parsed Markdown for a single document, or None."""
    row = conn.execute(
        """
        SELECT
            id,
            source,
            external_id,
            title,
            subtitle,
            url,
            issuing_authority,
            published_at,
            parsed_content
        FROM documents
        WHERE id = ?
        """,
        (document_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def get_corpus_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return document count and UTC published_at date bounds for eval reporting."""
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS doc_count,
            MIN(published_at) AS min_published_at,
            MAX(published_at) AS max_published_at
        FROM documents
        """
    ).fetchone()
    return dict(row)


def get_document_id_map(conn: sqlite3.Connection) -> dict[tuple[str, str], int]:
    """Map portable (source, external_id) keys to local document row IDs."""
    rows = conn.execute("SELECT id, source, external_id FROM documents").fetchall()
    return {(str(r["source"]), str(r["external_id"])): int(r["id"]) for r in rows}
