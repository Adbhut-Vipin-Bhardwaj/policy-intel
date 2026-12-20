"""Read-only tools exposed to the policy intelligence ReAct loop."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sqlite3
from typing import Any

from policy_intel.config import DB_PATH, DEFAULT_TOP_K
from policy_intel.retrieval.embedder import embed_query
from policy_intel.retrieval.search import search_chunks
from policy_intel.storage.db import get_connection, get_document_by_id


def search_releases(
    query: str,
    issuing_authority: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path = DB_PATH,
    embed_fn: Callable[[str], list[float]] = embed_query,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Search indexed policy releases and return concise citation-ready snippets."""
    hits = search_chunks(
        query,
        issuing_authority=issuing_authority,
        date_from=date_from,
        date_to=date_to,
        top_k=top_k,
        conn=conn,
        db_path=db_path,
        embed_fn=embed_fn,
    )
    return [
        {
            "document_id": hit["document_id"],
            "title": hit["title"],
            "issuing_authority": hit["issuing_authority"],
            "published_at": hit["published_at"],
            "url": hit["url"],
            "snippet": hit["chunk_text"],
        }
        for hit in hits
    ]


def get_full_release(
    document_id: int,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any] | None:
    """Fetch the full Markdown content and metadata for a single document."""
    if document_id <= 0:
        return None

    if conn is not None:
        doc = get_document_by_id(conn, document_id)
    else:
        with get_connection(db_path) as managed_conn:
            doc = get_document_by_id(managed_conn, document_id)

    if doc is None:
        return None

    return {
        "document_id": doc["id"],
        "source": doc["source"],
        "title": doc["title"],
        "subtitle": doc["subtitle"],
        "url": doc["url"],
        "issuing_authority": doc["issuing_authority"],
        "published_at": doc["published_at"],
        "parsed_content": doc["parsed_content"],
    }

