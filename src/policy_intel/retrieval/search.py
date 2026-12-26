"""Hybrid retrieval combining FTS5 BM25 and sqlite-vec via Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sqlite3
from typing import Any

from policy_intel.config import DB_PATH, DEFAULT_TOP_K, RRF_K, SEARCH_CANDIDATE_POOL, SEARCH_MODE
from policy_intel.retrieval.embedder import embed_query
from policy_intel.storage.db import get_connection, search_fts, search_vec


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    rrf_k: int = RRF_K,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion (RRF).

    Score contribution from each list is 1 / (rrf_k + rank), using 1-based ranks.
    """
    scores: dict[int, float] = {}
    items_by_id: dict[int, dict[str, Any]] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            chunk_id = int(item["chunk_id"])
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))
            if chunk_id not in items_by_id:
                items_by_id[chunk_id] = {
                    "chunk_id": chunk_id,
                    "document_id": item["document_id"],
                    "external_id": item["external_id"],
                    "title": item["title"],
                    "issuing_authority": item["issuing_authority"],
                    "published_at": item["published_at"],
                    "url": item["url"],
                    "chunk_index": item["chunk_index"],
                    "chunk_text": item["chunk_text"],
                }

    ranked_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    fused: list[dict[str, Any]] = []
    for chunk_id in ranked_ids[:top_k]:
        merged = dict(items_by_id[chunk_id])
        merged["rrf_score"] = scores[chunk_id]
        fused.append(merged)
    return fused


def search_chunks(
    query: str,
    issuing_authority: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    *,
    mode: str = SEARCH_MODE,
    conn: sqlite3.Connection | None = None,
    db_path: Path = DB_PATH,
    embed_fn: Callable[[str], list[float]] = embed_query,
    candidate_pool: int = SEARCH_CANDIDATE_POOL,
    rrf_k: int = RRF_K,
) -> list[dict[str, Any]]:
    """Run search in the configured mode ('bm25', 'vector', or 'hybrid') with metadata filters."""
    if mode not in {"bm25", "vector", "hybrid"}:
        raise ValueError(f"Invalid search mode {mode!r}; expected 'bm25', 'vector', or 'hybrid'")
    if not query.strip() or top_k <= 0:
        return []

    limit = max(candidate_pool, top_k)

    def _run(active_conn: sqlite3.Connection) -> list[dict[str, Any]]:
        if mode == "bm25":
            return search_fts(
                active_conn,
                query,
                issuing_authority=issuing_authority,
                date_from=date_from,
                date_to=date_to,
                limit=top_k,
            )

        query_embedding = embed_fn(query)
        if mode == "vector":
            return search_vec(
                active_conn,
                query_embedding,
                issuing_authority=issuing_authority,
                date_from=date_from,
                date_to=date_to,
                limit=top_k,
            )

        fts_results = search_fts(
            active_conn,
            query,
            issuing_authority=issuing_authority,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )
        vec_results = search_vec(
            active_conn,
            query_embedding,
            issuing_authority=issuing_authority,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )
        return reciprocal_rank_fusion([fts_results, vec_results], rrf_k=rrf_k, top_k=top_k)

    if conn is not None:
        return _run(conn)

    with get_connection(db_path) as managed_conn:
        return _run(managed_conn)

