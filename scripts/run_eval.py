"""CLI entrypoint to run retrieval benchmarks against the golden eval set."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from policy_intel.config import DEFAULT_TOP_K
from policy_intel.eval.harness import (
    DEFAULT_EVAL_DB,
    DEFAULT_GOLDEN_PATH,
    eval_retrieval,
    format_retrieval_summary,
    load_and_resolve_eval_samples,
)
from policy_intel.retrieval.embedder import embed_query
from policy_intel.retrieval.search import search_chunks
from policy_intel.storage.db import (
    get_connection,
    get_corpus_stats,
    get_document_id_map,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval benchmarks on golden_set.json.")
    parser.add_argument("--db", type=Path, default=DEFAULT_EVAL_DB)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    # Warm up the embedding model once so cold-start load time doesn't skew latency.
    embed_query("warmup")

    with get_connection(args.db) as conn:
        stats = get_corpus_stats(conn)
        doc_id_map = get_document_id_map(conn)
        eval_samples, missing_refs = load_and_resolve_eval_samples(args.golden, doc_id_map)

        def vector_only(query: str, top_k: int) -> list[dict[str, Any]]:
            return search_chunks(query, top_k=top_k, mode="vector", conn=conn, embed_fn=embed_query)

        def bm25_only(query: str, top_k: int) -> list[dict[str, Any]]:
            return search_chunks(query, top_k=top_k, mode="bm25", conn=conn, embed_fn=embed_query)

        def hybrid_rrf(query: str, top_k: int) -> list[dict[str, Any]]:
            return search_chunks(query, top_k=top_k, mode="hybrid", conn=conn, embed_fn=embed_query)

        results = [
            eval_retrieval(eval_samples, vector_only, name="vector_only", top_k=args.top_k),
            eval_retrieval(eval_samples, bm25_only, name="bm25_only", top_k=args.top_k),
            eval_retrieval(eval_samples, hybrid_rrf, name="hybrid_rrf", top_k=args.top_k),
        ]

    print(format_retrieval_summary(stats, args.db, missing_refs, results))


if __name__ == "__main__":
    main()

