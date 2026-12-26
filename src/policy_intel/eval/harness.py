"""Reusable evaluation harness for retrieval (and later end-to-end agent) benchmarks."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import re
import time
from typing import Any

from policy_intel.config import DEFAULT_TOP_K

DEFAULT_GOLDEN_PATH = Path("src/policy_intel/eval/golden_set.json")
DEFAULT_EVAL_DB = Path("data/eval_snapshot.db")

_DOC_CITATION_RE = re.compile(r"\[DOC:(\d+)\]")

RetrieveFn = Callable[[str, int], list[dict[str, Any]]]


def load_and_resolve_eval_samples(
    golden_path: Path,
    doc_id_map: dict[tuple[str, str], int],
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Load golden_set.json and resolve portable (source, external_id) keys to local IDs.

    Returns (resolved_samples, missing_refs) where each missing ref is
    (sample_id, source, external_id).
    """
    raw_samples = json.loads(golden_path.read_text(encoding="utf-8"))
    resolved: list[dict[str, Any]] = []
    missing: list[tuple[str, str, str]] = []

    for eval_sample in raw_samples:
        expected_ids: list[int] = []
        for ref in eval_sample.get("expected_docs", []):
            key = (str(ref["source"]), str(ref["external_id"]))
            doc_id = doc_id_map.get(key)
            if doc_id is None:
                missing.append((eval_sample["id"], key[0], key[1]))
            else:
                expected_ids.append(doc_id)

        resolved.append({**eval_sample, "expected_doc_ids": expected_ids})

    return resolved, missing


def _dedupe_doc_ids_in_rank_order(results: list[dict[str, Any]]) -> list[int]:
    """Keep unique document_ids in first-seen rank order (one doc can have multiple chunks)."""
    seen: set[int] = set()
    ordered: list[int] = []
    for item in results:
        doc_id = int(item["document_id"])
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def eval_retrieval(
    eval_samples: list[dict[str, Any]],
    retrieve_fn: RetrieveFn,
    *,
    name: str,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Benchmark any retrieve_fn(query, top_k) across answerable golden eval_samples."""
    answerable = [
        s for s in eval_samples if s.get("answerable") and s.get("expected_doc_ids")
    ]
    per_sample: list[dict[str, Any]] = []

    for eval_sample in answerable:
        expected = set(eval_sample["expected_doc_ids"])
        t0 = time.perf_counter()
        raw_hits = retrieve_fn(eval_sample["question"], top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        ranked_doc_ids = _dedupe_doc_ids_in_rank_order(raw_hits)[:top_k]
        matched = expected.intersection(ranked_doc_ids)
        recall = len(matched) / len(expected)
        hit = 1.0 if matched else 0.0

        first_rank = next(
            (idx for idx, did in enumerate(ranked_doc_ids, start=1) if did in expected),
            None,
        )
        mrr = (1.0 / first_rank) if first_rank is not None else 0.0

        per_sample.append(
            {
                "id": eval_sample["id"],
                "recall": recall,
                "hit": hit,
                "mrr": mrr,
                "latency_ms": latency_ms,
                "expected_doc_ids": sorted(expected),
                "retrieved_doc_ids": ranked_doc_ids,
            }
        )

    n = len(per_sample)
    return {
        "name": name,
        "top_k": top_k,
        "num_samples": n,
        "recall_at_k": sum(r["recall"] for r in per_sample) / n if n else 0.0,
        "hit_at_k": sum(r["hit"] for r in per_sample) / n if n else 0.0,
        "mrr": sum(r["mrr"] for r in per_sample) / n if n else 0.0,
        "avg_latency_ms": sum(r["latency_ms"] for r in per_sample) / n if n else 0.0,
        "per_sample": per_sample,
    }


def format_retrieval_summary(
    stats: dict[str, Any],
    db_path: Path,
    missing_refs: list[tuple[str, str, str]],
    results: list[dict[str, Any]],
) -> str:
    """Format corpus stats and retrieval comparison table for stdout."""
    lines = [
        f"DB: {db_path} | docs={stats['doc_count']} "
        f"| range={stats['min_published_at']}..{stats['max_published_at']} "
        f"| missing_expected={len(missing_refs)}",
    ]
    if missing_refs:
        for sid, src, ext in missing_refs:
            lines.append(f"  WARNING: {sid} missing doc {src}:{ext}")

    top_k = results[0]["top_k"] if results else DEFAULT_TOP_K
    lines.extend(
        [
            "",
            f"{'Strategy':<20} | {'Samples':>7} | {f'Recall@{top_k}':>8} | {f'Hit@{top_k}':>6} | {'MRR':>6} | {'Avg ms':>8}",
            "-" * 70,
        ]
    )
    for res in results:
        lines.append(
            f"{res['name']:<20} | {res['num_samples']:>7} | "
            f"{res['recall_at_k']:>8.3f} | {res['hit_at_k']:>6.3f} | "
            f"{res['mrr']:>6.3f} | {res['avg_latency_ms']:>8.1f}"
        )
    return "\n".join(lines)


def extract_cited_doc_ids(answer: str) -> set[int]:
    """Extract unique integer document IDs cited as [DOC:<id>] in an agent answer."""
    return {int(match) for match in _DOC_CITATION_RE.findall(answer or "")}


def extract_retrieved_context(tool_calls: list[dict[str, Any]]) -> str:
    """Collect only snippets and full releases actually returned by agent tool calls."""
    blocks: list[str] = []
    for call in tool_calls:
        name = call.get("name")
        result = call.get("result")

        if name == "search_releases" and isinstance(result, list):
            for hit in result:
                if not isinstance(hit, dict) or "document_id" not in hit:
                    continue
                blocks.append(
                    f"[DOC:{hit['document_id']}] {hit.get('title') or ''} "
                    f"({hit.get('issuing_authority') or ''}, {hit.get('published_at') or ''})\n"
                    f"{hit.get('snippet') or ''}"
                )
        elif name == "get_full_release" and isinstance(result, dict) and "document_id" in result:
            blocks.append(
                f"[DOC:{result['document_id']}] {result.get('title') or ''} "
                f"({result.get('issuing_authority') or ''}, {result.get('published_at') or ''})\n"
                f"{result.get('parsed_content') or ''}"
            )

    return "\n\n---\n\n".join(blocks)

