"""Reusable evaluation harness for retrieval (and later end-to-end agent) benchmarks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, is_dataclass
import json
import logging
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from policy_intel.agent.llm import TokenUsage
from policy_intel.config import DEFAULT_TOP_K

DEFAULT_GOLDEN_PATH = Path("src/policy_intel/eval/golden_set.json")
DEFAULT_EVAL_DB = Path("data/eval_snapshot.db")

logger = logging.getLogger(__name__)
_DOC_CITATION_RE = re.compile(r"\[((?:DOC:\d+)(?:\s*,\s*(?:DOC:)?\d+)*)\]")
_INT_RE = re.compile(r"\d+")

RetrieveFn = Callable[[str, int], list[dict[str, Any]]]
AgentFn = Callable[[str], dict[str, Any]]
JudgeFn = Callable[..., dict[str, Any]]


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
                "question": eval_sample["question"],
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
    """
    Extract unique integer document IDs from [DOC:12]
    or grouped tags like [DOC:63, DOC:38] or [DOC:7, 8].
    """
    ids: set[int] = set()
    for group in _DOC_CITATION_RE.findall(answer or ""):
        ids.update(int(num) for num in _INT_RE.findall(group))
    return ids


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


def _rate_excluding_none(values: list[bool | None]) -> tuple[float | None, int, int]:
    """Return (rate, passed, judged_count), ignoring None entries from judge errors."""
    valid = [v for v in values if v is not None]
    if not valid:
        return None, 0, 0
    passed = sum(1 for v in valid if v)
    return passed / len(valid), passed, len(valid)


def eval_agent(
    eval_samples: list[dict[str, Any]],
    agent_fn: AgentFn,
    judge_fn: JudgeFn,
    *,
    name: str = "agent",
) -> dict[str, Any]:
    """Run end-to-end agent eval with citation recall, faithfulness, correctness, and refusal checks."""
    per_sample: list[dict[str, Any]] = []
    agent_usage = TokenUsage()
    judge_usage = TokenUsage()

    total_samples = len(eval_samples)
    for idx, eval_sample in enumerate(eval_samples, start=1):
        question = eval_sample["question"]
        answerable = bool(eval_sample.get("answerable"))
        expected_ids = set(eval_sample.get("expected_doc_ids") or [])

        logger.info("[%d/%d] %s starting...", idx, total_samples, eval_sample["id"])
        t0 = time.perf_counter()
        agent_out = agent_fn(question)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        answer = str(agent_out.get("answer") or "")
        steps = int(agent_out.get("steps") or 0)
        tool_calls = agent_out.get("tool_calls") or []
        sample_agent_usage = (
            agent_out.get("usage")
            if isinstance(agent_out.get("usage"), TokenUsage)
            else TokenUsage()
        )
        agent_usage = agent_usage + sample_agent_usage

        cited_ids = extract_cited_doc_ids(answer)
        context = extract_retrieved_context(tool_calls)

        citation_recall: float | None = None
        if answerable and expected_ids:
            citation_recall = len(expected_ids.intersection(cited_ids)) / len(expected_ids)

        verdict = judge_fn(
            question=question,
            answer=answer,
            context=context,
            expected_answer_hint=str(eval_sample.get("expected_answer_hint") or ""),
            answerable=answerable,
        )
        sample_judge_usage = (
            verdict.get("usage")
            if isinstance(verdict.get("usage"), TokenUsage)
            else TokenUsage()
        )
        judge_usage = judge_usage + sample_judge_usage

        per_sample.append(
            {
                "id": eval_sample["id"],
                "question": question,
                "answerable": answerable,
                "expected_answer_hint": str(eval_sample.get("expected_answer_hint") or ""),
                "answer": answer,
                "steps": steps,
                "latency_ms": latency_ms,
                "citation_recall": citation_recall,
                "expected_doc_ids": sorted(expected_ids),
                "cited_doc_ids": sorted(cited_ids),
                "tool_calls": tool_calls,
                "faithful": verdict.get("faithful") if answerable else None,
                "correct": verdict.get("correct") if answerable else None,
                "refused": verdict.get("refused") if not answerable else None,
                "reason": str(verdict.get("reason") or ""),
                "judge_error": verdict.get("error"),
                "agent_usage": sample_agent_usage,
                "judge_usage": sample_judge_usage,
            }
        )
        logger.info(
            "[%d/%d] %s done (steps=%d, %.1fs, judge_error=%s)",
            idx,
            total_samples,
            eval_sample["id"],
            steps,
            latency_ms / 1000.0,
            verdict.get("error") is not None,
        )

    answerable_samples = [r for r in per_sample if r["answerable"]]
    unanswerable_samples = [r for r in per_sample if not r["answerable"]]
    citation_scores = [
        r["citation_recall"] for r in answerable_samples if r["citation_recall"] is not None
    ]

    faithfulness_rate, faithfulness_ok, faithfulness_count = _rate_excluding_none(
        [r["faithful"] for r in answerable_samples]
    )
    correctness_rate, correctness_ok, correctness_count = _rate_excluding_none(
        [r["correct"] for r in answerable_samples]
    )
    refusal_rate, refusal_ok, refusal_count = _rate_excluding_none(
        [r["refused"] for r in unanswerable_samples]
    )
    judge_errors = sum(1 for r in per_sample if r["judge_error"] is not None)
    total = len(per_sample)

    return {
        "name": name,
        "num_samples": total,
        "num_answerable": len(answerable_samples),
        "num_unanswerable": len(unanswerable_samples),
        "citation_recall": sum(citation_scores) / len(citation_scores) if citation_scores else None,
        "faithfulness": faithfulness_rate,
        "faithfulness_counts": (faithfulness_ok, faithfulness_count),
        "correctness": correctness_rate,
        "correctness_counts": (correctness_ok, correctness_count),
        "refusal_accuracy": refusal_rate,
        "refusal_counts": (refusal_ok, refusal_count),
        "judge_errors": judge_errors,
        "agent_usage": agent_usage,
        "avg_agent_usage": _avg_usage(agent_usage, total),
        "judge_usage": judge_usage,
        "avg_judge_usage": _avg_usage(judge_usage, total),
        "avg_steps": sum(r["steps"] for r in per_sample) / total if total else 0.0,
        "avg_latency_ms": sum(r["latency_ms"] for r in per_sample) / total if total else 0.0,
        "issues": _collect_issues(per_sample),
        "per_sample": per_sample,
    }


def _avg_usage(usage: TokenUsage, num_samples: int) -> dict[str, float] | None:
    if num_samples <= 0:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens / num_samples,
        "completion_tokens": usage.completion_tokens / num_samples,
        "total_tokens": usage.total_tokens / num_samples,
    }


def _collect_issues(per_sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return compact summaries of any failed, errored, or under-cited samples."""
    return [
        {
            "id": r["id"],
            "answerable": r["answerable"],
            "citation_recall": r["citation_recall"],
            "faithful": r["faithful"],
            "correct": r["correct"],
            "refused": r["refused"],
            "judge_error": r["judge_error"],
            "reason": r["reason"],
        }
        for r in per_sample
        if r["judge_error"] is not None
        or (r["answerable"] and (r["faithful"] is False or r["correct"] is False))
        or (not r["answerable"] and r["refused"] is False)
        or (r["citation_recall"] is not None and r["citation_recall"] < 1.0)
    ]


def _fmt_ratio(rate: float | None, counts: tuple[int, int]) -> str:
    if rate is None:
        return "n/a"
    return f"{rate:.3f} ({counts[0]}/{counts[1]})"


def _fmt_usage(usage: TokenUsage, avg_usage: dict[str, float] | None) -> str:
    if avg_usage is None:
        return "n/a"
    return (
        f"avg (prompt={avg_usage['prompt_tokens']:.1f}, "
        f"completion={avg_usage['completion_tokens']:.1f}, "
        f"total={avg_usage['total_tokens']:.1f}) | "
        f"sum (prompt={usage.prompt_tokens}, "
        f"completion={usage.completion_tokens}, "
        f"total={usage.total_tokens})"
    )


def format_agent_summary(
    stats: dict[str, Any],
    db_path: Path,
    missing_refs: list[tuple[str, str, str]],
    result: dict[str, Any],
) -> str:
    """Format corpus stats, end-to-end agent metrics, and failing sample diagnostics."""
    lines = [
        f"DB: {db_path} | docs={stats['doc_count']} "
        f"| range={stats['min_published_at']}..{stats['max_published_at']} "
        f"| missing_expected={len(missing_refs)}",
    ]
    if missing_refs:
        for sid, src, ext in missing_refs:
            lines.append(f"  WARNING: {sid} missing doc {src}:{ext}")

    cit = f"{result['citation_recall']:.3f}" if result["citation_recall"] is not None else "n/a"
    lines.extend(
        [
            "",
            f"Agent Eval: {result['name']} "
            f"(total={result['num_samples']}, answerable={result['num_answerable']}, "
            f"unanswerable={result['num_unanswerable']}, judge_errors={result['judge_errors']})",
            "-" * 70,
            f"  Citation Recall : {cit}",
            f"  Faithfulness    : {_fmt_ratio(result['faithfulness'], result['faithfulness_counts'])}",
            f"  Correctness     : {_fmt_ratio(result['correctness'], result['correctness_counts'])}",
            f"  Refusal Acc.    : {_fmt_ratio(result['refusal_accuracy'], result['refusal_counts'])}",
            f"  Avg Steps       : {result['avg_steps']:.2f}",
            f"  Avg Latency (ms): {result['avg_latency_ms']:.1f}",
            f"  Agent Tokens    : {_fmt_usage(result['agent_usage'], result['avg_agent_usage'])}",
            f"  Judge Tokens    : {_fmt_usage(result['judge_usage'], result['avg_judge_usage'])}",
        ]
    )

    issues = result["issues"]
    if issues:
        lines.append("")
        lines.append("Issues:")
        for r in issues:
            lines.append(
                f"  {r['id']} | ans={r['answerable']} | cit={r['citation_recall']} "
                f"| faithful={r['faithful']} | correct={r['correct']} | refused={r['refused']} "
                f"| {r['reason']}"
            )

    return "\n".join(lines)


def _json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".eval_",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False, default=_json_default)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def save_eval_run_dir(
    run_dir: Path,
    *,
    metadata: dict[str, Any],
    retrieval_results: list[dict[str, Any]] | None = None,
    agent_result: dict[str, Any] | None = None,
) -> Path:
    """Write a run directory containing summary.json, optional retrieval.json, and samples/*.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = dict(metadata)

    if retrieval_results is not None:
        _write_json_atomic(run_dir / "retrieval.json", retrieval_results)
        summary["retrieval"] = [
            {k: v for k, v in res.items() if k != "per_sample"} for res in retrieval_results
        ]

    if agent_result is not None:
        samples_dir = run_dir / "samples"
        for sample in agent_result.get("per_sample", []):
            sample_id = re.sub(r"[^A-Za-z0-9._-]", "_", str(sample["id"]))
            _write_json_atomic(samples_dir / f"{sample_id}.json", sample)
        summary["agent"] = {k: v for k, v in agent_result.items() if k != "per_sample"}

    _write_json_atomic(run_dir / "summary.json", summary)
    return run_dir

