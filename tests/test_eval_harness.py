"""Offline unit tests for the evaluation harness and LLM judge."""

from __future__ import annotations

import json
from pathlib import Path

from policy_intel.agent.llm import LLMResponse, TokenUsage
from policy_intel.eval.harness import (
    eval_agent,
    eval_retrieval,
    extract_cited_doc_ids,
    extract_retrieved_context,
    load_and_resolve_eval_samples,
)
from policy_intel.eval.judge import judge_answer


def test_load_and_resolve_eval_samples_reports_missing_refs(tmp_path: Path) -> None:
    golden = tmp_path / "golden.json"
    golden.write_text(
        json.dumps(
            [
                {
                    "id": "q001",
                    "question": "What is DPDP?",
                    "answerable": True,
                    "expected_docs": [
                        {"source": "pib", "external_id": "100"},
                        {"source": "pib", "external_id": "999"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    samples, missing = load_and_resolve_eval_samples(golden, {("pib", "100"): 7})
    assert samples[0]["expected_doc_ids"] == [7]
    assert missing == [("q001", "pib", "999")]


def test_eval_retrieval_dedupes_chunks_and_computes_metrics() -> None:
    samples = [
        {"id": "q001", "question": "first", "answerable": True, "expected_doc_ids": [10]},
        {"id": "q002", "question": "second", "answerable": True, "expected_doc_ids": [20, 30]},
        {"id": "q003", "question": "skip me", "answerable": False, "expected_doc_ids": []},
    ]

    def fake_retrieve(query: str, top_k: int) -> list[dict]:
        if query == "first":
            # Two chunks from doc 99 should count as rank 1 only once, so doc 10 is rank 2.
            return [{"document_id": 99}, {"document_id": 99}, {"document_id": 10}]
        return [{"document_id": 20}, {"document_id": 50}]

    res = eval_retrieval(samples, fake_retrieve, name="fake", top_k=5)
    assert res["num_samples"] == 2
    assert res["recall_at_k"] == 0.75  # (1.0 + 0.5) / 2
    assert res["hit_at_k"] == 1.0
    assert res["mrr"] == 0.75  # (0.5 + 1.0) / 2


def test_extract_cited_doc_ids_and_context_skips_errors() -> None:
    assert extract_cited_doc_ids("Claim [DOC:12] and [DOC:5] plus [DOC:12].") == {5, 12}

    tool_calls = [
        {"name": "search_releases", "result": {"error": "bad args"}},
        {
            "name": "search_releases",
            "result": [{"document_id": 12, "title": "T", "snippet": "hello"}],
        },
        {
            "name": "get_full_release",
            "result": {"document_id": 5, "title": "Full", "parsed_content": "world"},
        },
    ]
    ctx = extract_retrieved_context(tool_calls)
    assert "[DOC:12]" in ctx and "hello" in ctx
    assert "[DOC:5]" in ctx and "world" in ctx
    assert "bad args" not in ctx


def test_judge_answer_handles_fences_and_malformed_outputs() -> None:
    def fenced_ok(messages, tools=None, model=""):
        return LLMResponse(
            message={"content": '```json\n{"faithful": true, "correct": false, "reason": "missed year"}\n```'},
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    verdict = judge_answer(
        question="q",
        answer="a",
        context="c",
        expected_answer_hint="h",
        answerable=True,
        chat_fn=fenced_ok,
    )
    assert verdict == {
        "faithful": True,
        "correct": False,
        "reason": "missed year",
        "error": None,
        "usage": TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    }

    def string_bool(messages, tools=None, model=""):
        return LLMResponse(
            message={"content": '{"refused": "false", "reason": "bad type"}'},
            usage=TokenUsage(),
        )

    bad = judge_answer(
        question="q",
        answer="a",
        context="c",
        expected_answer_hint="h",
        answerable=False,
        chat_fn=string_bool,
    )
    assert bad["refused"] is None
    assert bad["error"] is not None


def test_eval_agent_excludes_judge_errors_from_denominators() -> None:
    samples = [
        {"id": "q001", "question": "a1", "answerable": True, "expected_doc_ids": [1, 2]},
        {"id": "q002", "question": "a2", "answerable": True, "expected_doc_ids": [3]},
        {"id": "q003", "question": "u1", "answerable": False, "expected_doc_ids": []},
    ]

    def fake_agent(question: str) -> dict:
        if question == "a1":
            return {
                "answer": "See [DOC:1].",
                "steps": 2,
                "tool_calls": [],
                "usage": TokenUsage(prompt_tokens=10, completion_tokens=4, total_tokens=14),
            }
        if question == "a2":
            return {
                "answer": "See [DOC:3].",
                "steps": 1,
                "tool_calls": [],
                "usage": TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
            }
        return {"answer": "Not found.", "steps": 1, "tool_calls": []}

    def fake_judge(*, question, answer, context, expected_answer_hint, answerable) -> dict:
        if question == "a1":
            return {
                "faithful": True,
                "correct": True,
                "reason": "ok",
                "error": None,
                "usage": TokenUsage(prompt_tokens=8, completion_tokens=3, total_tokens=11),
            }
        if question == "a2":
            return {"faithful": None, "correct": None, "reason": "boom", "error": "boom"}
        return {"refused": True, "reason": "clean refusal", "error": None}

    res = eval_agent(samples, fake_agent, fake_judge, name="fake_agent")
    assert res["citation_recall"] == 0.75  # (0.5 + 1.0) / 2
    assert res["faithfulness"] == 1.0
    assert res["faithfulness_counts"] == (1, 1)  # q002 excluded, not counted as failure
    assert res["refusal_accuracy"] == 1.0
    assert res["judge_errors"] == 1
    assert res["agent_usage"] == TokenUsage(prompt_tokens=15, completion_tokens=6, total_tokens=21)
    assert res["judge_usage"] == TokenUsage(prompt_tokens=8, completion_tokens=3, total_tokens=11)

