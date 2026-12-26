"""Offline unit tests for the plain-Python ReAct loop and tool validation."""

import json
from pathlib import Path

from policy_intel.agent.llm import LLMResponse, TokenUsage
from policy_intel.agent.loop import run_agent
from policy_intel.agent.tools import dispatch_tool
from policy_intel.config import EMBEDDING_DIM
from policy_intel.storage.db import get_connection, init_db, replace_document_chunks, upsert_document


def _basis_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[index] = 1.0
    return vec


def _seed_doc(conn) -> int:
    doc_id = upsert_document(
        conn,
        {
            "source": "pib",
            "external_id": "401",
            "title": "Semiconductor Mission Update",
            "subtitle": None,
            "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=401",
            "raw_content_path": "raw/pib/401.html",
            "raw_content_hash": "hash-401",
            "parsed_content": "Full release: Rs 1000 Cr approved for fabs.",
            "issuing_authority": "Ministry of Electronics and IT",
            "published_at": "2026-12-15T10:00:00Z",
        },
    )
    replace_document_chunks(
        conn,
        doc_id,
        [{"chunk_index": 0, "chunk_text": "Rs 1000 Cr approved for fabs.", "embedding": _basis_vec(0)}],
    )
    return doc_id


def test_dispatch_tool_rejects_invalid_argument_types() -> None:
    assert "error" in dispatch_tool("search_releases", {"query": "solar", "date_from": 2026})
    assert "error" in dispatch_tool("search_releases", {"query": "solar", "issuing_authority": 123})
    assert "error" in dispatch_tool("get_full_release", {"document_id": True})
    assert "error" in dispatch_tool("unknown_tool", {})


def test_run_agent_executes_tool_call_and_returns_cited_answer(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        doc_id = _seed_doc(conn)
        replies = iter(
            [
                LLMResponse(
                    message={
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search_releases",
                                    "arguments": json.dumps({"query": "semiconductor fabs"}),
                                },
                            }
                        ],
                    },
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                ),
                LLMResponse(
                    message={
                        "role": "assistant",
                        "content": f"Rs 1000 Cr was approved for fabs [DOC:{doc_id}].",
                    },
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                ),
            ]
        )

        result = run_agent(
            "How much was approved for semiconductor fabs?",
            chat_fn=lambda messages, tools: next(replies),
            conn=conn,
            embed_fn=lambda _: _basis_vec(0),
        )

    assert result["steps"] == 2
    assert result["usage"] == TokenUsage(prompt_tokens=30, completion_tokens=15, total_tokens=45)
    assert f"[DOC:{doc_id}]" in result["answer"]
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["name"] == "search_releases"
    assert result["tool_calls"][0]["result"][0]["document_id"] == doc_id


def test_run_agent_recovers_from_bad_json_arguments() -> None:
    replies = iter(
        [
            LLMResponse(
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "search_releases", "arguments": "{bad json"},
                        }
                    ],
                },
                usage=TokenUsage(),
            ),
            LLMResponse(
                message={"role": "assistant", "content": "Not found in ingested releases"},
                usage=TokenUsage(),
            ),
        ]
    )

    result = run_agent(
        "test",
        chat_fn=lambda messages, tools: next(replies),
    )

    assert result["steps"] == 2
    assert "error" in result["tool_calls"][0]["result"]
    assert result["answer"] == "Not found in ingested releases"


def test_run_agent_omits_tools_on_final_step_and_synthesizes() -> None:
    seen_tools: list[object] = []

    def fake_chat(messages, tools):
        seen_tools.append(tools)
        if tools is not None:
            return LLMResponse(
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "loop",
                            "type": "function",
                            "function": {"name": "get_full_release", "arguments": {"document_id": "nope"}},
                        }
                    ],
                },
                usage=TokenUsage(),
            )
        return LLMResponse(
            message={"role": "assistant", "content": "Not found in ingested releases"},
            usage=TokenUsage(),
        )

    result = run_agent("stuck", max_steps=2, chat_fn=fake_chat)

    assert seen_tools[0] is not None
    assert seen_tools[1] is None
    assert result["steps"] == 2
    assert len(result["tool_calls"]) == 1
    assert result["answer"] == "Not found in ingested releases"

