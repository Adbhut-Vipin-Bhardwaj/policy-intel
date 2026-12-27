"""Offline unit tests for SSE streaming in llm.py and run_agent_stream in loop.py."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from policy_intel.agent import llm
from policy_intel.agent.loop import run_agent_stream
from policy_intel.config import EMBEDDING_DIM
from policy_intel.storage.db import get_connection, init_db, replace_document_chunks, upsert_document


class _FakeStreamResponse:
    def __init__(self, lines: list[str], *, status_code: int = 200, error_after: int | None = None) -> None:
        self._lines = lines
        self.status_code = status_code
        self._error_after = error_after

    def __enter__(self) -> "_FakeStreamResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.test/chat/completions")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("HTTP error", request=request, response=response)

    def iter_lines(self):
        for i, line in enumerate(self._lines):
            if self._error_after is not None and i == self._error_after:
                raise httpx.ReadError("connection dropped mid-stream")
            yield line


def _basis_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[index] = 1.0
    return vec


def test_chat_completion_stream_merges_tool_calls_and_skips_sse_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    sse_lines = [
        "",
        ": OPENROUTER PROCESSING",
        'data: {"choices": [{"delta": {"content": "Checking "}}]}',
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "search_", "arguments": "{\\"query\\": "}}]}}]}',
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "releases", "arguments": "\\"solar\\"}"}}]}}]}',
        'data: {"choices": []}',
        'data: {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}}',
        "data: [DONE]",
    ]
    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: _FakeStreamResponse(sse_lines))

    events = list(
        llm.chat_completion_stream(
            [{"role": "user", "content": "solar?"}],
            base_url="https://example.test",
            api_key="test-key",
        )
    )

    assert events[0] == {"type": "token", "text": "Checking "}
    assert events[1]["type"] == "message"
    assert events[1]["usage"] == llm.TokenUsage(prompt_tokens=12, completion_tokens=4, total_tokens=16)
    msg = events[1]["message"]
    assert msg["content"] == "Checking "
    assert msg["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "search_releases", "arguments": '{"query": "solar"}'},
        }
    ]


def test_chat_completion_stream_does_not_retry_after_first_token(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0
    sse_lines = [
        'data: {"choices": [{"delta": {"content": "Partial "}}]}',
        'data: {"choices": [{"delta": {"content": "answer"}}]}',
        "data: [DONE]",
    ]

    def fake_stream(*args: object, **kwargs: object) -> _FakeStreamResponse:
        nonlocal attempts
        attempts += 1
        return _FakeStreamResponse(sse_lines, error_after=1)

    monkeypatch.setattr(httpx, "stream", fake_stream)
    stream = llm.chat_completion_stream(
        [{"role": "user", "content": "hi"}],
        base_url="https://example.test",
        max_retries=2,
        base_delay=0.0,
    )

    assert next(stream) == {"type": "token", "text": "Partial "}
    with pytest.raises(httpx.ReadError):
        next(stream)
    assert attempts == 1


def test_run_agent_stream_yields_tool_call_tokens_and_done(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        doc_id = upsert_document(
            conn,
            {
                "source": "pib",
                "external_id": "501",
                "title": "PLI Solar Release",
                "subtitle": None,
                "url": "https://www.pib.gov.in/PressReleasePage.aspx?PRID=501",
                "raw_content_path": "raw/pib/501.html",
                "raw_content_hash": "hash-501",
                "parsed_content": "PLI Solar outlay is Rs 500 Cr.",
                "issuing_authority": "Ministry of New and Renewable Energy",
                "published_at": "2026-12-16T10:00:00Z",
            },
        )
        replace_document_chunks(
            conn,
            doc_id,
            [{"chunk_index": 0, "chunk_text": "PLI Solar outlay is Rs 500 Cr.", "embedding": _basis_vec(0)}],
        )

        steps = iter(
            [
                [
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_releases",
                                        "arguments": json.dumps({"query": "PLI Solar"}),
                                    },
                                }
                            ],
                        },
                        "usage": llm.TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    }
                ],
                [
                    {"type": "token", "text": "Rs 500 Cr "},
                    {"type": "token", "text": f"[DOC:{doc_id}]."},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": f"Rs 500 Cr [DOC:{doc_id}].",
                        },
                        "usage": llm.TokenUsage(prompt_tokens=20, completion_tokens=6, total_tokens=26),
                    },
                ],
            ]
        )

        events = list(
            run_agent_stream(
                "What is the PLI Solar outlay?",
                chat_stream_fn=lambda messages, tools: iter(next(steps)),
                conn=conn,
                embed_fn=lambda _: _basis_vec(0),
            )
        )

    assert [e["type"] for e in events] == ["tool_call", "token", "token", "done"]
    assert events[0]["name"] == "search_releases"
    assert events[3]["steps"] == 2
    assert events[3]["answer"] == f"Rs 500 Cr [DOC:{doc_id}]."
    assert events[3]["usage"] == llm.TokenUsage(prompt_tokens=30, completion_tokens=11, total_tokens=41)


def test_run_agent_stream_raises_if_message_event_missing() -> None:
    def broken_stream(messages: list[dict[str, Any]], tools: object):
        yield {"type": "token", "text": "oops"}

    with pytest.raises(RuntimeError, match="without a final message event"):
        list(run_agent_stream("hi", chat_stream_fn=broken_stream))

