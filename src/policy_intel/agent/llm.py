"""Minimal OpenAI-compatible chat client (works with OpenRouter, llama.cpp, Ollama)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
import logging
import time
from typing import Any

import httpx

from policy_intel.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    MAX_RETRIES,
    RETRY_BASE_DELAY_SECONDS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by an OpenAI-compatible chat completion response."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True)
class LLMResponse:
    """Assistant message paired with token usage metadata."""

    message: dict[str, Any]
    usage: TokenUsage


def _parse_usage(raw_usage: Any) -> TokenUsage:
    if not isinstance(raw_usage, dict):
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
        completion_tokens=int(raw_usage.get("completion_tokens") or 0),
        total_tokens=int(raw_usage.get("total_tokens") or 0),
    )


def chat_completion(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    model: str = LLM_MODEL,
    temperature: float | None = LLM_TEMPERATURE,
    base_url: str = LLM_BASE_URL,
    api_key: str = LLM_API_KEY,
    timeout: float = LLM_TIMEOUT_SECONDS,
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> LLMResponse:
    """Send a chat completion request with exponential backoff on 429, 5xx, and transport errors."""
    url = f"{base_url.rstrip('/')}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = tools

    for attempt in range(max_retries + 1):
        try:
            response = httpx.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == max_retries:
                    response.raise_for_status()
                delay = base_delay * (2**attempt)
                logger.warning(
                    "HTTP %s from %s; retrying in %.1fs (attempt %d/%d)",
                    response.status_code,
                    url,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
                continue
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices") or []
            if not choices or "message" not in choices[0]:
                raise RuntimeError(f"Unexpected LLM response shape: {data!r}")
            return LLMResponse(
                message=choices[0]["message"],
                usage=_parse_usage(data.get("usage")),
            )
        except httpx.TransportError as exc:
            if attempt == max_retries:
                raise
            delay = base_delay * (2**attempt)
            logger.warning(
                "Transport error for %s (%s); retrying in %.1fs (attempt %d/%d)",
                url,
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)

    raise RuntimeError(f"Exhausted retries for {url}")


def _merge_tool_call_delta(
    acc: dict[int, dict[str, Any]],
    delta_calls: list[dict[str, Any]],
) -> None:
    """Merge streamed OpenAI-compatible tool_call fragments keyed by index."""
    for tc in delta_calls:
        idx = int(tc.get("index", 0))
        entry = acc.setdefault(
            idx,
            {
                "id": "",
                "type": tc.get("type") or "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if tc.get("id"):
            entry["id"] = tc["id"]
        if tc.get("type"):
            entry["type"] = tc["type"]
        fn_delta = tc.get("function") or {}
        if fn_delta.get("name"):
            entry["function"]["name"] += fn_delta["name"]
        if fn_delta.get("arguments"):
            entry["function"]["arguments"] += fn_delta["arguments"]


def chat_completion_stream(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    model: str = LLM_MODEL,
    temperature: float | None = LLM_TEMPERATURE,
    base_url: str = LLM_BASE_URL,
    api_key: str = LLM_API_KEY,
    timeout: float = LLM_TIMEOUT_SECONDS,
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> Iterator[dict[str, Any]]:
    """Stream SSE chat completion chunks, yielding token events and a final message event.

    Yields:
        {"type": "token", "text": str} for each non-empty content delta.
        {"type": "message", "message": dict, "usage": TokenUsage} once at the end with the
            assembled OpenAI-compatible assistant message (including merged tool_calls).
    """
    url = f"{base_url.rstrip('/')}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = tools

    for attempt in range(max_retries + 1):
        emitted = False
        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        usage = TokenUsage()
        try:
            with httpx.stream(
                "POST",
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            ) as response:
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == max_retries:
                        response.raise_for_status()
                    delay = base_delay * (2**attempt)
                    logger.warning(
                        "HTTP %s from %s; retrying in %.1fs (attempt %d/%d)",
                        response.status_code,
                        url,
                        delay,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(delay)
                    continue
                response.raise_for_status()

                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(f"Invalid SSE JSON from {url}: {data_str!r}") from exc

                    if chunk.get("usage") is not None:
                        usage = _parse_usage(chunk["usage"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    text = delta.get("content")
                    if text:
                        content_parts.append(text)
                        emitted = True
                        yield {"type": "token", "text": text}

                    delta_calls = delta.get("tool_calls") or []
                    if delta_calls:
                        _merge_tool_call_delta(tool_calls_acc, delta_calls)

            message: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_parts),
            }
            if tool_calls_acc:
                message["tool_calls"] = [
                    tool_calls_acc[i] for i in sorted(tool_calls_acc)
                ]
            yield {"type": "message", "message": message, "usage": usage}
            return
        except httpx.TransportError as exc:
            if emitted or attempt == max_retries:
                raise
            delay = base_delay * (2**attempt)
            logger.warning(
                "Transport error for %s (%s); retrying in %.1fs (attempt %d/%d)",
                url,
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)

    raise RuntimeError(f"Exhausted retries for {url}")

