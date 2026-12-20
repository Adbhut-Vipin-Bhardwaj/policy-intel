"""Minimal OpenAI-compatible chat client (works with OpenRouter, llama.cpp, Ollama)."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from policy_intel.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TIMEOUT_SECONDS,
    MAX_RETRIES,
    RETRY_BASE_DELAY_SECONDS,
)

logger = logging.getLogger(__name__)


def chat_completion(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    model: str = LLM_MODEL,
    base_url: str = LLM_BASE_URL,
    api_key: str = LLM_API_KEY,
    timeout: float = LLM_TIMEOUT_SECONDS,
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> dict[str, Any]:
    """Send a chat completion request with exponential backoff on 429, 5xx, and transport errors."""
    url = f"{base_url.rstrip('/')}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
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
            return choices[0]["message"]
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

