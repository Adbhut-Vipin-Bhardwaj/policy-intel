"""LLM-as-a-Judge helpers for faithfulness, correctness, and refusal checks."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import re
from typing import Any

from policy_intel.agent.llm import LLMResponse, TokenUsage, chat_completion
from policy_intel.config import JUDGE_API_KEY, JUDGE_BASE_URL, JUDGE_MODEL, JUDGE_TEMPERATURE

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_ANSWERABLE_SYSTEM_PROMPT = (
    Path(__file__).with_name("judge_answerable_prompt.md").read_text(encoding="utf-8").strip()
)
_UNANSWERABLE_SYSTEM_PROMPT = (
    Path(__file__).with_name("judge_unanswerable_prompt.md").read_text(encoding="utf-8").strip()
)


def _parse_json_object(raw_content: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, tolerating surrounding markdown code fences."""
    text = (raw_content or "").strip()
    match = _FENCE_RE.search(text)
    if match:
        text = match.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from judge, got {type(parsed).__name__}")
    return parsed


def judge_answer(
    *,
    question: str,
    answer: str,
    context: str,
    expected_answer_hint: str,
    answerable: bool,
    chat_fn: Callable[..., LLMResponse] = chat_completion,
    model: str = JUDGE_MODEL,
    temperature: float | None = JUDGE_TEMPERATURE,
    base_url: str = JUDGE_BASE_URL,
    api_key: str = JUDGE_API_KEY,
) -> dict[str, Any]:
    """Score a single agent response using an LLM judge; never crashes on malformed JSON."""
    if answerable:
        system_prompt = _ANSWERABLE_SYSTEM_PROMPT
        user_content = (
            f"QUESTION:\n{question}\n\n"
            f"RETRIEVED_CONTEXT:\n{context or '(no context retrieved)'}\n\n"
            f"EXPECTED_ANSWER_HINT:\n{expected_answer_hint or '(none provided)'}\n\n"
            f"AGENT_ANSWER:\n{answer}"
        )
    else:
        system_prompt = _UNANSWERABLE_SYSTEM_PROMPT
        user_content = (
            f"QUESTION:\n{question}\n\n"
            f"RETRIEVED_CONTEXT:\n{context or '(no context retrieved)'}\n\n"
            f"EXPECTED_ANSWER_HINT:\n{expected_answer_hint or 'Not found in ingested releases'}\n\n"
            f"AGENT_ANSWER:\n{answer}"
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    usage = TokenUsage()
    try:
        llm_response = chat_fn(
            messages,
            tools=None,
            model=model,
            temperature=temperature,
            base_url=base_url,
            api_key=api_key,
        )
        usage = llm_response.usage
        parsed = _parse_json_object(llm_response.message.get("content") or "")
        if answerable:
            faithful = parsed.get("faithful")
            correct = parsed.get("correct")
            if not isinstance(faithful, bool) or not isinstance(correct, bool):
                raise ValueError(f"Expected boolean faithful/correct, got {parsed!r}")
            return {
                "faithful": faithful,
                "correct": correct,
                "reason": str(parsed.get("reason") or "").strip(),
                "error": None,
                "usage": usage,
            }

        refused = parsed.get("refused")
        if not isinstance(refused, bool):
            raise ValueError(f"Expected boolean refused, got {parsed!r}")
        return {
            "refused": refused,
            "reason": str(parsed.get("reason") or "").strip(),
            "error": None,
            "usage": usage,
        }
    except (json.JSONDecodeError, ValueError, RuntimeError) as exc:
        if answerable:
            return {
                "faithful": None,
                "correct": None,
                "reason": f"Judge parse/call error: {exc}",
                "error": str(exc),
                "usage": usage,
            }
        return {
            "refused": None,
            "reason": f"Judge parse/call error: {exc}",
            "error": str(exc),
            "usage": usage,
        }

