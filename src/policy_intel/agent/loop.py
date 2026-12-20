"""Minimal plain-Python ReAct loop for policy intelligence QA."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

from policy_intel.agent.llm import chat_completion
from policy_intel.agent.tools import TOOL_SCHEMAS, dispatch_tool
from policy_intel.config import AGENT_MAX_STEPS, DB_PATH
from policy_intel.retrieval.embedder import embed_query

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8").strip()
)


def _parse_tool_arguments(raw_args: str | dict[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    if raw_args is None or raw_args == "":
        return {}, None
    if isinstance(raw_args, dict):
        return raw_args, None
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, "Tool arguments must be a JSON object"
    return parsed, None


def run_agent(
    question: str,
    *,
    max_steps: int = AGENT_MAX_STEPS,
    chat_fn: Callable[..., dict[str, Any]] = chat_completion,
    conn: sqlite3.Connection | None = None,
    db_path: Path = DB_PATH,
    embed_fn: Callable[[str], list[float]] = embed_query,
) -> dict[str, Any]:
    """Run a bounded ReAct tool-calling loop and return answer + trace metadata."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        is_final_step = step == max_steps
        if is_final_step and trace:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool step limit reached. Answer now using only the tool results "
                        "already gathered, citing [DOC:<document_id>] for every claim, or "
                        'reply "Not found in ingested releases".'
                    ),
                }
            )
        assistant_msg = chat_fn(messages, tools=None if is_final_step else TOOL_SCHEMAS)
        messages.append(assistant_msg)

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            return {
                "answer": (assistant_msg.get("content") or "").strip(),
                "steps": step,
                "tool_calls": trace,
            }

        for call in tool_calls:
            fn_spec = call.get("function") or {}
            tool_name = str(fn_spec.get("name") or "")
            args, parse_error = _parse_tool_arguments(fn_spec.get("arguments"))

            if parse_error is not None:
                logger.warning("Step %d tool %s bad arguments: %s", step, tool_name, parse_error)
                result: Any = {"error": parse_error}
            else:
                logger.info("Step %d calling %s(%s)", step, tool_name, args)
                result = dispatch_tool(
                    tool_name,
                    args or {},
                    conn=conn,
                    db_path=db_path,
                    embed_fn=embed_fn,
                )

            trace.append({"step": step, "name": tool_name, "arguments": args or {}, "result": result})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "name": tool_name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return {
        "answer": "Not found in ingested releases (reached max reasoning steps).",
        "steps": max_steps,
        "tool_calls": trace,
    }

