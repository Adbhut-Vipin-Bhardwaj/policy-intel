"""Read-only tools exposed to the policy intelligence ReAct loop."""

from __future__ import annotations

import ast
from collections.abc import Callable
import operator
from pathlib import Path
import sqlite3
from typing import Any

from policy_intel.config import DB_PATH, DEFAULT_TOP_K
from policy_intel.retrieval.embedder import embed_query
from policy_intel.retrieval.search import search_chunks
from policy_intel.storage.db import get_connection, get_document_by_id

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right))
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate basic arithmetic without eval(); strips commas from formatted numbers."""
    cleaned = expression.replace(",", "").strip()
    if not cleaned:
        return {"error": "expression must not be empty"}
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_ast_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return {"error": f"Invalid expression: {exc}"}
    return {"expression": expression, "result": result}


def search_releases(
    query: str,
    issuing_authority: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path = DB_PATH,
    embed_fn: Callable[[str], list[float]] = embed_query,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Search indexed policy releases and return concise citation-ready snippets."""
    hits = search_chunks(
        query,
        issuing_authority=issuing_authority,
        date_from=date_from,
        date_to=date_to,
        top_k=top_k,
        conn=conn,
        db_path=db_path,
        embed_fn=embed_fn,
    )
    return [
        {
            "document_id": hit["document_id"],
            "title": hit["title"],
            "issuing_authority": hit["issuing_authority"],
            "published_at": hit["published_at"],
            "url": hit["url"],
            "snippet": hit["chunk_text"],
        }
        for hit in hits
    ]


def get_full_release(
    document_id: int,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any] | None:
    """Fetch the full Markdown content and metadata for a single document."""
    if document_id <= 0:
        return None

    if conn is not None:
        doc = get_document_by_id(conn, document_id)
    else:
        with get_connection(db_path) as managed_conn:
            doc = get_document_by_id(managed_conn, document_id)

    if doc is None:
        return None

    return {
        "document_id": doc["id"],
        "source": doc["source"],
        "title": doc["title"],
        "subtitle": doc["subtitle"],
        "url": doc["url"],
        "issuing_authority": doc["issuing_authority"],
        "published_at": doc["published_at"],
        "parsed_content": doc["parsed_content"],
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_releases",
            "description": (
                "Search indexed policy releases using hybrid keyword + semantic search. "
                "Returns top matching snippets with document_id, title, issuing_authority, "
                "published_at, and url."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords, acronyms, or natural-language question).",
                    },
                    "issuing_authority": {
                        "type": "string",
                        "description": "Optional exact issuing ministry/authority filter.",
                    },
                    "date_from": {
                        "type": "string",
                        "description": "Optional inclusive lower date bound (YYYY-MM-DD or UTC ISO-8601).",
                    },
                    "date_to": {
                        "type": "string",
                        "description": "Optional inclusive upper date bound (YYYY-MM-DD or UTC ISO-8601).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_full_release",
            "description": (
                "Fetch the full Markdown content (including tables and image URLs) for a "
                "single release by its document_id."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "integer",
                        "description": "The document_id returned by search_releases.",
                    },
                },
                "required": ["document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate basic arithmetic (+, -, *, /, //, %, parentheses). "
                "Always use this tool for sums, differences, percentages, or averages "
                "instead of mental math."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '1,25,000 + 45,500'.",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]


def dispatch_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path = DB_PATH,
    embed_fn: Callable[[str], list[float]] = embed_query,
) -> Any:
    """Execute a named agent tool with validated arguments."""
    if name == "search_releases":
        query = arguments.get("query")
        if not isinstance(query, str):
            return {"error": "query must be a string"}
        for field in ("issuing_authority", "date_from", "date_to"):
            value = arguments.get(field)
            if value is not None and not isinstance(value, str):
                return {"error": f"{field} must be a string or null"}
        return search_releases(
            query=query,
            issuing_authority=arguments.get("issuing_authority"),
            date_from=arguments.get("date_from"),
            date_to=arguments.get("date_to"),
            conn=conn,
            db_path=db_path,
            embed_fn=embed_fn,
        )

    if name == "get_full_release":
        raw_id = arguments.get("document_id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int):
            return {"error": "document_id must be an integer"}
        doc = get_full_release(raw_id, conn=conn, db_path=db_path)
        return doc if doc is not None else {"error": f"Document {raw_id} not found"}

    if name == "calculate":
        expr = arguments.get("expression")
        if not isinstance(expr, str):
            return {"error": "expression must be a string"}
        return calculate(expr)

    return {"error": f"Unknown tool: {name}"}
