"""Append one hand-authored eval case into src/policy_intel/eval/golden_set.json.

golden_set.json is the single source of truth. Fill in the globals below
(triple-quoted strings keep authoring painless), then run:
    uv run python scripts/build_golden_set.py
Re-running is idempotent: a question already in golden_set.json is skipped.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.parse import quote

DEFAULT_DB = Path("data/eval_snapshot.db")
DEFAULT_OUT = Path("src/policy_intel/eval/golden_set.json")

# ---------------------------------------------------------------------------
# Hand-authored case (aim for 15 total):
#   - 3 acronym / scheme name
#   - 3 table numbers / multi-column lookup
#   - 3 ministry / date-specific
#   - 3 cross-doc / disambiguation
#   - 3 unanswerable (ANSWERABLE = False, EXPECTED_DOCS = [])
# ---------------------------------------------------------------------------
QUESTION = """
"""
ANSWERABLE = True
EXPECTED_DOCS: list[str] = []  # e.g. ["pib:2354311"]
EXPECTED_ANSWER_HINT = """
"""
NOTES = """
"""


def _parse_doc_key(raw: str) -> dict[str, str]:
    """Convert 'source:external_id' string into portable dict."""
    parts = raw.strip().split(":", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid doc key {raw!r}; expected 'source:external_id'")
    return {"source": parts[0].strip(), "external_id": parts[1].strip()}


def _existing_doc_keys(db_path: Path) -> set[tuple[str, str]]:
    """Read all (source, external_id) keys from db_path strictly read-only."""
    uri = f"file:{quote(str(db_path.resolve()), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute("SELECT source, external_id FROM documents").fetchall()
        return {(str(r[0]), str(r[1])) for r in rows}
    finally:
        conn.close()


def _normalize_question(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _load_existing(path: Path) -> list[dict]:
    """Load existing golden_set.json entries, or return [] if not created yet."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def _next_id_number(entries: list[dict]) -> int:
    """Return the next unused integer ID so deleted entries never cause collisions."""
    max_num = 0
    for entry in entries:
        match = re.fullmatch(r"q(\d+)", str(entry.get("id", "")))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def merge_new_cases(
    existing: list[dict],
    cases: list[dict],
    db_path: Path = DEFAULT_DB,
) -> tuple[list[dict], int, int]:
    """Validate new cases and append only those not already in existing."""
    known_docs = _existing_doc_keys(db_path)
    seen_questions = {
        _normalize_question(str(entry.get("question", ""))) for entry in existing
    }
    merged = list(existing)
    next_num = _next_id_number(existing)
    added = 0
    skipped = 0

    for idx, case in enumerate(cases, start=1):
        question = " ".join(str(case["question"]).split())
        if not question:
            raise ValueError(f"Case {idx}: question is empty")

        norm_q = _normalize_question(question)
        if norm_q in seen_questions:
            skipped += 1
            continue

        answerable = bool(case["answerable"])
        expected_docs = [_parse_doc_key(k) for k in case.get("expected_docs", [])]

        if not answerable and expected_docs:
            raise ValueError(f"Case {idx}: unanswerable case must have expected_docs=[]")
        if answerable and not expected_docs:
            raise ValueError(f"Case {idx}: answerable case needs at least one expected doc")

        for doc in expected_docs:
            pair = (doc["source"], doc["external_id"])
            if pair not in known_docs:
                raise ValueError(
                    f"Case {idx}: doc {pair[0]}:{pair[1]} not found in {db_path}"
                )

        seen_questions.add(norm_q)
        merged.append(
            {
                "id": f"q{next_num:03d}",
                "question": question,
                "answerable": answerable,
                "expected_docs": expected_docs,
                "expected_answer_hint": " ".join(
                    str(case.get("expected_answer_hint", "")).split()
                ),
                "notes": " ".join(str(case.get("notes", "")).split()),
            }
        )
        next_num += 1
        added += 1

    return merged, added, skipped


def _write_json_atomic(path: Path, data: list[dict]) -> None:
    """Write JSON via temp file + replace so Ctrl+C never corrupts golden_set.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".golden_set_",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def main() -> None:
    if not QUESTION.strip():
        print("QUESTION is empty — fill in the globals in scripts/build_golden_set.py and re-run.")
        return
    case = {
        "question": QUESTION,
        "answerable": ANSWERABLE,
        "expected_docs": EXPECTED_DOCS,
        "expected_answer_hint": EXPECTED_ANSWER_HINT,
        "notes": NOTES,
    }
    existing = _load_existing(DEFAULT_OUT)
    merged, added, skipped = merge_new_cases(existing, [case], DEFAULT_DB)
    if added > 0:
        _write_json_atomic(DEFAULT_OUT, merged)
    print(
        f"Added {added} new case(s), skipped {skipped} duplicate(s) "
        f"(total in {DEFAULT_OUT}: {len(merged)})"
    )


if __name__ == "__main__":
    main()

