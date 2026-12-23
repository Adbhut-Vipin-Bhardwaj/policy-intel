"""Export documents from a SQLite DB snapshot into browsable Markdown files.

Standalone read-only helper for manually authoring golden_set.json.
Usage:
    uv run python scripts/export_preview.py
    uv run python scripts/export_preview.py --db data/eval_snapshot.db --out data/preview
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote


def _safe_filename(source: str, external_id: str) -> str:
    """Build a filesystem-safe Markdown filename from (source, external_id)."""
    raw = f"{source}_{external_id}"
    return f"{re.sub(r'[^A-Za-z0-9._-]', '_', raw)}.md"


def _md_cell(value: str | None) -> str:
    """Collapse newlines/spaces and escape pipes so Markdown table rows never break."""
    if not value:
        return ""
    collapsed = " ".join(value.split())
    return collapsed.replace("|", "\\|")


def _load_documents_readonly(db_path: Path) -> list[sqlite3.Row]:
    """Open db_path strictly read-only and return all documents newest-first."""
    resolved = db_path.resolve()
    uri = f"file:{quote(str(resolved), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.row_factory = sqlite3.Row
        return conn.execute(
            """
            SELECT
                id,
                source,
                external_id,
                title,
                subtitle,
                url,
                issuing_authority,
                published_at,
                parsed_content
            FROM documents
            ORDER BY published_at DESC, id DESC
            """
        ).fetchall()
    finally:
        conn.close()


def export_preview(db_path: Path, out_dir: Path) -> int:
    """Write one .md file per document plus _index.md into out_dir."""
    rows = _load_documents_readonly(db_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# Policy Intel Preview Index",
        "",
        f"Source DB: `{db_path}` ({len(rows)} documents)",
        "",
        "| Date | ID | Authority | Title |",
        "| --- | --- | --- | --- |",
    ]

    for row in rows:
        filename = _safe_filename(row["source"], row["external_id"])
        title = _md_cell(row["title"]) or "(Untitled)"
        authority = _md_cell(row["issuing_authority"])
        date_str = (row["published_at"] or "")[:10]
        doc_key = f"{row['source']}:{row['external_id']}"

        index_lines.append(
            f"| {date_str} | `{doc_key}` | {authority} | [{title}](./{filename}) |"
        )

        header = [
            f"# {title}",
            "",
            f"- **Doc Key:** `{doc_key}`",
            f"- **Local Row ID:** `{row['id']}`",
            f"- **Authority:** {authority}",
            f"- **Published (UTC):** `{row['published_at']}`",
        ]
        if row["url"]:
            header.append(f"- **URL:** {row['url']}")
        if row["subtitle"]:
            header.append(f"- **Subtitle:** {_md_cell(row['subtitle'])}")
        header.extend(["", "---", "", row["parsed_content"] or ""])

        (out_dir / filename).write_text("\n".join(header), encoding="utf-8")

    (out_dir / "_index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SQLite documents to Markdown previews.")
    parser.add_argument("--db", type=Path, default=Path("data/eval_snapshot.db"))
    parser.add_argument("--out", type=Path, default=Path("data/preview"))
    args = parser.parse_args()

    count = export_preview(args.db, args.out)
    print(f"Exported {count} documents to {args.out}/_index.md")


if __name__ == "__main__":
    main()
