"""Layout-aware Markdown chunker for PIB releases."""

import re

_IMAGE_MD_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+")
_TABLE_SEP_RE = re.compile(r"^\|[\s:\-|]+\|$")


def _split_sentences(text: str) -> list[str]:
    """Split prose on sentence boundaries ('. ', '? ', '! ') or newlines."""
    parts: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts.extend(p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip())
    return parts


def _split_oversized_text(text: str, max_chars: int) -> list[str]:
    """Split text exceeding max_chars via sentence -> word -> hard-char fallback."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    current = ""

    def _flush() -> None:
        nonlocal current
        if current:
            pieces.append(current)
            current = ""

    for sent in _split_sentences(text):
        if len(sent) <= max_chars:
            candidate = f"{current} {sent}" if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                _flush()
                current = sent
            continue

        _flush()
        for word in sent.split():
            if len(word) > max_chars:
                _flush()
                # Final adversarial fallback so a giant unbroken token never exceeds max_chars
                for i in range(0, len(word), max_chars):
                    pieces.append(word[i : i + max_chars])
                continue
            candidate = f"{current} {word}" if current else word
            if len(candidate) <= max_chars:
                current = candidate
            else:
                _flush()
                current = word

    _flush()
    return pieces


def _split_table_block(block: str, max_chars: int) -> list[str]:
    """Split an oversized Markdown table by rows while repeating header + separator."""
    if len(block) <= max_chars:
        return [block]

    lines = [line.strip() for line in block.splitlines() if line.strip()]
    has_header = len(lines) >= 2 and bool(_TABLE_SEP_RE.match(lines[1]))

    if has_header:
        header = f"{lines[0]}\n{lines[1]}"
        data_rows = lines[2:]
        # Only prepend header when it leaves meaningful room for row content
        use_header = len(header) + 1 < max_chars // 2
    else:
        header = ""
        data_rows = lines
        use_header = False

    if not data_rows:
        return _split_oversized_text(block, max_chars)

    chunks: list[str] = []
    current_rows: list[str] = []

    def _render(rows: list[str]) -> str:
        body = "\n".join(rows)
        return f"{header}\n{body}" if use_header else body

    def _flush() -> None:
        if current_rows:
            chunks.append(_render(current_rows))
            current_rows.clear()

    row_budget = max_chars - (len(header) + 1 if use_header else 0)
    for row in data_rows:
        candidate = _render([*current_rows, row])
        if len(candidate) <= max_chars:
            current_rows.append(row)
            continue

        _flush()
        if len(row) <= row_budget:
            current_rows.append(row)
        else:
            # Oversized single row / cell: split safely within the remaining budget
            for part in _split_oversized_text(row, row_budget):
                chunks.append(f"{header}\n{part}" if use_header else part)

    _flush()
    return chunks


def strip_image_urls(text: str) -> str:
    """Replace Markdown image links with URL-free placeholders."""

    def _replace(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        return f"[Image: {alt}]" if alt else "[Image]"

    return _IMAGE_MD_RE.sub(_replace, text)


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def _split_into_blocks(text: str) -> list[str]:
    """Split Markdown into atomic blocks while keeping Markdown tables intact."""
    blocks: list[str] = []
    current: list[str] = []
    in_table = False

    def _flush() -> None:
        if current:
            blocks.append("\n".join(current).strip())
            current.clear()

    for line in text.splitlines():
        stripped = line.strip()
        is_tbl = _is_table_line(stripped)

        if not stripped:
            _flush()
            in_table = False
            continue

        if is_tbl:
            if not in_table:
                _flush()
                in_table = True
            current.append(line)
            continue

        if in_table:
            _flush()
            in_table = False

        if stripped.startswith("#"):
            _flush()
            blocks.append(line.strip())
            continue

        current.append(line)

    _flush()
    return [b for b in blocks if b]


def _is_table_block(block: str) -> bool:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    return bool(lines) and all(_is_table_line(line) for line in lines)


def _trailing_sentence_overlap(text: str, overlap_chars: int) -> str:
    """Return complete trailing sentences whose combined length fits overlap_chars."""
    if overlap_chars <= 0:
        return ""
    selected: list[str] = []
    total = 0
    for sent in reversed(_split_sentences(text)):
        added = len(sent) + (1 if selected else 0)
        if total + added > overlap_chars:
            break
        selected.append(sent)
        total += added
    selected.reverse()
    return " ".join(selected)


def chunk_markdown(
    text: str,
    target_chars: int = 2000,
    overlap_chars: int = 250,
    max_chars: int = 2400,
    min_trailing_chars: int = 200,
) -> list[str]:
    """Split Markdown into layout-aware chunks for BM25 and vector search."""
    cleaned = strip_image_urls(text.replace("\r\n", "\n")).strip()
    if not cleaned:
        return []

    blocks = _split_into_blocks(cleaned)
    chunks: list[str] = []
    current = ""
    current_is_table = False
    heading_stack: list[tuple[int, str]] = []
    active_heading: str | None = None
    section_has_chunk = False

    def _prefix_for_continuation() -> str:
        if active_heading and section_has_chunk:
            prefix = f"[Section: {active_heading}]"
            if len(prefix) + 2 < max_chars // 2:
                return prefix
        return ""

    def _flush() -> str:
        nonlocal current, current_is_table, section_has_chunk
        flushed = current.strip()
        if flushed:
            chunks.append(flushed)
            section_has_chunk = True
        current = ""
        current_is_table = False
        return flushed

    for block in blocks:
        is_heading = block.startswith("#")
        is_table = not is_heading and _is_table_block(block)

        if is_heading:
            _flush()
            level = len(block) - len(block.lstrip("#"))
            heading_text = block[level:].strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if heading_text:
                heading_stack.append((level, heading_text))
            active_heading = " > ".join(h for _, h in heading_stack) or None
            parent_context = " > ".join(h for _, h in heading_stack[:-1])
            section_has_chunk = False
            if len(block) <= max_chars:
                if parent_context:
                    parent_prefix = f"[Section: {parent_context}]"
                    if len(parent_prefix) + 2 + len(block) <= max_chars:
                        current = f"{parent_prefix}\n\n{block}"
                    else:
                        current = block
                else:
                    current = block
            else:
                for piece in _split_oversized_text(block, max_chars):
                    chunks.append(piece)
                section_has_chunk = True
            continue

        if len(block) > max_chars:
            _flush()
            prefix = _prefix_for_continuation()
            piece_budget = max_chars - (len(prefix) + 2 if prefix else 0)
            if is_table:
                pieces = _split_table_block(block, piece_budget)
            else:
                pieces = _split_oversized_text(block, piece_budget)
            for piece in pieces:
                rendered = f"{prefix}\n\n{piece}" if prefix else piece
                chunks.append(rendered)
                section_has_chunk = True
            current_is_table = False
            continue

        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= target_chars:
            current = candidate
            current_is_table = current_is_table or is_table
            continue

        was_table = current_is_table
        prev = _flush()
        prefix = _prefix_for_continuation()
        parts: list[str] = []
        if prefix and len(prefix) + 2 + len(block) <= max_chars:
            parts.append(prefix)

        if not is_table and not was_table and prev:
            overlap = _trailing_sentence_overlap(prev, overlap_chars)
            if overlap and not overlap.startswith("[Section:"):
                base_len = sum(len(p) + 2 for p in parts) + len(block)
                if base_len + len(overlap) + 2 <= target_chars:
                    parts.append(overlap)

        parts.append(block)
        current = "\n\n".join(parts)
        current_is_table = is_table

    _flush()

    if (
        len(chunks) >= 2
        and len(chunks[-1]) < min_trailing_chars
        and len(chunks[-2]) + 2 + len(chunks[-1]) <= max_chars
    ):
        tail = chunks.pop()
        if active_heading:
            dup_prefix = f"[Section: {active_heading}]\n\n"
            if tail.startswith(dup_prefix):
                tail = tail[len(dup_prefix) :]
        chunks[-1] = f"{chunks[-1]}\n\n{tail}"

    return chunks

