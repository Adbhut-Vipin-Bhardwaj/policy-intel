"""Unit tests for the layout-aware Markdown chunker."""

from policy_intel.retrieval.chunker import chunk_markdown, strip_image_urls


def test_empty_and_whitespace_return_empty_list() -> None:
    assert chunk_markdown("") == []
    assert chunk_markdown("   \n\n\t  ") == []


def test_strip_image_urls_preserves_alt_and_removes_urls() -> None:
    text = "Before ![](https://static.pib.gov.in/a.jpg) middle ![Chart](https://static.pib.gov.in/b.png) after."
    result = strip_image_urls(text)
    assert result == "Before [Image] middle [Image: Chart] after."
    assert "https://" not in result


def test_short_release_returns_single_chunk() -> None:
    doc = "Paragraph one.\n\nParagraph two."
    chunks = chunk_markdown(doc, target_chars=500, max_chars=600)
    assert chunks == [doc]


def test_normal_table_kept_intact() -> None:
    table = (
        "| State | Allocation |\n"
        "| --- | --- |\n"
        "| Maharashtra | 100 |\n"
        "| Karnataka | 200 |"
    )
    doc = f"Intro text.\n\n{table}\n\nClosing remarks."
    chunks = chunk_markdown(doc, target_chars=500, max_chars=600)
    assert len(chunks) == 1
    assert table in chunks[0]


def test_oversized_table_repeats_header_on_every_subchunk() -> None:
    header = "| State | Allocation (Cr) |"
    sep = "| --- | --- |"
    rows = [f"| State {i:02d} | {i * 100} |" for i in range(1, 20)]
    table = "\n".join([header, sep, *rows])

    chunks = chunk_markdown(table, target_chars=150, overlap_chars=40, max_chars=180, min_trailing_chars=20)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 180
        lines = chunk.splitlines()
        assert lines[0] == header
        assert lines[1] == sep


def test_oversized_single_table_row_stays_within_max_chars() -> None:
    header = "| Col | Notes |"
    sep = "| --- | --- |"
    huge_cell = " ".join(["budget"] * 80)
    table = f"{header}\n{sep}\n| A | {huge_cell} |"

    chunks = chunk_markdown(table, target_chars=150, max_chars=180, min_trailing_chars=0)
    assert len(chunks) >= 2
    assert all(len(c) <= 180 for c in chunks)
    assert all(c.startswith(f"{header}\n{sep}\n") for c in chunks)


def test_malformed_table_without_separator_splits_by_line() -> None:
    table = "\n".join([f"| row {i} | val {i} |" for i in range(15)])
    chunks = chunk_markdown(table, target_chars=80, max_chars=100, min_trailing_chars=0)
    assert len(chunks) >= 2
    assert all(len(c) <= 100 for c in chunks)


def test_huge_single_word_hard_sliced_within_max_chars() -> None:
    giant = "x" * 500
    chunks = chunk_markdown(giant, target_chars=120, max_chars=150, min_trailing_chars=0)
    assert len(chunks) == 4
    assert all(len(c) <= 150 for c in chunks)
    assert "".join(chunks) == giant


def test_heading_prefix_and_sentence_overlap() -> None:
    p1 = "First sentence is short. Second sentence carries key context."
    p2 = "Third paragraph continues the discussion about policy targets."
    p3 = "Fourth paragraph wraps up the section cleanly."
    doc = f"## Key Highlights\n\n{p1}\n\n{p2}\n\n{p3}"

    chunks = chunk_markdown(doc, target_chars=140, overlap_chars=60, max_chars=200, min_trailing_chars=0)
    assert len(chunks) >= 2
    assert chunks[0].startswith("## Key Highlights")
    assert chunks[1].startswith("[Section: Key Highlights]")
    assert "Second sentence carries key context." in chunks[1]


def test_tiny_trailing_chunk_merges_when_within_max_chars() -> None:
    p1 = "A" * 100 + "."
    p2 = "Tiny tail."
    doc = f"{p1}\n\n{p2}"
    chunks = chunk_markdown(doc, target_chars=105, overlap_chars=0, max_chars=150, min_trailing_chars=50)
    assert len(chunks) == 1
    assert p2 in chunks[0]


def test_chunking_is_deterministic() -> None:
    doc = "## Title\n\nSentence one. Sentence two.\n\n![img](https://example.com/a.png)"
    assert chunk_markdown(doc) == chunk_markdown(doc)


def test_multilevel_heading_stack_preserves_hierarchy() -> None:
    doc = (
        "## Semiconductor Mission\n\n"
        "Mission overview paragraph.\n\n"
        "### Design Pillar\n\n"
        "First sentence about design grants. Second sentence adds budget context.\n\n"
        "Another paragraph continuing the design pillar section.\n\n"
        "## Next Section\n\n"
        "Fresh top-level content."
    )
    chunks = chunk_markdown(doc, target_chars=140, overlap_chars=40, max_chars=220, min_trailing_chars=0)
    assert chunks[0].startswith("## Semiconductor Mission")
    assert chunks[1].startswith("[Section: Semiconductor Mission]\n\n### Design Pillar")
    assert chunks[2].startswith("[Section: Semiconductor Mission > Design Pillar]")
    assert chunks[-1].startswith("## Next Section")
    assert "Semiconductor Mission" not in chunks[-1]

