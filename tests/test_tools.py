"""Offline unit tests for agent tools (search_releases, get_full_release)."""

from pathlib import Path

from policy_intel.agent.tools import calculate, dispatch_tool, get_full_release, search_releases
from policy_intel.config import EMBEDDING_DIM
from policy_intel.storage.db import get_connection, init_db, replace_document_chunks, upsert_document


def _basis_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[index] = 1.0
    return vec


def _seed_doc(
    conn,
    *,
    external_id: str,
    title: str,
    issuing_authority: str,
    published_at: str,
    parsed_content: str,
    chunk_text: str,
    vec_index: int,
) -> int:
    doc_id = upsert_document(
        conn,
        {
            "source": "pib",
            "external_id": external_id,
            "title": title,
            "subtitle": None,
            "url": f"https://www.pib.gov.in/PressReleasePage.aspx?PRID={external_id}",
            "raw_content_path": f"raw/pib/{external_id}.html",
            "raw_content_hash": f"hash-{external_id}",
            "parsed_content": parsed_content,
            "issuing_authority": issuing_authority,
            "published_at": published_at,
        },
    )
    replace_document_chunks(
        conn,
        doc_id,
        [{"chunk_index": 0, "chunk_text": chunk_text, "embedding": _basis_vec(vec_index)}],
    )
    return doc_id


def test_search_releases_returns_expected_keys_and_filters(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        doc_id = _seed_doc(
            conn,
            external_id="201",
            title="Solar Subsidy Update",
            issuing_authority="Ministry of New and Renewable Energy",
            published_at="2026-12-10T09:00:00Z",
            parsed_content="# Solar Subsidy\n\nFull markdown body with [Image](https://example.com/a.png).",
            chunk_text="Solar rooftop subsidy expanded for residential households.",
            vec_index=0,
        )
        _seed_doc(
            conn,
            external_id="202",
            title="Rail Freight Note",
            issuing_authority="Ministry of Railways",
            published_at="2026-12-11T09:00:00Z",
            parsed_content="Rail freight traffic grew 5%.",
            chunk_text="Rail freight traffic grew 5%.",
            vec_index=1,
        )

        hits = search_releases(
            "solar subsidy",
            issuing_authority="Ministry of New and Renewable Energy",
            conn=conn,
            embed_fn=lambda _: _basis_vec(0),
        )

    assert len(hits) == 1
    assert set(hits[0].keys()) == {
        "document_id",
        "title",
        "issuing_authority",
        "published_at",
        "url",
        "snippet",
    }
    assert hits[0]["document_id"] == doc_id
    assert "Solar rooftop subsidy" in hits[0]["snippet"]


def test_get_full_release_returns_markdown_and_omits_internal_paths(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        doc_id = _seed_doc(
            conn,
            external_id="301",
            title="Budget Highlights",
            issuing_authority="Ministry of Finance",
            published_at="2026-12-12T12:00:00Z",
            parsed_content="| Item | Allocation |\n|---|---|\n| R&D | 100 Cr |",
            chunk_text="R&D allocation 100 Cr.",
            vec_index=2,
        )

        doc = get_full_release(doc_id, conn=conn)

    assert doc is not None
    assert doc["document_id"] == doc_id
    assert "| R&D | 100 Cr |" in doc["parsed_content"]
    assert "external_id" not in doc
    assert "raw_content_path" not in doc
    assert "raw_content_hash" not in doc


def test_get_full_release_handles_missing_and_invalid_ids(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        assert get_full_release(9999, conn=conn) is None
        assert get_full_release(0, conn=conn) is None
        assert get_full_release(-5, conn=conn) is None


def test_calculate_supports_indian_commas_and_blocks_unsafe_syntax() -> None:
    res = calculate("2,01,31,892 + 1,38,10,570 + 39,81,123")
    assert res["result"] == 37923585
    assert calculate("(100 - 20) / 4")["result"] == 20.0
    assert "error" in calculate("__import__('os').system('echo nope')")
    assert "error" in calculate("9 ** 999999")
    assert "error" in calculate("1 / 0")
    assert "error" in dispatch_tool("calculate", {"expression": 123})

