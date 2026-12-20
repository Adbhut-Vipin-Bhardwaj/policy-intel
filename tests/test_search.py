"""Offline unit tests for hybrid search (FTS5 + sqlite-vec + RRF)."""

from pathlib import Path

from policy_intel.config import EMBEDDING_DIM
from policy_intel.retrieval.search import reciprocal_rank_fusion, search_chunks
from policy_intel.storage.db import (
    get_connection,
    init_db,
    replace_document_chunks,
    search_fts,
    search_vec,
    upsert_document,
)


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
            "parsed_content": chunk_text,
            "issuing_authority": issuing_authority,
            "published_at": published_at,
        },
    )
    chunk_ids = replace_document_chunks(
        conn,
        doc_id,
        [{"chunk_index": 0, "chunk_text": chunk_text, "embedding": _basis_vec(vec_index)}],
    )
    return chunk_ids[0]


def test_search_fts_handles_punctuation_and_natural_language(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        _seed_doc(
            conn,
            external_id="101",
            title="PLI Electronics",
            issuing_authority="Ministry of Electronics and IT",
            published_at="2026-12-01T10:00:00Z",
            chunk_text="PLI scheme outlay approved for electronics manufacturing.",
            vec_index=0,
        )
        _seed_doc(
            conn,
            external_id="102",
            title="Highway Update",
            issuing_authority="Ministry of Road Transport",
            published_at="2026-12-01T11:00:00Z",
            chunk_text="New expressway corridor inaugurated.",
            vec_index=1,
        )
        hits = search_fts(conn, "What is the PLI-scheme?")
        assert len(hits) == 1
        assert hits[0]["external_id"] == "101"
        assert isinstance(hits[0], dict)


def test_search_fts_date_to_is_inclusive_for_full_day(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        _seed_doc(
            conn,
            external_id="201",
            title="Same Day Evening",
            issuing_authority="Ministry of Finance",
            published_at="2026-12-02T18:30:00Z",
            chunk_text="Fiscal policy update on budget allocation.",
            vec_index=0,
        )
        _seed_doc(
            conn,
            external_id="202",
            title="Next Day",
            issuing_authority="Ministry of Finance",
            published_at="2026-12-03T00:00:00Z",
            chunk_text="Fiscal policy follow-up announcement.",
            vec_index=1,
        )
        hits = search_fts(
            conn,
            "fiscal policy",
            issuing_authority="Ministry of Finance",
            date_from="2026-12-02",
            date_to="2026-12-02",
        )
        assert [h["external_id"] for h in hits] == ["201"]


def test_search_vec_prefilters_before_limit(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        _seed_doc(
            conn,
            external_id="301",
            title="Closer Wrong Ministry",
            issuing_authority="Ministry A",
            published_at="2026-12-01T09:00:00Z",
            chunk_text="Unrelated text in Ministry A.",
            vec_index=0,
        )
        _seed_doc(
            conn,
            external_id="302",
            title="Target Right Ministry",
            issuing_authority="Ministry B",
            published_at="2026-12-02T09:00:00Z",
            chunk_text="Target release in Ministry B.",
            vec_index=1,
        )
        # Query matches vector 0 exactly, but filter requires Ministry B with limit=1
        hits = search_vec(
            conn,
            _basis_vec(0),
            issuing_authority="Ministry B",
            limit=1,
        )
        assert [h["external_id"] for h in hits] == ["302"]


def test_reciprocal_rank_fusion_boosts_consensus() -> None:
    def _item(cid: int) -> dict:
        return {
            "chunk_id": cid,
            "document_id": cid,
            "external_id": str(cid),
            "title": f"Doc {cid}",
            "issuing_authority": "Ministry",
            "published_at": "2026-12-01T00:00:00Z",
            "url": f"https://example.com/{cid}",
            "chunk_index": 0,
            "chunk_text": f"text {cid}",
        }

    fts = [_item(1), _item(2)]
    vec = [_item(3), _item(2)]
    fused = reciprocal_rank_fusion([fts, vec], rrf_k=60, top_k=3)
    assert fused[0]["chunk_id"] == 2
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]


def test_search_chunks_end_to_end_with_filters(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        _seed_doc(
            conn,
            external_id="401",
            title="Textile PLI",
            issuing_authority="Ministry of Textiles",
            published_at="2026-12-10T10:00:00Z",
            chunk_text="PLI incentives expanded for technical textiles.",
            vec_index=2,
        )
        _seed_doc(
            conn,
            external_id="402",
            title="Electronics PLI",
            issuing_authority="Ministry of Electronics and IT",
            published_at="2026-12-10T10:00:00Z",
            chunk_text="PLI incentives expanded for electronics.",
            vec_index=0,
        )

        # Even if embedding points at Electronics (0), ministry filter returns Textiles (401)
        results = search_chunks(
            "PLI",
            issuing_authority="Ministry of Textiles",
            date_from="2026-12-10",
            date_to="2026-12-10",
            top_k=3,
            conn=conn,
            embed_fn=lambda _q: _basis_vec(0),
        )
        assert [r["external_id"] for r in results] == ["401"]

        # Blank query short-circuits without calling embed_fn
        def _fail_embed(_q: str) -> list[float]:
            raise AssertionError("embed_fn should not be called for blank query")

        assert search_chunks("   ", conn=conn, embed_fn=_fail_embed) == []


def test_search_fts_porter_stemming(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        _seed_doc(
            conn,
            external_id="501",
            title="Solar Subsidy",
            issuing_authority="Ministry of New and Renewable Energy",
            published_at="2026-12-10T10:00:00Z",
            chunk_text="Government announces new subsidy for rooftop solar panels.",
            vec_index=0,
        )
        hits = search_fts(conn, "subsidies")
        assert [h["external_id"] for h in hits] == ["501"]

