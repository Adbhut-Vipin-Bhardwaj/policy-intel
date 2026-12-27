"""Offline unit tests for token-budget embedding batching."""

from policy_intel.retrieval.embedder import _build_token_budget_batches


def test_token_budget_batches_isolates_long_chunk_and_preserves_indices() -> None:
    # index 1 is a Devanagari-style 1656-token outlier; index 5 exceeds max_batch_tokens alone
    lengths = [300, 1656, 350, 320, 400, 3500]
    batches = _build_token_budget_batches(lengths, max_batch_size=8, max_batch_tokens=3000)

    # Every index appears exactly once
    assert sorted(idx for b in batches for idx in b) == [0, 1, 2, 3, 4, 5]
    # Short chunks batch together; both oversized chunks run solo
    assert [1] in batches
    assert [5] in batches
    for batch in batches:
        assert len(batch) <= 8
        if len(batch) > 1:
            assert len(batch) * max(lengths[i] for i in batch) <= 3000

