"""Local embedding helper using sentence-transformers."""

from __future__ import annotations

import logging
from typing import Any

from policy_intel.config import (
    EMBED_BATCH_SIZE,
    EMBED_MAX_BATCH_TOKENS,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, Any] = {}


def _select_device() -> str:
    """Choose the best available PyTorch device (CUDA > XPU > CPU)."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def _get_model(model_name: str = EMBEDDING_MODEL) -> Any:
    """Lazy-load and cache a SentenceTransformer model by name."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        device = _select_device()
        logger.info("Loading embedding model: %s (device=%s)", model_name, device)
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[model_name]


def _validate_dim(embedding: list[float], expected_dim: int = EMBEDDING_DIM) -> list[float]:
    if len(embedding) != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: got {len(embedding)}, expected {expected_dim}"
        )
    return embedding


def _build_token_budget_batches(
    token_lengths: list[int],
    *,
    max_batch_size: int,
    max_batch_tokens: int,
) -> list[list[int]]:
    """Group indices sorted by token length so len(batch) * max_tokens <= max_batch_tokens.

    Always places at least one item in each batch so oversized chunks run solo (batch_size=1).
    """
    ordered = sorted(range(len(token_lengths)), key=lambda i: token_lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []

    for idx in ordered:
        tok_len = token_lengths[idx]
        if current and (
            len(current) >= max_batch_size or (len(current) + 1) * tok_len > max_batch_tokens
        ):
            batches.append(current)
            current = []
        current.append(idx)

    if current:
        batches.append(current)
    return batches


def embed_texts(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = EMBED_BATCH_SIZE,
    max_batch_tokens: int = EMBED_MAX_BATCH_TOKENS,
) -> list[list[float]]:
    """Embed document chunks using token-budget batching (output preserves original input order)."""
    if not texts:
        return []

    model = _get_model(model_name)
    token_lengths = [len(model.tokenizer.encode(t)) for t in texts]
    batches = _build_token_budget_batches(
        token_lengths,
        max_batch_size=batch_size,
        max_batch_tokens=max_batch_tokens,
    )

    results: list[list[float] | None] = [None] * len(texts)
    for batch_indices in batches:
        batch_texts = [texts[i] for i in batch_indices]
        vectors = model.encode(
            batch_texts,
            batch_size=len(batch_texts),
            normalize_embeddings=True,
        )
        for orig_idx, vec in zip(batch_indices, vectors, strict=True):
            results[orig_idx] = _validate_dim(vec.tolist())

    return results  # type: ignore[return-value]


def embed_query(
    query: str,
    model_name: str = EMBEDDING_MODEL,
) -> list[float]:
    """Embed a search query using the model's asymmetric query prompt."""
    model = _get_model(model_name)
    vector = model.encode_query(query, normalize_embeddings=True)
    return _validate_dim(vector.tolist())
