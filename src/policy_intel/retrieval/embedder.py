"""Local embedding helper using sentence-transformers."""

from __future__ import annotations

import logging
from typing import Any

from policy_intel.config import EMBED_BATCH_SIZE, EMBEDDING_DIM, EMBEDDING_MODEL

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


def embed_texts(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = EMBED_BATCH_SIZE,
) -> list[list[float]]:
    """Embed document chunks without a query instruction prompt."""
    if not texts:
        return []

    model = _get_model(model_name)
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    return [_validate_dim(vec.tolist()) for vec in vectors]


def embed_query(
    query: str,
    model_name: str = EMBEDDING_MODEL,
) -> list[float]:
    """Embed a search query using the model's asymmetric query prompt."""
    model = _get_model(model_name)
    vector = model.encode_query(query, normalize_embeddings=True)
    return _validate_dim(vector.tolist())
