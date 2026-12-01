"""Candidate coverage diagnostics; no expansion, fusion tuning or model loading."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def rank_candidates(
    *,
    identifiers: Sequence[str],
    query: NDArray[np.float32],
    text: NDArray[np.float32],
    image: NDArray[np.float32],
    limit: int,
) -> list[dict[str, object]]:
    """Union two top-N sets; retain global ranks, scores and separate colorways."""
    ids = np.asarray(identifiers, dtype=str)
    if len(set(identifiers)) != len(ids) or not len(ids):
        raise ValueError("product IDs must be unique and nonempty")
    if text.shape != image.shape or text.ndim != 2 or text.shape[0] != len(ids):
        raise ValueError("product matrix shapes differ")
    if query.shape != (text.shape[1],) or limit < 1:
        raise ValueError("invalid query dimension or candidate limit")
    for matrix in (text, image, query):
        if not bool(np.isfinite(matrix).all()):
            raise ValueError("non-finite embeddings")
        if not bool(np.allclose(np.linalg.norm(matrix, axis=-1), 1, atol=1e-4)):
            raise ValueError("embeddings must be L2 normalized")
    scores = {"text": text @ query, "image": image @ query}
    orders = {name: np.lexsort((ids, -values)) for name, values in scores.items()}
    ranks: dict[str, NDArray[np.int64]] = {}
    for name, order in orders.items():
        ranks[name] = np.empty(len(ids), dtype=np.int64)
        ranks[name][order] = np.arange(1, len(ids) + 1)
    # Round-robin is a browsing order, not a fused relevance score.
    union = dict.fromkeys(
        int(index)
        for pair in zip(orders["text"][:limit], orders["image"][:limit], strict=True)
        for index in pair
    )
    return [
        {
            "canonical_id": str(ids[index]),
            "text_rank": int(ranks["text"][index]),
            "image_rank": int(ranks["image"][index]),
            "text_score": float(scores["text"][index]),
            "image_score": float(scores["image"][index]),
            "in_text_candidates": bool(ranks["text"][index] <= limit),
            "in_image_candidates": bool(ranks["image"][index] <= limit),
        }
        for index in union
    ]
