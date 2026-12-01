"""Retrieve independently described product alternatives inside explicit type scopes.

Scores are relative to one search's eligible products, not calibrated relevance or
comparable across searches. Callers must retain the independent search descriptions.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ProductSearchHit:
    canonical_id: str
    score: float
    text_cosine: float
    image_cosine: float


def resolve_product_types(description: str, proposed: Sequence[str]) -> tuple[str, ...]:
    """Normalize unambiguous garment nouns, never infer a cultural dress code.

    Multiple recognized nouns leave the proposal untouched because interpretation is
    ambiguous. The caller records any correction alongside the raw model proposal.
    """
    aliases = {
        "Polo shirt": r"\bpolo(?:\s+shirt)?\b",
        "Blazer": r"\b(?:blazer|suit jacket)\b",
        "T-shirt": r"\b(?:t-shirt|tee)\b",
        "Trousers": r"\b(?:trousers|jeans|chinos)\b",
        "Hoodie": r"\bhoodie\b",
        "Cardigan": r"\bcardigan\b",
        "Sneakers": r"\b(?:sneakers|trainers)\b",
        "Sunglasses": r"\bsunglasses\b",
        "Necklace": r"\bnecklace\b",
    }
    matches = [
        kind
        for kind, pattern in aliases.items()
        if re.search(pattern, description, re.IGNORECASE)
    ]
    return tuple(matches if len(matches) == 1 else dict.fromkeys(proposed))


def explicit_color_groups(description: str) -> tuple[str, ...]:
    """Conservative positive-colour scope for generated product descriptions.

    Only a leading black/white/navy or qualified grey phrase is supported. Vague
    palettes, negation, and later component colours abstain. This is not a general
    natural-language parser; e.g. a black sole must not imply a black whole shoe.
    """
    if re.search(r"\b(?:not|no|without|avoid|except)\b", description, re.IGNORECASE):
        return ()
    color = r"(?:off[- ]white|dark blue|dark gr[ae]y|light gr[ae]y|black|white|navy)"
    leading = re.match(
        rf"^\s*{color}(?:\s+or\s+{color})?\b", description, re.IGNORECASE
    )
    if leading is None:
        return ()
    description = leading.group()
    groups: list[str] = []
    for pattern, colors in (
        (r"\bblack\b", ("Black",)),
        (r"\b(?:off[- ]white|white)\b", ("White", "Off White")),
        (r"\b(?:navy|dark blue)\b", ("Dark Blue",)),
        (r"\bdark gr[ae]y\b", ("Dark Grey",)),
        (r"\blight gr[ae]y\b", ("Light Grey",)),
    ):
        if re.search(pattern, description, re.IGNORECASE):
            groups.extend(colors)
    return tuple(dict.fromkeys(groups))


def search_product_types(
    *,
    identifiers: Sequence[str],
    product_types: Sequence[str],
    allowed_types: Sequence[str],
    query: NDArray[np.float32],
    text: NDArray[np.float32],
    image: NDArray[np.float32],
    limit: int = 3,
    text_weight: float = 0.5,
    eligibility: NDArray[np.bool_] | None = None,
) -> tuple[ProductSearchHit, ...]:
    """Apply structural eligibility before combining text and visual similarity.

    An empty eligible set returns no results, never unrelated fallback products.
    Distinct article/colorway IDs are retained. Equal scores use stable ID ordering.
    """
    ids = np.asarray(identifiers, dtype=str)
    if not len(ids) or len(set(identifiers)) != len(ids):
        raise ValueError("product IDs must be nonempty and unique")
    if len(product_types) != len(ids) or not allowed_types:
        raise ValueError("product type alignment or scope is invalid")
    if text.ndim != 2 or text.shape != image.shape or text.shape[0] != len(ids):
        raise ValueError("product matrix shapes differ")
    if query.shape != (text.shape[1],):
        raise ValueError("query dimension differs")
    if limit < 1 or not 0 <= text_weight <= 1:
        raise ValueError("invalid limit or text weight")
    if not bool(np.isfinite(query).all()) or not bool(
        np.isclose(np.linalg.norm(query), 1, atol=1e-4)
    ):
        raise ValueError("query must be finite and L2 normalized")
    mask = np.isin(np.asarray(product_types), allowed_types)
    if eligibility is not None:
        if eligibility.shape != mask.shape or eligibility.dtype != np.bool_:
            raise ValueError("eligibility must be an aligned boolean mask")
        mask &= eligibility
    eligible = np.flatnonzero(mask)
    if not len(eligible):
        return ()
    def cosine_scores(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
        rows = matrix[eligible]
        if not bool(np.isfinite(rows).all()) or not bool(
            np.allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-4)
        ):
            raise ValueError("eligible embeddings must be finite and L2 normalized")
        return rows @ query

    text_scores = cosine_scores(text)
    image_scores = cosine_scores(image)

    def standardize(values: NDArray[np.float32]) -> NDArray[np.float32]:
        return (values - values.mean()) / max(float(values.std()), 1e-6)

    scores = text_weight * standardize(text_scores) + (1 - text_weight) * standardize(
        image_scores
    )
    order = np.lexsort((ids[eligible], -scores))[:limit]
    return tuple(
        ProductSearchHit(
            canonical_id=str(ids[eligible[index]]),
            score=float(scores[index]),
            text_cosine=float(text_scores[index]),
            image_cosine=float(image_scores[index]),
        )
        for index in order
    )
