"""Small, testable interfaces for product-level reranking."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class RerankerOutputError(ValueError):
    """Raised when a reranker emits unusable scores."""


@dataclass(frozen=True, slots=True)
class RerankerProduct:
    """The complete product document evaluated against one user query."""

    canonical_id: str
    document: str
    image_path: Path

    def __post_init__(self) -> None:
        if not self.canonical_id.strip() or not self.document.strip():
            raise ValueError("reranker product identity and document are required")
        if not self.image_path.is_file():
            raise ValueError("reranker product image is missing")


class RerankerAdapter(Protocol):
    """Scores query/product pairs without changing the candidate population."""

    def score_pairs(
        self, query_text: str, products: Sequence[RerankerProduct]
    ) -> tuple[float, ...]: ...

    def describe_runtime(self) -> dict[str, str]: ...


class DeterministicFakeReranker:
    """Dependency-free scorer used only to test pipeline mechanics before model setup."""

    def score_pairs(
        self, query_text: str, products: Sequence[RerankerProduct]
    ) -> tuple[float, ...]:
        return validate_reranker_scores(
            tuple(
                int.from_bytes(
                    hashlib.sha256(
                        f"reranker-fake-r1\0{query_text}\0{product.canonical_id}".encode()
                    ).digest()[:8],
                    "big",
                )
                / float(2**64 - 1)
                for product in products
            ),
            expected_count=len(products),
        )

    def describe_runtime(self) -> dict[str, str]:
        return {"adapter": "deterministic_fake_reranker", "model_loaded": "false"}


def validate_reranker_scores(
    scores: Sequence[float], *, expected_count: int
) -> tuple[float, ...]:
    """Reject count, finiteness and shape failures before rankings are published."""

    if len(scores) != expected_count:
        raise RerankerOutputError("reranker score count does not match candidate count")
    values = tuple(float(score) for score in scores)
    if not all(math.isfinite(score) for score in values):
        raise RerankerOutputError("reranker score is non-finite")
    return values
