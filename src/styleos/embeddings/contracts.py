"""Narrow validated interface for the one local multimodal encoder."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

EMBEDDING_DIMENSION = 2048


class EncoderAdapter(Protocol):
    """All product and query modalities must share one validated output space."""

    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]: ...

    def encode_product_texts(
        self, texts: Sequence[str]
    ) -> tuple[tuple[float, ...], ...]: ...

    def encode_product_images(
        self, paths: Sequence[Path]
    ) -> tuple[tuple[float, ...], ...]: ...

    def describe_runtime(self) -> dict[str, str]: ...


class EmbeddingValidationError(ValueError):
    """Raised when an encoder output cannot safely enter retrieval artifacts."""


def validate_embedding_batch(
    vectors: Sequence[Sequence[float]], expected_count: int
) -> tuple[tuple[float, ...], ...]:
    """Validate output shape, finiteness and L2 normalization deterministically."""

    if len(vectors) != expected_count:
        raise EmbeddingValidationError(
            "encoder output count does not match input count"
        )
    validated: list[tuple[float, ...]] = []
    for vector in vectors:
        if len(vector) != EMBEDDING_DIMENSION:
            raise EmbeddingValidationError("encoder output has the wrong dimension")
        values = tuple(float(value) for value in vector)
        if not all(math.isfinite(value) for value in values):
            raise EmbeddingValidationError("encoder output contains non-finite values")
        norm = math.sqrt(sum(value * value for value in values))
        if norm <= 1e-8:
            raise EmbeddingValidationError("encoder output has zero norm")
        if not math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise EmbeddingValidationError("encoder output is not L2-normalized")
        validated.append(values)
    return tuple(validated)


class DeterministicFakeEncoder:
    """Dependency-free fake that makes interface tests reproducible before setup."""

    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return self._encode("query", tuple(texts))

    def encode_product_texts(
        self, texts: Sequence[str]
    ) -> tuple[tuple[float, ...], ...]:
        return self._encode("product_text", tuple(texts))

    def encode_product_images(
        self, paths: Sequence[Path]
    ) -> tuple[tuple[float, ...], ...]:
        return self._encode("product_image", tuple(str(path) for path in paths))

    def describe_runtime(self) -> dict[str, str]:
        return {
            "adapter": "deterministic_fake",
            "output_dimension": str(EMBEDDING_DIMENSION),
        }

    @staticmethod
    def _encode(kind: str, inputs: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        vectors = tuple(
            _normalised_hash_vector(f"{kind}\0{value}".encode()) for value in inputs
        )
        return validate_embedding_batch(vectors, len(inputs))


def _normalised_hash_vector(seed: bytes) -> tuple[float, ...]:
    values: list[float] = []
    counter = 0
    while len(values) < EMBEDDING_DIMENSION:
        digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        values.extend((byte - 127.5) / 127.5 for byte in digest)
        counter += 1
    values = values[:EMBEDDING_DIMENSION]
    norm = math.sqrt(sum(value * value for value in values))
    return tuple(value / norm for value in values)
