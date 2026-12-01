"""Tests for pre-model encoder boundary validation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from styleos.embeddings.contracts import (
    EMBEDDING_DIMENSION,
    DeterministicFakeEncoder,
    EmbeddingValidationError,
    validate_embedding_batch,
)


def test_fake_adapter_is_reproducible_and_normalized_per_modality() -> None:
    encoder = DeterministicFakeEncoder()

    first = encoder.encode_queries(["outdoor techno festival"])
    second = encoder.encode_queries(["outdoor techno festival"])
    image = encoder.encode_product_images([Path("shirt.jpg")])

    assert first == second
    assert len(first[0]) == EMBEDDING_DIMENSION
    assert math.isclose(sum(value * value for value in image[0]), 1.0, rel_tol=1e-5)


@pytest.mark.parametrize(
    "vectors, expected_count, message",
    [
        ((), 1, "count"),
        (((0.0,) * EMBEDDING_DIMENSION,), 1, "zero norm"),
        (((float("nan"),) + (0.0,) * (EMBEDDING_DIMENSION - 1),), 1, "non-finite"),
        (((1.0,) * (EMBEDDING_DIMENSION - 1),), 1, "wrong dimension"),
    ],
)
def test_validator_rejects_invalid_encoder_outputs(
    vectors: tuple[tuple[float, ...], ...], expected_count: int, message: str
) -> None:
    with pytest.raises(EmbeddingValidationError, match=message):
        validate_embedding_batch(vectors, expected_count)
