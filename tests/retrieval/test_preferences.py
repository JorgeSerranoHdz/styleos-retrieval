import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from styleos.retrieval.full_catalog_fusion import ProductMatrices
from styleos.retrieval.preferences import (
    PreferenceEvidence,
    build_preferences,
    order_checksum,
)

IDS = tuple(f"product-{i}" for i in range(12))


def evidence(**changes):
    fields = {
        "profile_id": "p",
        "display_name": "P",
        "provenance": "test",
        "catalogue_revision": "cat",
        "embedding_revision": "model",
        "order_checksum": order_checksum(IDS),
        "liked": IDS[:8],
    }
    return PreferenceEvidence.model_validate({**fields, **changes})


def matrices():
    text = np.eye(2, dtype=np.float32)[[0] * 8 + [1] * 4]
    return ProductMatrices(IDS, text, text[:, ::-1].copy(), "model")


def test_persistence_formula_modalities_and_seed_exclusion():
    rows = matrices()
    ev = evidence(disliked=IDS[8:], benchmark=True)
    restored = PreferenceEvidence.model_validate_json(ev.model_dump_json())
    assert ev.checksum == restored.checksum
    result = build_preferences(restored, rows, catalogue_revision="cat")
    assert result.seed_ids == frozenset(IDS)
    assert np.allclose(result.image, [-1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert np.allclose(result.text, [1 / np.sqrt(2), -1 / np.sqrt(2)])
    positive = build_preferences(evidence(), rows, catalogue_revision="cat")
    assert np.array_equal(positive.text, [1, 0])
    assert positive.revision != result.revision
    renamed = build_preferences(
        evidence(display_name="another", description="blue"),
        rows,
        catalogue_revision="cat",
    )
    assert np.array_equal(renamed.image, positive.image)


@given(st.permutations(IDS[:8]))
def test_seed_order_is_irrelevant(likes):
    rng = np.random.default_rng(20261122)
    features = rng.normal(size=(12, 5)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    rows = ProductMatrices(IDS, features, features[:, ::-1].copy(), "model")
    a = build_preferences(evidence(), rows, catalogue_revision="cat")
    b = build_preferences(evidence(liked=likes), rows, catalogue_revision="cat")
    assert a.revision == b.revision
    assert np.array_equal(a.image, b.image) and np.array_equal(a.text, b.text)


@pytest.mark.parametrize(
    "changes",
    [
        {"liked": IDS[:7]},
        {"liked": IDS[:7] + (IDS[0],)},
        {"disliked": (IDS[3],)},
        {"benchmark": True},
        {"embedding_revision": "other"},
        {"catalogue_revision": "old"},
        {"order_checksum": order_checksum(IDS[::-1])},
        {"disliked": ("absent",)},
    ],
)
def test_invalid_evidence(changes):
    with pytest.raises(ValueError):
        build_preferences(evidence(**changes), matrices(), catalogue_revision="cat")


def test_cancellation_is_an_error():
    rows = matrices()
    rows.text[:] = [1, 0]
    with pytest.raises(ValueError, match="degenerate"):
        build_preferences(evidence(disliked=IDS[8:]), rows, catalogue_revision="cat")
