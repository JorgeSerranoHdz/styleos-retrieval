"""Structural eligibility and article identity are independent of semantic scores."""

import numpy as np
import pytest

from styleos.retrieval.product_search import (
    explicit_color_groups,
    resolve_product_types,
    search_product_types,
)


def test_higher_scoring_wrong_type_cannot_leak_into_results():
    vectors = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    hits = search_product_types(
        identifiers=["swim", "linen-blue", "linen-white"],
        product_types=["Swimwear bottom", "Trousers", "Trousers"],
        allowed_types=["Trousers"],
        query=np.array([1, 0], dtype=np.float32),
        text=vectors,
        image=vectors,
    )
    assert [hit.canonical_id for hit in hits] == ["linen-blue", "linen-white"]


def test_empty_scope_has_no_fallback_and_colorway_ties_are_stable():
    vectors = np.array([[1, 0], [1, 0]], dtype=np.float32)

    def search(allowed_types: list[str]):
        return search_product_types(
            identifiers=["blue", "black"],
            product_types=["Shirt", "Shirt"],
            query=np.array([1, 0], dtype=np.float32),
            text=vectors,
            image=vectors,
            allowed_types=allowed_types,
        )

    assert search(["Jacket"]) == ()
    hits = search(["Shirt"])
    assert [hit.canonical_id for hit in hits] == ["black", "blue"]
    assert all(hit.score == 0 for hit in hits)


def test_nonfinite_eligible_vectors_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        search_product_types(
            identifiers=["bad"],
            product_types=["Shirt"],
            allowed_types=["Shirt"],
            query=np.array([1, 0], dtype=np.float32),
            text=np.array([[np.nan, 0]], dtype=np.float32),
            image=np.array([[1, 0]], dtype=np.float32),
        )


def test_scope_corrections_do_not_translate_cultural_queries():
    assert resolve_product_types("Cotton polo shirt", ["Shirt"]) == ("Polo shirt",)
    assert resolve_product_types("Wool suit jacket", ["Jacket"]) == ("Blazer",)
    assert resolve_product_types("Tech-bro office clothing", ["Jacket"]) == ("Jacket",)
    assert resolve_product_types("Jeans or a polo", ["Trousers", "Polo shirt"]) == (
        "Trousers",
        "Polo shirt",
    )
    assert explicit_color_groups("Black or white sneakers") == (
        "Black",
        "White",
        "Off White",
    )
    assert explicit_color_groups("Muted neutral cap") == ()
    assert explicit_color_groups("Avoid black trousers") == ()
    assert explicit_color_groups("Leather sneakers with a black sole") == ()


def test_explicit_eligibility_has_no_unrelated_fallback():
    vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
    hits = search_product_types(
        identifiers=["white", "black"],
        product_types=["Cap", "Cap"],
        allowed_types=["Cap"],
        eligibility=np.array([False, True]),
        query=np.array([1, 0], dtype=np.float32),
        text=vectors,
        image=vectors,
    )
    assert [hit.canonical_id for hit in hits] == ["black"]
