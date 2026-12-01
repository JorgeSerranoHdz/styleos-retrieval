"""Guard attribute rescue against changing a component or losing the garment color."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
module = importlib.import_module("attribute_ranker")


@pytest.mark.parametrize(
    ("description", "scope"),
    [
        ("A shirt for wearing underneath a denim overshirt", ("Shirt",)),
        ("Black cotton chinos in a straight cut, not loose-fit", ("Trousers",)),
        ("Dark navy tapered trousers", ("Trousers",)),
    ],
)
def test_unrelated_or_negated_attributes_abstain(description, scope):
    assert module.request_attributes(description, scope) is None


def test_relaxed_straight_rescue_preserves_type_and_color():
    def product(color, details):
        return {
            "product_type_name": "Trousers",
            "colour_group_name": color,
            "detail_description": details,
        }

    products = {
        "tapered": product("Black", "Relaxed fit cotton trousers with tapered legs."),
        "good": product(
            "Black", "Cotton twill trousers. Relaxed fit with straight legs."
        ),
        "wrong": product(
            "Dark Blue", "Cotton twill trousers. Loose fit with straight legs."
        ),
    }
    matrix = np.eye(3, dtype=np.float32)
    matrices = SimpleNamespace(canonical_ids=list(products), text=matrix, image=matrix)
    ranker = module.AttributeRanker(matrices, products)
    search = {
        "types": ["Trousers"],
        "description": "Men's black cotton trousers with a relaxed fit and straight legs.",
    }
    assert ranker.repair(["tapered", "wrong"], [search], matrix[:1]) == [
        "good",
        "wrong",
    ]
    assert ranker.repair(["good", "wrong"], [search], matrix[:1]) == ["good", "wrong"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("An office look", ["padded", "shirt"]),
        ("An office look with a navy vest", ["shirt"]),
    ],
)
def test_padded_vest_excludes_mislabeled_suit_waistcoat(query, expected):
    products = {
        "suit": ("Outdoor Waistcoat", "Dark Blue", "Suit waistcoat in woven fabric."),
        "padded": ("Jacket", "Black", "Lightweight, padded gilet with a hood."),
        "shirt": ("Shirt", "White", "Oxford shirt in cotton."),
    }
    catalog = {
        key: {
            "product_type_name": kind,
            "colour_group_name": color,
            "detail_description": description,
        }
        for key, (kind, color, description) in products.items()
    }
    matrix = np.eye(3, dtype=np.float32)
    matrices = SimpleNamespace(canonical_ids=list(catalog), text=matrix, image=matrix)
    ranker = module.AttributeRanker(matrices, catalog)
    search = {
        "types": ["Outdoor Waistcoat"],
        "description": "Navy quilted sleeveless vest with a zip front and stand collar",
    }
    assert (
        module.repair_padded_vests(
            matrices, catalog, ranker, ["suit", "shirt"], [search], matrix[:1], query
        )
        == expected
    )
