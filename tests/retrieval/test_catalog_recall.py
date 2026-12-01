"""Regression checks for colour-scoped recovery from catalogue aliases."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from styleos.retrieval.catalog_color import principal_color

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
ranker_module = importlib.import_module("catalog_recall_ranker")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Gorro de punto rojo liso, con vuelta.", ("Red", "Dark Red")),
        ("Dark green cotton cap with a curved visor.", ("Dark Green",)),
        ("Zapatilla de lona con suela roja.", ()),
        ("Black-soled canvas sneakers.", ()),
        ("Black and red track jacket.", ()),
        ("Gorro rojo-naranja de punto.", ()),
        ("A cap in a vivid colour.", ()),
        ("Gorra negra que no sea de lana.", ("Black",)),
        ("Un gorro rojo sin visera.", ("Red", "Dark Red")),
        ("Gorra roja o negra.", ()),
        ("Red cap but not dark red.", ()),
        ("A red plaid shirt.", ()),
    ],
)
def test_principal_color(text, expected):
    assert principal_color(text) == expected


def test_recall_fills_empty_branch_and_preserves_existing_color_match():
    def row(kind, color, label, group="Shoes"):
        return {
            "product_type_name": kind,
            "product_group_name": group,
            "product_name": f"Core {label}",
            "detail_description": f"Simple {label} in leather",
            "colour_group_name": color,
            "graphical_appearance_name": "Solid",
        }

    products = {
        "dark": row("Flat shoes", "Black", "loafer"),
        "light": row("Other shoe", "White", "loafer"),
        "irrelevant": row("Boots", "White", "boot"),
        "other": row("Coat", "Black", "coat", group="Upper body"),
    }
    vector = np.array([1, 0], dtype=np.float32)
    matrix = np.tile(vector, (len(products), 1))
    matrices = SimpleNamespace(canonical_ids=list(products), text=matrix, image=matrix)
    ranker = ranker_module.CatalogRecallRanker(matrices, products)
    searches = [
        {"description": "White loafer in smooth leather.", "types": ["Flat shoes"]},
        {"description": "Warm coat.", "types": ["Coat"]},
    ]
    assert ranker.repair(["other"], searches, [vector, vector]) == ["light", "other"]
    products["light"]["graphical_appearance_name"] = "Colour blocking"
    ranker = ranker_module.CatalogRecallRanker(matrices, products)
    assert ranker.repair(["other"], searches, [vector, vector]) == ["other"]
    products["dark"]["colour_group_name"] = "White"
    ranker = ranker_module.CatalogRecallRanker(matrices, products)
    assert ranker.repair(["dark", "other"], searches, [vector, vector]) == [
        "dark",
        "other",
    ]
