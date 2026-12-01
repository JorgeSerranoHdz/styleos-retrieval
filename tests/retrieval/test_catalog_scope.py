import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from styleos.retrieval.catalog_scope import CatalogScope

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
ranker = importlib.import_module("catalog_scope_ranker")


def product(
    kind="A", name="First layer", desc="Woven smock with side pockets", group="Upper"
):
    return {
        "product_type_name": kind,
        "product_name": name,
        "detail_description": desc,
        "product_group_name": group,
        "colour_group_name": "Black",
    }


def test_only_admitted_same_group_and_two_matching_fields_can_expand_sparse_type():
    catalog = {
        "a": product(),
        "b": product("B", "Second layer", "Quilted smock in woven cotton"),
        "c": product("B", "Other layer", "Jacket with a matching smock"),
        "d": product("B", "Second coat"),
        "e": product("B", group="Lower"),
        "f": product("B", desc=""),
        "excluded": product("B"),
    }
    scope = CatalogScope.build(catalog, list("abcdef"), 3)
    assert scope.additions == {"A": {"b"}}
    assert CatalogScope.build(catalog, list("abcdef"), 1).additions == {}


def test_guarded_repair_preserves_slots_and_obeys_palette_and_multi_type_scope():
    catalog = {"a": product(), "b": product("B"), "c": product("C", "Other shirt")}
    catalog["b"]["colour_group_name"] = "White"
    query = np.array([1, 0], dtype=np.float32)
    matrix = np.array([[0, 1], [1, 0], [-1, 0]], dtype=np.float32)
    matrices = SimpleNamespace(canonical_ids=list(catalog), text=matrix, image=matrix)
    scoped = ranker.CatalogScopeRanker(matrices, catalog)

    def run(text, kinds):
        return scoped.repair(
            ["a", "c"], [{"description": text, "types": kinds}], [query]
        )

    assert run("Quilted smock", ["A"]) == ["b", "c"]
    assert run("Black smock", ["A"]) == ["a", "c"]
    assert run("Smock", ["A", "C"]) == ["a", "c"]


def test_simultaneous_substitutions_cannot_duplicate_or_displace_another_slot():
    ranked = ["a", "b", "c"]
    assert ranker.replace_leaders(ranked, [("a", "c"), ("a", "d"), ("b", "d")]) == [
        "d",
        "b",
        "c",
    ]
    assert ranked == ["a", "b", "c"]
