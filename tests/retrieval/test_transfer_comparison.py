"""Protect the transfer protocol's blinding, depth merge and batch decision."""

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

runner = importlib.import_module("run_transfer_comparison")
review = importlib.import_module("transfer_review")


def test_depth_merge_preserves_branches_colorways_and_short_lists():
    branches = [[], ["blue", "black", "white"], ["blue", "green"], ["red"]]
    assert runner.round_robin(branches) == ["blue", "red", "black", "green", "white"]
    assert runner.round_robin([[], ["same"], ["same"]]) == ["same"]
    assert runner.round_robin([]) == []


def test_reject_unstructured_planner_output():
    with pytest.raises(ValueError):
        runner.validate_plan('{"searches":[]}', {"Shirt"})


def batch():
    families = ("literal", "aesthetic", "occasion", "mixed") * 2
    queries = [{"id": str(i), "family": family} for i, family in enumerate(families)]
    sides = review.assign_sides(queries, 17)
    results = [
        {
            "id": q["id"],
            "direct": list(range(5)),
            "planned": list(range(5)),
            "invalid_plan": False,
        }
        for q in queries
    ]
    ratings = {
        i: {
            "left": True,
            "right": True,
            "preference": "left" if direct == "right" else "right",
        }
        for i, direct in sides.items()
    }
    return (
        queries,
        sides,
        results,
        {"batch": "test-id", "mode": "fake", "ratings": ratings},
    )


def test_blind_decision_counts_literal_regressions_even_with_enough_wins():
    queries, sides, results, export = batch()
    assert list(sides.values()).count("left") == 4
    assert review.assign_sides(queries, 17) == sides

    def evaluate():
        return review.summarize(export, "test-id", "fake", queries, sides, results)

    assert evaluate()["rule_outcome"] == "validate_planner"
    assert not evaluate()["eligible_for_decision"]
    literal = queries[0]["id"]
    candidate = "right" if sides[literal] == "left" else "left"
    export["ratings"][literal][candidate] = False
    export["ratings"][literal]["preference"] = sides[literal]
    assert evaluate()["totals"]["planned"] == 7
    assert evaluate()["rule_outcome"] == "retain_direct"
    for q in queries:
        if q["family"] == "literal":
            export["ratings"][q["id"]] = {
                "left": False,
                "right": False,
                "preference": "neither",
            }
    assert evaluate()["rule_outcome"] == "investigate_literal_coverage"


def test_foreign_incomplete_and_nonboolean_exports_rejected():
    queries, sides, results, export = batch()
    with pytest.raises(ValueError, match="another batch"):
        review.summarize(export, "test-id", "official", queries, sides, results)
    export["ratings"]["0"]["left"] = "no"
    with pytest.raises(ValueError, match="boolean"):
        review.summarize(export, "test-id", "fake", queries, sides, results)
    export["ratings"].pop("4")
    with pytest.raises(ValueError, match="all eight"):
        review.summarize(export, "test-id", "fake", queries, sides, results)
