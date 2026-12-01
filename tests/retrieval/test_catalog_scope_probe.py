"""A catalogue disagreement requires independent designs and a concentrated vote."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
probe = importlib.import_module("probe_catalog_scope")


def scope(types, designs=None):
    if designs is None:
        designs = list(range(len(types)))
    return probe.supported_scope(("Boots",), range(len(types)), types, designs)[0]


def test_support_and_abstention():
    assert scope(["Jacket"] * 8 + ["Shirt"] * 4) == ("Jacket",)
    assert scope(["Jacket"] * 6 + ["Shirt"] * 5 + ["Bag"]) == ("Jacket", "Shirt")
    assert scope(["Jacket"] * 6 + ["Shirt"] * 3 + ["Bag"] * 3) == ("Boots",)
    assert scope(["Jacket"] * 11 + ["Boots"]) == ("Boots",)
    assert scope(["Jacket"] * 11) == ("Boots",)


def test_extra_colourways_cannot_supply_missing_votes():
    assert scope(["Jacket"] * 30, ["one design"] * 30) == ("Boots",)
