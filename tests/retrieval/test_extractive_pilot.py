"""The source-local reader can use only observable phrases in a cited passage."""

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
pilot = importlib.import_module("run_extractive_cultural_pilot")


def test_word_boundaries_page_index_and_type_gate():
    passages = ["The group commonly wore printed cotton jackets."]
    proposed = [
        {"phrase": "cotton jackets", "passage": 1, "type": "Jacket"},
        {"phrase": "cotton jacket", "passage": 1, "type": "Jacket"},
        {"phrase": "silk jackets", "passage": 1, "type": "Jacket"},
        {"phrase": "cotton jackets", "passage": 0, "type": "Jacket"},
    ]
    raw = "```json\n" + json.dumps({"items": proposed}) + "\n```"
    assert pilot.items(raw, passages, {"Jacket"}) == [proposed[0]]
    assert not pilot.items(raw, passages, {"Sweater"})


def test_selection_preserves_cited_phrases_and_distinct_types():
    first = {
        "items": [
            {"phrase": "linen coat", "type": "Coat"},
            {"phrase": "dark wool coat", "type": "Coat"},
        ]
    }
    second = {"items": [{"phrase": "plaid trousers", "type": "Trousers"}]}
    assert pilot.select_searches([first, second]) == [
        {"description": "linen coat", "types": ["Coat"]},
        {"description": "plaid trousers", "types": ["Trousers"]},
    ]


def test_context_fallback_and_source_budget():
    contextual = importlib.import_module("run_contextual_transfer")
    query = "Clothes inspired by a new style"
    empty = {"title": "not usable", "passages": []}
    assert contextual.with_context(query, [empty]) == query
    pages = [empty] + [
        {"title": str(i), "passages": [f"observation number {i}"]} for i in range(3)
    ]
    augmented = contextual.with_context(query, pages)
    assert augmented.startswith(query + "\n")
    assert "observation number 0" in augmented and "observation number 1" in augmented
    assert "observation number 2" not in augmented
