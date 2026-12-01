import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
stylist = importlib.import_module("query_local_stylist")


def test_missing_reference_uses_one_lookup_then_clarifies(monkeypatch):
    calls = []
    monkeypatch.setattr(stylist, "evidence_for", lambda q, t: [])

    def generate(query, system):
        calls.append(query)
        if len(calls) == 1:
            return '{"lookup":"example"}'
        assert json.loads(query)["sources"] == []
        return '{"question":"What shapes or colours do you mean by example?"}'

    result = stylist.decide("An example look", generate, set())
    assert result["question"] and result["trace"]["calls"] == len(calls) == 2


def test_search_term_cannot_replace_user_reference():
    with pytest.raises(ValueError, match="reference"):
        stylist.evidence_for("A nordcore look", "normcore")
