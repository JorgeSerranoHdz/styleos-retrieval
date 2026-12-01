"""Scope admission cannot silently contradict the model's explicit decision."""

import json
from unittest.mock import Mock

import pytest

from styleos.retrieval.scoped_queries import compile_scoped


def test_unusable_scope_cannot_admit_queries():
    query = {"text": "shirt", "evidence_ids": ["E0"], "relation": "observed_wearing"}
    output = {
        "assessment": {
            "requested_scope": "old",
            "source_scope": "recent",
            "usable": False,
        },
        "queries": [query],
    }
    with pytest.raises(ValueError, match="contradict"):
        compile_scoped(
            "request",
            [{"id": "source", "text": "text"}],
            Mock(return_value=json.dumps(output)),
        )


def test_scoped_compilation_preserves_evidence_and_bypasses_empty_sources():
    fail = Mock(side_effect=AssertionError("unexpected generation"))
    assert compile_scoped("request", [], fail)["queries"] == []
    output = {
        "assessment": {
            "requested_scope": "a person",
            "source_scope": "same person",
            "usable": True,
        },
        "queries": [
            {"text": "shirt", "evidence_ids": ["E0"], "relation": "observed_wearing"}
        ],
    }
    result = compile_scoped(
        "request",
        [{"id": "original", "text": "text"}],
        Mock(return_value=json.dumps(output)),
    )
    assert result["queries"][0]["evidence"][0]["source_id"] == "original"
