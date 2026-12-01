"""Source-owned citations cannot be fabricated by compiler output."""

import json
from unittest.mock import Mock

import pytest

from styleos.retrieval.evidence_queries import (
    compile_queries,
    evidence_packet,
    response_schema,
    validate_queries,
)

PASSAGES = [
    {
        "id": "original",
        "title": "A person's wardrobe",
        "text": "A person wore a black cotton jacket.",
    }
]
QUERY = {
    "text": "black cotton jacket",
    "evidence_ids": ["E0"],
    "relation": "observed_wearing",
}


def test_citations_remain_exact_source_data():
    evidence = evidence_packet(PASSAGES)
    result = validate_queries(json.dumps({"queries": [QUERY]}), evidence)
    assert result[0]["evidence"][0]["text"] == PASSAGES[0]["text"]
    assert result[0]["evidence"][0]["source_id"] == "original"
    invented = QUERY | {"quote": "A fake quotation"}
    with pytest.raises(ValueError):
        validate_queries(json.dumps({"queries": [invented]}), evidence)


@pytest.mark.parametrize(
    "change",
    [
        {"evidence_ids": ["missing"]},
        {"evidence_ids": ["E0", "E0"]},
        {"relation": "implied"},
        {"text": " "},
    ],
)
def test_unknown_or_ambiguous_provenance_fails(change):
    with pytest.raises(ValueError):
        validate_queries(
            json.dumps({"queries": [QUERY | change]}), evidence_packet(PASSAGES)
        )


def test_empty_sources_bypass_model_and_duplicates_rejected():
    fail = Mock(side_effect=AssertionError("unexpected model"))
    assert compile_queries("request", [], fail)["queries"] == []
    with pytest.raises(ValueError, match="duplicate"):
        validate_queries(
            json.dumps({"queries": [QUERY, QUERY]}), evidence_packet(PASSAGES)
        )


def test_compiler_sends_only_source_packet_and_request():
    generate = Mock(return_value=json.dumps({"queries": [QUERY]}))
    result = compile_queries("a literal request", PASSAGES, generate)
    payload = json.loads(generate.call_args.args[0])
    assert set(payload) == {"request", "evidence"}
    assert payload["request"] == "a literal request"
    assert result["queries"][0]["text"] == QUERY["text"]
    schema = response_schema(payload["evidence"])
    assert schema["$defs"]["EvidenceQuery"]["properties"]["evidence_ids"]["items"][
        "enum"
    ] == ["E0"]
