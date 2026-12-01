"""Source applicability must be complete and must preserve source text."""

import json
from unittest.mock import Mock

import pytest

from styleos.retrieval.evidence_applicability import select_applicable


def test_applicable_selection_preserves_sources_and_excludes_rejections():
    passages = [
        {"id": "original1", "text": "text1"},
        {"id": "original2", "text": "text2"},
    ]
    output = {
        "decisions": [
            {"evidence_id": "E1", "applicable": True, "reason": "clothing"},
            {"evidence_id": "E0", "applicable": False, "reason": "wrong period"},
        ]
    }
    generate = Mock(return_value=json.dumps(output))
    result = select_applicable("request", passages, generate)
    assert result["passages"] == [passages[1]]
    assert "expected" not in json.loads(generate.call_args.args[0])


@pytest.mark.parametrize("ids", [["E0"], ["E0", "E0"], ["E0", "E2"]])
def test_missing_duplicate_and_foreign_applicability_fail_closed(ids):
    generate = Mock(
        return_value=json.dumps(
            {
                "decisions": [
                    {
                        "evidence_id": identifier,
                        "applicable": True,
                        "reason": "clothing",
                    }
                    for identifier in ids
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="each evidence ID"):
        select_applicable(
            "request", [{"id": "a", "text": "a"}, {"id": "b", "text": "b"}], generate
        )


def test_empty_evidence_bypasses_model():
    fail = Mock(side_effect=AssertionError("unexpected generation"))
    assert select_applicable("request", [], fail)["passages"] == []
