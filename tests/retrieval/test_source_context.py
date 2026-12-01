"""Publication metadata comes from explicit source text, not clothing dates."""

from unittest.mock import Mock

import pytest

from styleos.retrieval.evidence_queries import compile_queries
from styleos.retrieval.source_context import publication_date


def test_dateline_is_distinct_from_clothing_era():
    text = "A style icon in the 1980s now wears a cardigan.\nBy A Writer\n Published: September 17, 2006\n"
    result = publication_date(text)
    assert result["published"] == "2006-09-17"
    assert result["date_evidence"] == "Published: September 17, 2006"
    assert publication_date("A style icon in the 1980s")["published"] is None


def test_ambiguous_datelines_do_not_select_favorable_year():
    assert (
        publication_date("Published: 2006-09-17\nPublished: 2020-01-01")["published"]
        is None
    )
    assert (
        publication_date("No dateline", "2019-07-01T12:00:00Z")["published"]
        == "2019-07-01"
    )


def test_document_context_cannot_attach_to_unrelated_source():
    fail = Mock(side_effect=AssertionError("unexpected model"))
    with pytest.raises(ValueError, match="another source"):
        compile_queries(
            "request",
            [{"id": "p", "text": "a jacket", "url": "https://example.com"}],
            fail,
            documents=[{"url": "https://other.example", "ending": "context"}],
        )
