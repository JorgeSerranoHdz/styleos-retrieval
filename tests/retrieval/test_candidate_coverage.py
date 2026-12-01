"""Check candidate membership, stable ranks and guard against invalid vectors."""

import numpy as np
import pytest

from styleos.retrieval.candidate_coverage import rank_candidates


def test_union_preserves_global_ranks_and_colorways():
    text = np.asarray([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    result = rank_candidates(
        identifiers=("shirt:blue", "shirt:white", "trousers:black"),
        query=np.asarray([1, 0], dtype=np.float32),
        text=text, image=text[::-1], limit=2,
    )
    assert [r["canonical_id"] for r in result] == [
        "shirt:blue", "trousers:black", "shirt:white"
    ]
    assert result[0]["image_rank"] == 3
    assert result[0]["in_image_candidates"] is False
    assert result[1]["in_text_candidates"] is False
    assert result[2]["in_text_candidates"] is True
    assert result[2]["in_image_candidates"] is True


def test_ties_are_deterministic_by_id():
    matrix = np.asarray([[1, 0], [1, 0]], dtype=np.float32)
    result = rank_candidates(identifiers=("b", "a"), query=matrix[0],
                             text=matrix, image=matrix, limit=1)
    assert [r["canonical_id"] for r in result] == ["a"]


@pytest.mark.parametrize("bad", [np.asarray([2, 0]), np.asarray([np.nan, 0])])
def test_invalid_vectors_fail_before_ranking(bad):
    matrix = np.asarray([[1, 0]], dtype=np.float32)
    with pytest.raises(ValueError):
        rank_candidates(identifiers=("a",), query=bad, text=matrix, image=matrix, limit=1)
