"""Tests for safe judgment reuse in catalog-corrected resolution pilots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from styleos.embeddings.resolution_correction import (
    ResolutionPilotCorrectionError,
    _load_judgment_history,
)


def _judgment(
    judgment_id: str,
    *,
    query_fit: int | None = 3,
    cannot_judge: bool = False,
    supersedes: str | None = None,
) -> dict[str, object]:
    return {
        "judgment_id": judgment_id,
        "query_id": "query-1",
        "canonical_id": "hm:0000000001",
        "query_fit": query_fit,
        "cannot_judge": cannot_judge,
        "reviewer_id": "test-reviewer",
        "created_at": "2026-08-28T00:00:00Z",
        "supersedes": supersedes,
    }


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_judgment_history_preserves_valid_append_only_correction(
    tmp_path: Path,
) -> None:
    path = tmp_path / "judgments.jsonl"
    _write(
        path,
        [
            _judgment("first", query_fit=2),
            _judgment("second", query_fit=3, supersedes="first"),
        ],
    )

    history, latest = _load_judgment_history(
        path, expected_pairs={("query-1", "hm:0000000001")}
    )

    assert len(history) == 2
    assert latest[("query-1", "hm:0000000001")].judgment_id == "second"


def test_judgment_history_rejects_broken_correction_chain(tmp_path: Path) -> None:
    path = tmp_path / "judgments.jsonl"
    _write(
        path,
        [
            _judgment("first", query_fit=2),
            _judgment("second", query_fit=3, supersedes="unknown"),
        ],
    )

    with pytest.raises(ResolutionPilotCorrectionError, match="chain is broken"):
        _load_judgment_history(path, expected_pairs={("query-1", "hm:0000000001")})
