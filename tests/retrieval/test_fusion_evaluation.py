"""Tests for blind pooled evaluation of query-only fusion conditions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from styleos.retrieval.fusion_evaluation import (
    FusionEvaluationError,
    _dcg,
    _load_judgment_history,
    _paired_interval,
    _select_condition,
    load_fusion_evaluation_config,
    write_fusion_annotation_html,
)


def test_frozen_evaluation_contract_loads_with_exact_human_bound() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_fusion_evaluation_config(
        root / "configs/evaluation/hm-menswear-query-fusion-evaluation-r1.json"
    )

    assert config.state == "frozen"
    assert config.condition_count == 42
    assert config.expected_pool_pairs == 162
    assert config.expected_reused_pairs == 80
    assert config.expected_supplemental_pairs == 82


def test_annotation_page_contains_only_blind_supplemental_evidence(
    tmp_path: Path,
) -> None:
    pool = {
        "pool_checksum": "sha256:test",
        "rows": [
            {
                "query_id": "judged-summer",
                "query_text": "Ropa ligera para una cena de verano.",
                "canonical_id": "hm:1234567890",
                "image_path": "../../../raw/hm/1234567890.jpg",
            }
        ],
    }
    target = tmp_path / "annotation.html"
    write_fusion_annotation_html(target, pool)
    page = target.read_text(encoding="utf-8")

    assert "Ropa ligera para una cena de verano." in page
    assert "fusion-pilot-judgments.jsonl" in page
    assert "Método, alfa, ranking y scores permanecen ocultos" in page
    assert "z-score-alpha" not in page
    assert "weighted_rrf" not in page
    assert "product_text" not in page
    assert "join('\\n')+'\\n'" in page


def test_judgment_history_preserves_valid_correction_chain(tmp_path: Path) -> None:
    pair = ("query-1", "hm:123")
    rows = [
        _judgment("first", pair, grade=1),
        _judgment("second", pair, grade=3, supersedes="first"),
    ]
    path = tmp_path / "judgments.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    history, latest = _load_judgment_history(
        path, expected_pairs={pair}, require_complete=True
    )

    assert len(history) == 2
    assert latest[pair]["judgment_id"] == "second"
    assert latest[pair]["query_fit"] == 3


def test_judgment_history_rejects_broken_correction_chain(tmp_path: Path) -> None:
    pair = ("query-1", "hm:123")
    rows = [
        _judgment("first", pair, grade=1),
        _judgment("second", pair, grade=3, supersedes="unknown"),
    ]
    path = tmp_path / "judgments.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    with pytest.raises(FusionEvaluationError, match="chain"):
        _load_judgment_history(path, expected_pairs={pair}, require_complete=True)


def test_shared_ideal_dcg_rewards_correct_order_without_system_specific_ideal() -> None:
    shared_ideal = _dcg([3, 2, 1])
    strong = _dcg([3, 2, 1]) / shared_ideal
    weak = _dcg([1, 2, 3]) / shared_ideal

    assert strong == 1.0
    assert weak < strong


def test_selection_prefers_local_stability_inside_practical_tie() -> None:
    metadata = {
        "stable-05": ("stable", 0.05),
        "stable-10": ("stable", 0.10),
        "stable-15": ("stable", 0.15),
        "spike-05": ("spike", 0.05),
        "spike-10": ("spike", 0.10),
        "spike-15": ("spike", 0.15),
    }
    scores = {
        "stable-05": 0.899,
        "stable-10": 0.899,
        "stable-15": 0.898,
        "spike-05": 0.900,
        "spike-10": 0.880,
        "spike-15": 0.880,
    }

    selected = _select_condition(scores=scores, metadata=metadata, margin=0.005)

    assert selected == "stable-05"


def test_paired_interval_uses_query_level_resamples() -> None:
    deltas = np.asarray([0.1, 0.2, -0.1, 0.0], dtype=np.float64)
    indices = np.asarray([[0, 1, 2, 3], [0, 0, 1, 1]], dtype=np.int64)

    interval = _paired_interval(deltas, indices)

    assert interval["mean_delta"] == pytest.approx(0.05)
    assert interval["ci_low"] <= interval["ci_high"]


def _judgment(
    judgment_id: str,
    pair: tuple[str, str],
    *,
    grade: int,
    supersedes: str | None = None,
) -> dict[str, object]:
    return {
        "judgment_id": judgment_id,
        "query_id": pair[0],
        "canonical_id": pair[1],
        "query_fit": grade,
        "cannot_judge": False,
        "reviewer_id": "tester",
        "created_at": "2026-08-30T12:00:00+00:00",
        "supersedes": supersedes,
    }
