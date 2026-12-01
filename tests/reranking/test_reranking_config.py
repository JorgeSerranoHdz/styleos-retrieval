"""Frozen local reranker contract tests."""

from __future__ import annotations

from pathlib import Path

from styleos.reranking.config import (
    load_reranker_config,
    load_reranking_experiment_config,
)


def test_frozen_reranker_configs_define_the_bounded_three_way_comparison() -> None:
    root = Path(__file__).resolve().parents[2]
    reranker = load_reranker_config(
        root / "configs/model-setup/qwen3-vl-reranker-2b-r1.json"
    )
    experiment = load_reranking_experiment_config(
        root / "configs/evaluation/hm-menswear-reranker-development-r1.json"
    )

    assert reranker.model_id == "Qwen/Qwen3-VL-Reranker-2B"
    assert reranker.visual_token_budget == 256
    assert reranker.batch_size == 1
    assert reranker.smoke_pair_count == 8
    assert [(row.text_depth, row.image_depth) for row in experiment.candidate_conditions] == [
        (100, 0),
        (50, 50),
        (0, 100),
    ]
    assert experiment.human_ceiling == 400


def test_frozen_reranker_rubric_revision_preserves_the_approved_runtime() -> None:
    root = Path(__file__).resolve().parents[2]
    reranker = load_reranker_config(
        root / "configs/model-setup/qwen3-vl-reranker-2b-r2-cultural-rubric.json"
    )

    assert reranker.revision == "r2"
    assert reranker.model_revision == "c0dd8f4ba6ccf559b764ef7b8cc088d954e5c9fe"
    assert reranker.visual_token_budget == 256
    assert "contradicts" in reranker.instruction
