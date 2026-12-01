"""No-model tests for candidate caps, fake reranking and blind publication gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from styleos.reranking.config import CandidateCondition
from styleos.reranking.contracts import DeterministicFakeReranker, RerankerProduct
from styleos.reranking.pipeline import (
    RerankingPipelineError,
    build_candidate_bundle,
    prepare_reranking_annotation_bundle,
    run_reranking,
    write_reranking_artifact,
)
from styleos.retrieval.full_catalog_fusion import ProductMatrices


def test_fake_reranking_keeps_candidates_bounded_and_cannot_publish_human_pool(
    tmp_path: Path,
) -> None:
    matrices = _matrices()
    query_ids = tuple(f"query-{index}" for index in range(16))
    query_texts = {query_id: f"query text {query_id}" for query_id in query_ids}
    vectors = np.zeros((16, 2048), dtype=np.float32)
    vectors[:, 0] = 1.0
    bundle = build_candidate_bundle(
        matrices=matrices,
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=vectors.tolist(),
        conditions=(
            CandidateCondition("text-100-image-0", 100, 0),
            CandidateCondition("text-50-image-50", 50, 50),
            CandidateCondition("text-0-image-100", 0, 100),
        ),
        product_generation_signature="sha256:" + "a" * 64,
        query_generation_signature="sha256:" + "b" * 64,
    )
    rows = bundle["rows"]
    assert isinstance(rows, list)
    assert len(rows) == 48
    assert all(isinstance(row, dict) and row["candidate_count"] <= 100 for row in rows)
    products = _products(tmp_path, matrices.canonical_ids)
    artifact = run_reranking(
        candidates=bundle,
        query_texts=query_texts,
        products=products,
        adapter=DeterministicFakeReranker(),
        top_k=10,
        experiment_config_checksum="sha256:" + "c" * 64,
        reranker_config_checksum="sha256:" + "d" * 64,
    )
    assert artifact["artifact_mode"] == "test"
    rankings_path = write_reranking_artifact(output_dir=tmp_path / "output", artifact=artifact)
    with pytest.raises(RerankingPipelineError, match="fake reranker"):
        prepare_reranking_annotation_bundle(
            rankings=artifact,
            rankings_path=rankings_path,
            query_texts=query_texts,
            products=products,
            output_dir=tmp_path / "annotation",
            presentation_seed="seed",
            human_ceiling=400,
        )


def _matrices() -> ProductMatrices:
    ids = tuple(f"hm:{index:010d}" for index in range(100))
    text = np.zeros((100, 2048), dtype=np.float32)
    image = np.zeros((100, 2048), dtype=np.float32)
    text[:, 0] = np.arange(100, 0, -1, dtype=np.float32)
    image[:, 0] = np.arange(1, 101, dtype=np.float32)
    return ProductMatrices(ids, text, image, "sha256:" + "e" * 64)


def _products(tmp_path: Path, ids: tuple[str, ...]) -> dict[str, RerankerProduct]:
    result: dict[str, RerankerProduct] = {}
    for canonical_id in ids:
        image = tmp_path / f"{canonical_id.removeprefix('hm:')}.jpg"
        image.write_bytes(canonical_id.encode())
        result[canonical_id] = RerankerProduct(canonical_id, f"Document {canonical_id}", image)
    return result
