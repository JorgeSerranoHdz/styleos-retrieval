"""Tests for matrix-only query image/text fusion before human evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import cast

import numpy as np
import pytest

from styleos.retrieval.fusion_pilot import (
    FusionPilotConfig,
    FusionPilotError,
    MatrixArtifact,
    alpha_grid,
    evaluate_query_fusion_pilot,
    load_fusion_pilot_inputs,
)


def _config(*, input_dir: str = "input") -> FusionPilotConfig:
    return FusionPilotConfig(
        schema_version="1",
        config_id="fusion-r1",
        state="frozen",
        content_checksum="sha256:0" + "0" * 63,
        revision="r1",
        source_pilot_config_id="text-r1",
        source_pilot_config_checksum="sha256:1" + "1" * 63,
        input_dir=PurePosixPath(input_dir),
        output_dir=PurePosixPath("output"),
        image_matrix_id="image",
        text_matrix_id="text",
        query_matrix_id="queries",
        top_k=10,
        auxiliary_top_k=50,
        rrf_constant=60,
    )


def _artifact(
    *, artifact_id: str, row_ids: tuple[str, ...], values: np.ndarray, modality: str
) -> MatrixArtifact:
    return MatrixArtifact(
        artifact_id=artifact_id,
        row_ids=row_ids,
        values=np.asarray(values, dtype=np.float32),
        dimension=values.shape[1],
        matrix_checksum="sha256:2" + "2" * 63,
        lineage={
            "pilot_config_id": "text-r1",
            "pilot_config_checksum": "sha256:1" + "1" * 63,
            "encoder_config_id": "encoder-r3",
            "encoder_config_checksum": "sha256:3" + "3" * 63,
            "modality": modality,
        },
    )


def test_alpha_grid_is_exact_and_includes_both_endpoints() -> None:
    values = alpha_grid()

    assert len(values) == 21
    assert values[0] == 0.0
    assert values[-1] == 1.0
    assert values[1] == 0.05
    assert values[10] == 0.5


def test_fusion_endpoints_equal_their_respective_single_signal_rankings() -> None:
    product_ids = ("hm:a", "hm:b", "hm:c")
    image = _artifact(
        artifact_id="image",
        row_ids=product_ids,
        values=np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]]),
        modality="product_image",
    )
    text = _artifact(
        artifact_id="text",
        row_ids=product_ids,
        values=np.array([[0.0, 1.0], [0.6, 0.8], [1.0, 0.0]]),
        modality="product_text",
    )
    query_values = np.repeat(np.array([[1.0, 0.0]], dtype=np.float32), 16, axis=0)
    queries = _artifact(
        artifact_id="queries",
        row_ids=tuple(f"q-{index}" for index in range(16)),
        values=query_values,
        modality="query",
    )

    result = evaluate_query_fusion_pilot(
        config=_config(), image=image, text=text, queries=queries
    )
    ranking_rows = result["rankings"]
    assert isinstance(ranking_rows, list)
    rows: dict[str, dict[str, object]] = {}
    for row in cast(list[dict[str, object]], ranking_rows):
        if row["query_id"] == "q-0":
            condition_id = row["condition_id"]
            assert isinstance(condition_id, str)
            rows[condition_id] = row

    assert _top_ids(rows["z-score-alpha-20"]) == ["hm:a", "hm:b", "hm:c"]
    assert _top_ids(rows["rrf-alpha-20"]) == ["hm:a", "hm:b", "hm:c"]
    assert _top_ids(rows["z-score-alpha-00"]) == ["hm:c", "hm:b", "hm:a"]
    assert _top_ids(rows["rrf-alpha-00"]) == ["hm:c", "hm:b", "hm:a"]


def test_fusion_rejects_misaligned_product_rows() -> None:
    image = _artifact(
        artifact_id="image",
        row_ids=("hm:a", "hm:b"),
        values=np.array([[1.0, 0.0], [0.0, 1.0]]),
        modality="product_image",
    )
    text = _artifact(
        artifact_id="text",
        row_ids=("hm:b", "hm:a"),
        values=np.array([[0.0, 1.0], [1.0, 0.0]]),
        modality="product_text",
    )
    queries = _artifact(
        artifact_id="queries",
        row_ids=tuple(f"q-{index}" for index in range(16)),
        values=np.repeat(np.array([[1.0, 0.0]]), 16, axis=0),
        modality="query",
    )

    with pytest.raises(FusionPilotError, match="row order"):
        evaluate_query_fusion_pilot(
            config=_config(), image=image, text=text, queries=queries
        )


def test_matrix_loader_rejects_source_sample_order_mismatch(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    matrices = input_dir / "matrices"
    matrices.mkdir(parents=True)
    (input_dir / "sample.jsonl").write_text(
        '{"canonical_id":"hm:a"}\n{"canonical_id":"hm:b"}\n', encoding="utf-8"
    )
    _write_matrix(matrices, "image", ("hm:a", "hm:b"), "product_image")
    _write_matrix(matrices, "text", ("hm:b", "hm:a"), "product_text")
    _write_matrix(matrices, "queries", tuple(f"q-{index}" for index in range(16)), "query")

    with pytest.raises(FusionPilotError, match="row order"):
        load_fusion_pilot_inputs(config=_config(), root=tmp_path)


def _write_matrix(
    matrices: Path, artifact_id: str, row_ids: tuple[str, ...], modality: str
) -> None:
    values = np.zeros((len(row_ids), 2), dtype="<f4")
    values[:, 0] = 1.0
    payload = matrices / f"{artifact_id}.f32"
    values.tofile(payload)
    checksum = "sha256:" + hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_matrix",
        "artifact_id": artifact_id,
        "row_ids": list(row_ids),
        "row_count": len(row_ids),
        "dimension": 2,
        "dtype": "float32-le",
        "matrix_path": payload.name,
        "matrix_checksum": checksum,
        "lineage": {
            "pilot_config_id": "text-r1",
            "pilot_config_checksum": "sha256:1" + "1" * 63,
            "encoder_config_id": "encoder-r3",
            "encoder_config_checksum": "sha256:3" + "3" * 63,
            "modality": modality,
        },
    }
    (matrices / f"{artifact_id}.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def _top_ids(row: dict[str, object]) -> list[str]:
    values = row["top_10_canonical_ids"]
    assert isinstance(values, list)
    assert all(isinstance(value, str) for value in values)
    return values[:3]
