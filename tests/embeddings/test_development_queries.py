"""Checks for Development-only query reuse, resumability and publication."""

from __future__ import annotations

import hashlib
import json
import sys
from array import array
from pathlib import Path

from styleos.configuration import config_checksum
from styleos.embeddings.contracts import DeterministicFakeEncoder
from styleos.embeddings.development_queries import (
    development_query_status,
    generate_development_queries,
    load_completed_development_queries,
    load_development_query_config,
    pending_generated_query_ids,
    preflight_development_queries,
)

_ENCODER_CHECKSUM = "sha256:" + "a" * 64
_PILOT_CHECKSUM = "sha256:" + "b" * 64


def test_development_queries_reuse_eight_rows_and_resume_generated_rows(tmp_path: Path) -> None:
    config_path, expected_reused = _write_contract(tmp_path)
    config = load_development_query_config(config_path)
    output_dir = config.resolve_paths(tmp_path)["output_dir"]

    preflight = preflight_development_queries(config=config, root=tmp_path)
    assert preflight["qwen_loaded"] is False
    assert preflight["reused_query_count"] == 8
    assert preflight["generated_query_count"] == 8

    partial = generate_development_queries(
        config=config,
        encoder=DeterministicFakeEncoder(),
        root=tmp_path,
        output_dir=output_dir,
        stop_after_generated=2,
    )
    assert partial.status == "incomplete"
    assert partial.completed_generated_queries == 2
    assert len(pending_generated_query_ids(config=config, output_dir=output_dir)) == 6

    completed = generate_development_queries(
        config=config,
        encoder=DeterministicFakeEncoder(),
        root=tmp_path,
        output_dir=output_dir,
    )
    assert completed.status == "complete"
    vectors = load_completed_development_queries(config=config, output_dir=output_dir)
    assert vectors.query_ids[:8] == tuple(expected_reused)
    assert all(
        abs(actual - expected) < 1e-7
        for actual_vector, expected_vector in zip(
            vectors.vectors[:8], expected_reused.values(), strict=True
        )
        for actual, expected in zip(actual_vector, expected_vector, strict=True)
    )
    assert len(vectors.query_ids) == 16
    assert development_query_status(output_dir)["status"] == "complete"


def _write_contract(tmp_path: Path) -> tuple[Path, dict[str, tuple[float, ...]]]:
    source_ids = tuple(f"structural-{index}" for index in range(8)) + tuple(
        f"judged-{index}" for index in range(8)
    )
    source_texts = {query_id: f"source query {index}" for index, query_id in enumerate(source_ids)}
    source_vectors = DeterministicFakeEncoder().encode_queries(tuple(source_texts.values()))
    matrix_path = tmp_path / "source" / "queries.f32"
    matrix_path.parent.mkdir(parents=True)
    _write_vectors(matrix_path, source_vectors)

    pilot_payload: dict[str, object] = {
        "schema_version": "1",
        "config_id": "source-pilot-r1",
        "state": "frozen",
        "queries": [
            {"query_id": query_id, "text": source_texts[query_id]} for query_id in source_ids
        ],
    }
    pilot_payload["content_checksum"] = config_checksum(pilot_payload)
    pilot_path = tmp_path / "configs" / "source-pilot.json"
    _write_json(pilot_path, pilot_payload)

    source_manifest = {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_matrix",
        "artifact_id": "queries",
        "row_count": 16,
        "dimension": 2048,
        "dtype": "float32-le",
        "matrix_path": "queries.f32",
        "matrix_checksum": _checksum(matrix_path),
        "row_ids": list(source_ids),
        "lineage": {
            "pilot_config_checksum": pilot_payload["content_checksum"],
            "encoder_config_id": "fake-encoder",
            "encoder_config_checksum": _ENCODER_CHECKSUM,
        },
    }
    source_manifest_path = matrix_path.with_name("queries.json")
    _write_json(source_manifest_path, source_manifest)

    reused_ids = source_ids[8:]
    queries = [
        {"query_id": query_id, "text": source_texts[query_id], "source": "reuse"}
        for query_id in reused_ids
    ] + [
        {
            "query_id": f"dev-{index}",
            "text": f"new Development query {index}",
            "source": "generate",
        }
        for index in range(8)
    ]
    payload: dict[str, object] = {
        "schema_version": "1",
        "config_id": "development-queries-r1",
        "state": "frozen",
        "revision": "r1",
        "encoder_config_id": "fake-encoder",
        "encoder_config_checksum": _ENCODER_CHECKSUM,
        "source_pilot_config_path": "configs/source-pilot.json",
        "source_pilot_config_checksum": pilot_payload["content_checksum"],
        "source_matrix_manifest_path": "source/queries.json",
        "source_matrix_manifest_checksum": _checksum(source_manifest_path),
        "output_dir": "output",
        "queries": queries,
    }
    payload["content_checksum"] = config_checksum(payload)
    config_path = tmp_path / "configs" / "development-queries.json"
    _write_json(config_path, payload)
    expected_reused = dict(zip(reused_ids, source_vectors[8:], strict=True))
    return config_path, expected_reused


def _write_vectors(path: Path, vectors: tuple[tuple[float, ...], ...]) -> None:
    values = array("f", (value for vector in vectors for value in vector))
    if sys.byteorder != "little":
        values.byteswap()
    with path.open("wb") as output:
        values.tofile(output)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _checksum(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
