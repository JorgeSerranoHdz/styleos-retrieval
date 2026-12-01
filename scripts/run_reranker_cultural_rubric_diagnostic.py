"""Run a fixed-rubric cultural reranker diagnostic without query expansion."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np

SYSTEM_ID = "reranker_rubric_text_50_image_50"


class RubricDiagnosticError(ValueError):
    """Raised when the bounded rubric diagnostic loses reproducible lineage."""


def _checksum(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _string(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise RubricDiagnosticError(f"{key} is required")
    return value


def _contract(path: Path, root: Path) -> tuple[Mapping[str, object], dict[str, Path]]:
    from styleos.configuration import load_frozen_config
    from styleos.embeddings.config import load_embedding_job_config, load_encoder_config
    from styleos.reranking.config import load_reranker_config

    config = load_frozen_config(path)
    if (
        config.config_id != "hm-menswear-reranker-cultural-rubric-diagnostic-r1"
        or config.state != "frozen"
    ):
        raise RubricDiagnosticError("rubric diagnostic contract is not frozen r1")
    payload = config.payload
    source = load_frozen_config(root / _string(payload, "source_test_config_path"))
    if source.content_checksum != payload.get("source_test_config_checksum"):
        raise RubricDiagnosticError("source cultural probe lineage differs")
    source_pool = root / _string(payload, "source_pool_path")
    if not source_pool.is_file() or _checksum(source_pool) != payload.get(
        "source_pool_checksum"
    ):
        raise RubricDiagnosticError("source human pool lineage differs")
    job_path = root / _string(payload, "product_job_config_path")
    if load_embedding_job_config(job_path).content_checksum != payload.get(
        "product_job_config_checksum"
    ):
        raise RubricDiagnosticError("product job lineage differs")
    encoder_path = root / _string(payload, "encoder_config_path")
    if load_encoder_config(encoder_path).content_checksum != payload.get(
        "encoder_config_checksum"
    ):
        raise RubricDiagnosticError("encoder lineage differs")
    reranker_path = root / _string(payload, "reranker_config_path")
    if load_reranker_config(reranker_path).content_checksum != payload.get(
        "reranker_config_checksum"
    ):
        raise RubricDiagnosticError("reranker lineage differs")
    if (
        payload.get("text_candidate_count") != 50
        or payload.get("image_candidate_count") != 50
        or payload.get("top_k") != 10
    ):
        raise RubricDiagnosticError("diagnostic limits differ")
    queries = payload.get("queries")
    if not isinstance(queries, list) or len(queries) != 2:
        raise RubricDiagnosticError("diagnostic requires two queries")
    rows = tuple(
        cast(Mapping[str, object], row) for row in queries if isinstance(row, Mapping)
    )
    if len(rows) != 2 or [row.get("query_id") for row in rows] != [
        "diagnostic-dark-rave-raw",
        "test-first-date-confident",
    ]:
        raise RubricDiagnosticError("diagnostic query identities differ")
    if any(not _string(row, "text") for row in rows):
        raise RubricDiagnosticError("diagnostic query text differs")
    return payload, {
        "output": root / _string(payload, "output_dir"),
        "job": job_path,
        "encoder": encoder_path,
        "reranker": reranker_path,
        "source_pool": source_pool,
    }


def _queries(contract: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return tuple(
        cast(Mapping[str, object], row)
        for row in cast(list[object], contract["queries"])
    )


def _stable_order(scores: np.ndarray, identifiers: np.ndarray) -> np.ndarray:
    return np.lexsort((identifiers, -scores))


def _load_inputs(root: Path, paths: Mapping[str, Path]):
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.embeddings.generation import load_embedding_inputs
    from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices

    job = load_embedding_job_config(paths["job"])
    matrices = load_completed_product_matrices(
        job.resolve_paths(root)["output_dir"], job_config=job
    )
    inputs = load_embedding_inputs(
        eligible_set_path=job.resolve_paths(root)["eligible_set_path"],
        metadata_documents_path=job.resolve_paths(root)["metadata_documents_path"],
        image_outcomes_path=job.resolve_paths(root)["image_outcomes_path"],
        image_dir=job.resolve_paths(root)["image_dir"],
    )
    if (
        tuple(record.canonical_id for record in inputs.records)
        != matrices.canonical_ids
    ):
        raise RubricDiagnosticError("catalog inputs and matrices differ")
    return matrices, inputs


def _query_artifacts(
    output: Path, contract: Mapping[str, object]
) -> tuple[tuple[str, ...], np.ndarray]:
    manifest_path, ids_path, vectors_path = (
        output / "query-manifest.json",
        output / "query-ids.json",
        output / "query-vectors.f32.npy",
    )
    if not all(path.is_file() for path in (manifest_path, ids_path, vectors_path)):
        raise RubricDiagnosticError("diagnostic query vectors are incomplete")
    manifest, ids = (
        json.loads(manifest_path.read_text(encoding="utf-8")),
        json.loads(ids_path.read_text(encoding="utf-8")),
    )
    vectors = np.load(vectors_path)
    expected = tuple(_string(row, "query_id") for row in _queries(contract))
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("status") != "complete"
        or manifest.get("test_config_checksum") != contract.get("content_checksum")
        or not isinstance(ids, Mapping)
        or ids.get("query_ids") != list(expected)
        or vectors.shape != (2, 2048)
        or vectors.dtype != np.dtype("float32")
        or not bool(np.isfinite(vectors).all())
    ):
        raise RubricDiagnosticError("diagnostic query vector lineage differs")
    return expected, vectors


def _preflight(
    contract: Mapping[str, object], paths: Mapping[str, Path], root: Path
) -> dict[str, object]:
    matrices, _ = _load_inputs(root, paths)
    return {
        "status": "ready",
        "qwen_loaded": False,
        "query_count": 2,
        "product_count": len(matrices.canonical_ids),
        "reranker_pair_upper_bound": 200,
        "system": SYSTEM_ID,
    }


def _generate_queries(
    contract: Mapping[str, object], paths: Mapping[str, Path], root: Path
) -> dict[str, object]:
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.config import load_encoder_config
    from styleos.embeddings.contracts import validate_embedding_batch

    rows = _queries(contract)
    adapter = Qwen3VLEmbeddingAdapter(
        load_encoder_config(paths["encoder"]),
        batch_size=1,
        project_root=root,
        visual_token_budget=256,
    )
    vectors = np.asarray(
        validate_embedding_batch(
            adapter.encode_queries(tuple(_string(row, "text") for row in rows)), 2
        ),
        dtype=np.float32,
    )
    paths["output"].mkdir(parents=True, exist_ok=True)
    np.save(paths["output"] / "query-vectors.f32.npy", vectors)
    (paths["output"] / "query-ids.json").write_text(
        json.dumps({"query_ids": [_string(row, "query_id") for row in rows]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (paths["output"] / "query-manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "query_count": 2,
                "dimension": 2048,
                "test_config_checksum": contract.get("content_checksum"),
                "encoder_config_checksum": contract.get("encoder_config_checksum"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "status": "complete",
        "qwen_loaded": True,
        "query_count": 2,
        "output_dir": str(paths["output"]),
    }


def _rank(
    contract: Mapping[str, object], paths: Mapping[str, Path], root: Path
) -> dict[str, object]:
    from styleos.reranking.adapters import Qwen3VLRerankerAdapter
    from styleos.reranking.config import load_reranker_config
    from styleos.reranking.contracts import RerankerProduct

    query_ids, vectors = _query_artifacts(paths["output"], contract)
    texts = {
        _string(row, "query_id"): _string(row, "text") for row in _queries(contract)
    }
    matrices, inputs = _load_inputs(root, paths)
    products = {
        record.canonical_id: RerankerProduct(
            record.canonical_id, record.document, record.image_path
        )
        for record in inputs.records
    }
    adapter = Qwen3VLRerankerAdapter(
        load_reranker_config(paths["reranker"]), project_root=root
    )
    identifiers = np.asarray(matrices.canonical_ids, dtype=str)
    rankings: list[dict[str, object]] = []
    for query_id, vector in zip(query_ids, vectors, strict=True):
        text_order = _stable_order(
            np.asarray(matrices.text @ vector, dtype=np.float64), identifiers
        )
        image_order = _stable_order(
            np.asarray(matrices.image @ vector, dtype=np.float64), identifiers
        )
        candidates = tuple(
            dict.fromkeys(
                [
                    *[matrices.canonical_ids[int(index)] for index in text_order[:50]],
                    *[matrices.canonical_ids[int(index)] for index in image_order[:50]],
                ]
            )
        )
        scores = adapter.score_pairs(
            texts[query_id], [products[item] for item in candidates]
        )
        order = _stable_order(
            np.asarray(scores, dtype=np.float64), np.asarray(candidates, dtype=str)
        )
        rankings.append(
            {
                "query_id": query_id,
                "system": SYSTEM_ID,
                "canonical_ids": [candidates[int(index)] for index in order[:10]],
                "candidate_count": len(candidates),
                "text_source_count": 50,
                "image_source_count": 50,
            }
        )
    artifact = {
        "artifact_kind": "reranker_cultural_rubric_diagnostic_rankings",
        "artifact_mode": "official_diagnostic",
        "diagnostic_config_checksum": contract.get("content_checksum"),
        "system": SYSTEM_ID,
        "rankings": rankings,
        "runtime": adapter.describe_runtime(),
    }
    destination = paths["output"] / "rankings.json"
    destination.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "status": "complete",
        "qwen_loaded": True,
        "ranking_path": str(destination),
        "ranking_count": len(rankings),
    }


def _prepare_annotation(
    contract: Mapping[str, object], paths: Mapping[str, Path], root: Path
) -> dict[str, object]:
    from styleos.retrieval.fusion_evaluation import write_blinded_annotation_html

    artifact = json.loads(
        (paths["output"] / "rankings.json").read_text(encoding="utf-8")
    )
    rankings = artifact.get("rankings") if isinstance(artifact, Mapping) else None
    if (
        not isinstance(rankings, list)
        or len(rankings) != 2
        or artifact.get("system") != SYSTEM_ID
    ):
        raise RubricDiagnosticError("rubric rankings are malformed")
    source = json.loads(paths["source_pool"].read_text(encoding="utf-8"))
    prior = source.get("rows") if isinstance(source, Mapping) else None
    if not isinstance(prior, list):
        raise RubricDiagnosticError("source pool is malformed")
    prior_pairs = {
        (row.get("query_id"), row.get("canonical_id"))
        for row in prior
        if isinstance(row, Mapping)
    }
    rows = _queries(contract)
    texts = {_string(row, "query_id"): _string(row, "text") for row in rows}
    reusable = {
        _string(row, "query_id"): row.get("reuse_prior_judgments") is True
        for row in rows
    }
    _, inputs = _load_inputs(root, paths)
    image_by_id = {record.canonical_id: record.image_path for record in inputs.records}
    visible: list[dict[str, str]] = []
    for ranking in rankings:
        query_id, ids = ranking.get("query_id"), ranking.get("canonical_ids")
        if not isinstance(query_id, str) or not isinstance(ids, list):
            raise RubricDiagnosticError("rubric ranking row is malformed")
        for canonical_id in ids:
            if not isinstance(canonical_id, str) or (
                reusable[query_id] and (query_id, canonical_id) in prior_pairs
            ):
                continue
            image = image_by_id.get(canonical_id)
            if image is None:
                raise RubricDiagnosticError("diagnostic image is missing")
            visible.append(
                {
                    "query_id": query_id,
                    "query_text": texts[query_id],
                    "canonical_id": canonical_id,
                    "image_path": os.path.relpath(image, paths["output"]),
                }
            )
    if len({(row["query_id"], row["canonical_id"]) for row in visible}) != len(visible):
        raise RubricDiagnosticError("new diagnostic pairs are duplicated")
    pool = {
        "artifact_kind": "reranker_cultural_rubric_new_pairs",
        "pair_count": len(visible),
        "rows": visible,
    }
    pool["pool_checksum"] = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                visible, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            ).encode()
        ).hexdigest()
    )
    paths["output"].mkdir(parents=True, exist_ok=True)
    (paths["output"] / "new-judgment-pool.json").write_text(
        json.dumps(pool, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if not visible:
        return {
            "status": "complete_with_no_new_judgments",
            "qwen_loaded": False,
            "pair_count": 0,
        }
    annotation = paths["output"] / "annotation.html"
    write_blinded_annotation_html(
        annotation,
        pool,
        storage_namespace="styleos-reranker-cultural-rubric-diagnostic-r1",
        export_filename="reranker-cultural-rubric-diagnostic-new-judgments.jsonl",
    )
    return {
        "status": "awaiting_human_judgments",
        "qwen_loaded": False,
        "pair_count": len(visible),
        "annotation": str(annotation),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("preflight", "generate-queries", "rank", "prepare-annotation"),
    )
    parser.add_argument("--diagnostic-config", type=Path, required=True)
    args = parser.parse_args()
    contract, paths = _contract(args.diagnostic_config, root)
    handlers = {
        "preflight": _preflight,
        "generate-queries": _generate_queries,
        "rank": _rank,
        "prepare-annotation": _prepare_annotation,
    }
    print(json.dumps(handlers[args.command](contract, paths, root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
