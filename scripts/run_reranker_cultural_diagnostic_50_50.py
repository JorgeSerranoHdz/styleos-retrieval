"""Run the two-query 50/50 candidate-coverage diagnostic after a spent Test."""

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


class DiagnosticError(ValueError):
    """Raised when the bounded cultural diagnostic loses its lineage."""


SYSTEM_ID = "reranker_text_50_image_50"


def _checksum(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _string(value: Mapping[str, object], key: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result:
        raise DiagnosticError(f"{key} is required")
    return result


def _contract(path: Path, root: Path) -> tuple[Mapping[str, object], dict[str, Path]]:
    from styleos.configuration import load_frozen_config
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.reranking.config import load_reranker_config

    config = load_frozen_config(path)
    if (
        config.config_id != "hm-menswear-reranker-cultural-diagnostic-50-50-r1"
        or config.state != "frozen"
    ):
        raise DiagnosticError("diagnostic contract is not frozen r1")
    payload = config.payload
    source_config = load_frozen_config(root / _string(payload, "source_test_config_path"))
    if source_config.content_checksum != payload.get("source_test_config_checksum"):
        raise DiagnosticError("source cultural probe lineage differs")
    for path_key, checksum_key in (
        ("source_query_manifest_path", "source_query_manifest_checksum"),
        ("source_pool_path", "source_pool_checksum"),
    ):
        source = root / _string(payload, path_key)
        if not source.is_file() or _checksum(source) != payload.get(checksum_key):
            raise DiagnosticError(f"{path_key} lineage differs")
    job_path = root / _string(payload, "product_job_config_path")
    job = load_embedding_job_config(job_path)
    if job.content_checksum != payload.get("product_job_config_checksum"):
        raise DiagnosticError("product job lineage differs")
    reranker_path = root / _string(payload, "reranker_config_path")
    reranker = load_reranker_config(reranker_path)
    if reranker.content_checksum != payload.get("reranker_config_checksum"):
        raise DiagnosticError("reranker lineage differs")
    query_ids = payload.get("query_ids")
    if query_ids != ["test-dark-rave", "test-first-date-confident"]:
        raise DiagnosticError("diagnostic queries differ")
    if payload.get("text_candidate_count") != 50 or payload.get("image_candidate_count") != 50:
        raise DiagnosticError("candidate coverage differs")
    if payload.get("top_k") != 10:
        raise DiagnosticError("ranking depth differs")
    return payload, {
        "output": root / _string(payload, "output_dir"),
        "job": job_path,
        "reranker": reranker_path,
        "query_manifest": root / _string(payload, "source_query_manifest_path"),
        "source_pool": root / _string(payload, "source_pool_path"),
    }


def _query_vectors(
    *, root: Path, paths: Mapping[str, Path], query_ids: tuple[str, ...]
) -> tuple[np.ndarray, dict[str, str]]:
    source_dir = paths["query_manifest"].parent
    manifest = json.loads(paths["query_manifest"].read_text(encoding="utf-8"))
    identifiers = json.loads((source_dir / "query-ids.json").read_text(encoding="utf-8"))
    vectors = np.load(source_dir / "query-vectors.f32.npy")
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("status") != "complete"
        or manifest.get("query_count") != 5
        or not isinstance(identifiers, Mapping)
    ):
        raise DiagnosticError("source query artifacts are malformed")
    ordered_ids = identifiers.get("query_ids")
    if (
        not isinstance(ordered_ids, list)
        or len(ordered_ids) != 5
        or vectors.shape != (5, 2048)
        or vectors.dtype != np.dtype("float32")
        or not bool(np.isfinite(vectors).all())
    ):
        raise DiagnosticError("source query vectors differ")
    source_config = json.loads(
        (root / "configs/evaluation/hm-menswear-reranker-cultural-heldout-r1.json").read_text(
            encoding="utf-8"
        )
    )
    rows = source_config.get("queries") if isinstance(source_config, Mapping) else None
    texts = {
        row["query_id"]: row["text"]
        for row in rows
        if isinstance(row, Mapping)
        and isinstance(row.get("query_id"), str)
        and isinstance(row.get("text"), str)
    } if isinstance(rows, list) else {}
    index = {item: position for position, item in enumerate(ordered_ids) if isinstance(item, str)}
    if set(query_ids) - set(index) or set(query_ids) - set(texts):
        raise DiagnosticError("diagnostic query text or vector is missing")
    return np.asarray([vectors[index[query_id]] for query_id in query_ids]), {
        query_id: texts[query_id] for query_id in query_ids
    }


def _stable_order(scores: np.ndarray, identifiers: np.ndarray) -> np.ndarray:
    return np.lexsort((identifiers, -scores))


def _inputs(root: Path, paths: Mapping[str, Path]):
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
    if tuple(record.canonical_id for record in inputs.records) != matrices.canonical_ids:
        raise DiagnosticError("catalog records and matrices differ")
    return matrices, inputs


def _preflight(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    query_ids = tuple(cast(list[str], contract["query_ids"]))
    vectors, _ = _query_vectors(root=root, paths=paths, query_ids=query_ids)
    matrices, _ = _inputs(root, paths)
    return {
        "status": "ready",
        "qwen_loaded": False,
        "query_count": len(query_ids),
        "product_count": len(matrices.canonical_ids),
        "query_vector_shape": list(vectors.shape),
        "reranker_pair_upper_bound": len(query_ids) * 100,
        "system": SYSTEM_ID,
    }


def _rank(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.reranking.adapters import Qwen3VLRerankerAdapter
    from styleos.reranking.config import load_reranker_config
    from styleos.reranking.contracts import RerankerProduct

    query_ids = tuple(cast(list[str], contract["query_ids"]))
    vectors, query_texts = _query_vectors(root=root, paths=paths, query_ids=query_ids)
    matrices, inputs = _inputs(root, paths)
    products = {
        record.canonical_id: RerankerProduct(
            record.canonical_id, record.document, record.image_path
        )
        for record in inputs.records
    }
    adapter = Qwen3VLRerankerAdapter(load_reranker_config(paths["reranker"]), project_root=root)
    identifiers = np.asarray(matrices.canonical_ids, dtype=str)
    rows: list[dict[str, object]] = []
    for query_id, vector in zip(query_ids, vectors, strict=True):
        text_order = _stable_order(np.asarray(matrices.text @ vector, dtype=np.float64), identifiers)
        image_order = _stable_order(np.asarray(matrices.image @ vector, dtype=np.float64), identifiers)
        source_ids = [
            *[matrices.canonical_ids[int(index)] for index in text_order[:50]],
            *[matrices.canonical_ids[int(index)] for index in image_order[:50]],
        ]
        candidate_ids = tuple(dict.fromkeys(source_ids))
        if len(candidate_ids) < 50 or len(candidate_ids) > 100:
            raise DiagnosticError("deduplicated 50-50 candidate count is invalid")
        scores = adapter.score_pairs(query_texts[query_id], [products[item] for item in candidate_ids])
        reranked = _stable_order(np.asarray(scores, dtype=np.float64), np.asarray(candidate_ids, dtype=str))
        rows.append(
            {
                "query_id": query_id,
                "system": SYSTEM_ID,
                "canonical_ids": [candidate_ids[int(index)] for index in reranked[:10]],
                "candidate_count": len(candidate_ids),
                "text_source_count": 50,
                "image_source_count": 50,
            }
        )
    output = {
        "artifact_kind": "reranker_cultural_diagnostic_rankings",
        "artifact_mode": "official_diagnostic",
        "diagnostic_config_checksum": contract.get("content_checksum"),
        "system": SYSTEM_ID,
        "rankings": rows,
        "runtime": adapter.describe_runtime(),
    }
    paths["output"].mkdir(parents=True, exist_ok=True)
    destination = paths["output"] / "rankings.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"status": "complete", "qwen_loaded": True, "ranking_path": str(destination), "ranking_count": len(rows)}


def _prepare_annotation(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.retrieval.fusion_evaluation import write_blinded_annotation_html

    ranking = json.loads((paths["output"] / "rankings.json").read_text(encoding="utf-8"))
    rows = ranking.get("rankings") if isinstance(ranking, Mapping) else None
    if not isinstance(rows, list) or len(rows) != 2 or ranking.get("system") != SYSTEM_ID:
        raise DiagnosticError("diagnostic rankings are malformed")
    source_pool = json.loads(paths["source_pool"].read_text(encoding="utf-8"))
    prior_rows = source_pool.get("rows") if isinstance(source_pool, Mapping) else None
    if not isinstance(prior_rows, list):
        raise DiagnosticError("source judgment pool is malformed")
    prior_pairs = {
        (row.get("query_id"), row.get("canonical_id"))
        for row in prior_rows
        if isinstance(row, Mapping)
    }
    _, inputs = _inputs(root, paths)
    image_by_id = {record.canonical_id: record.image_path for record in inputs.records}
    query_ids = tuple(cast(list[str], contract["query_ids"]))
    _, texts = _query_vectors(root=root, paths=paths, query_ids=query_ids)
    visible: list[dict[str, str]] = []
    for row in rows:
        query_id = row.get("query_id") if isinstance(row, Mapping) else None
        canonical_ids = row.get("canonical_ids") if isinstance(row, Mapping) else None
        if not isinstance(query_id, str) or not isinstance(canonical_ids, list):
            raise DiagnosticError("diagnostic ranking row is malformed")
        for canonical_id in canonical_ids:
            if not isinstance(canonical_id, str) or (query_id, canonical_id) in prior_pairs:
                continue
            image = image_by_id.get(canonical_id)
            if image is None:
                raise DiagnosticError("diagnostic image is missing")
            visible.append({"query_id": query_id, "query_text": texts[query_id], "canonical_id": canonical_id, "image_path": os.path.relpath(image, paths["output"])})
    pairs = {(row["query_id"], row["canonical_id"]) for row in visible}
    if len(pairs) != len(visible):
        raise DiagnosticError("diagnostic annotation has duplicate pairs")
    pool = {"artifact_kind": "reranker_cultural_diagnostic_new_pairs", "pair_count": len(visible), "rows": visible}
    pool["pool_checksum"] = "sha256:" + hashlib.sha256(json.dumps(visible, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    paths["output"].mkdir(parents=True, exist_ok=True)
    (paths["output"] / "new-judgment-pool.json").write_text(json.dumps(pool, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if visible:
        annotation = paths["output"] / "annotation.html"
        write_blinded_annotation_html(annotation, pool, storage_namespace="styleos-reranker-cultural-diagnostic-50-50-r1", export_filename="reranker-cultural-diagnostic-50-50-new-judgments.jsonl")
        return {"status": "awaiting_human_judgments", "qwen_loaded": False, "pair_count": len(visible), "annotation": str(annotation)}
    return {"status": "complete_with_no_new_judgments", "qwen_loaded": False, "pair_count": 0}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "rank", "prepare-annotation"))
    parser.add_argument("--diagnostic-config", type=Path, required=True)
    args = parser.parse_args()
    contract, paths = _contract(args.diagnostic_config, root)
    if args.command == "preflight":
        result = _preflight(contract, paths, root)
    elif args.command == "rank":
        result = _rank(contract, paths, root)
    else:
        result = _prepare_annotation(contract, paths, root)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
