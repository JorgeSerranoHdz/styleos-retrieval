"""Reproducible candidate pooling, reranking and blind-review publication."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np

from styleos.canonical import canonical_content_bytes
from styleos.embeddings.config import load_embedding_job_config
from styleos.embeddings.development_queries import (
    load_completed_development_queries,
    load_development_query_config,
)
from styleos.embeddings.generation import load_embedding_inputs
from styleos.reranking.config import (
    CandidateCondition,
    RerankingExperimentConfig,
    load_reranker_config,
)
from styleos.reranking.contracts import (
    RerankerAdapter,
    RerankerProduct,
    validate_reranker_scores,
)
from styleos.retrieval.full_catalog_fusion import (
    ProductMatrices,
    load_completed_product_matrices,
)


class RerankingPipelineError(ValueError):
    """Raised when reranking would publish data with incomplete lineage."""


def preflight_reranking_experiment(
    *, config: RerankingExperimentConfig, root: Path
) -> dict[str, object]:
    """Validate all no-model inputs and report the exact remaining human gate."""

    paths = config.resolve_paths(root)
    job = load_embedding_job_config(paths["product_job_config_path"])
    queries_config = load_development_query_config(paths["development_query_config_path"])
    reranker_config = load_reranker_config(paths["reranker_config_path"])
    _validate_config_lineage(config, job_checksum=job.content_checksum, query_checksum=queries_config.content_checksum, reranker_checksum=reranker_config.content_checksum)
    products = load_completed_product_matrices(
        job.resolve_paths(root)["output_dir"], job_config=job
    )
    queries = load_completed_development_queries(
        config=queries_config,
        output_dir=queries_config.resolve_paths(root)["output_dir"],
    )
    inputs = load_embedding_inputs(
        eligible_set_path=job.resolve_paths(root)["eligible_set_path"],
        metadata_documents_path=job.resolve_paths(root)["metadata_documents_path"],
        image_outcomes_path=job.resolve_paths(root)["image_outcomes_path"],
        image_dir=job.resolve_paths(root)["image_dir"],
    )
    if inputs.content_checksum != job.expected_input_checksum:
        raise RerankingPipelineError("reranker product inputs differ from accepted embedding inputs")
    if tuple(record.canonical_id for record in inputs.records) != products.canonical_ids:
        raise RerankingPipelineError("reranker input order differs from product matrices")
    expected_query_ids = tuple(item.query_id for item in queries_config.queries)
    if queries.query_ids != expected_query_ids or len(queries.query_ids) != 16:
        raise RerankingPipelineError("reranker Development query order differs from the frozen contract")
    checkpoint = reranker_config.checkpoint_path(root)
    return {
        "status": "ready_for_checkpoint_setup" if not (checkpoint / "config.json").is_file() else "ready_for_smoke",
        "qwen_loaded": False,
        "product_count": len(products.canonical_ids),
        "development_query_count": len(queries.query_ids),
        "candidate_conditions": [
            {
                "condition_id": item.condition_id,
                "text_depth": item.text_depth,
                "image_depth": item.image_depth,
            }
            for item in config.candidate_conditions
        ],
        "maximum_ranked_occurrences": len(queries.query_ids)
        * len(config.candidate_conditions)
        * config.top_k,
        "human_ceiling": config.human_ceiling,
        "checkpoint_present": (checkpoint / "config.json").is_file(),
        "checkpoint_path": str(checkpoint),
        "output_dir": str(paths["output_dir"]),
        "test_policy": "The prior held-out Test is spent and is not accepted by this experiment.",
    }


def build_candidate_bundle(
    *,
    matrices: ProductMatrices,
    query_ids: Sequence[str],
    query_texts: Mapping[str, str],
    query_vectors: Sequence[Sequence[float]],
    conditions: Sequence[CandidateCondition],
    product_generation_signature: str,
    query_generation_signature: str,
) -> dict[str, object]:
    """Create at-most-100 candidate sets from independent text/image retrieval.

    A candidate appearing in both sources consumes one slot.  The comparison is
    intentionally about source caps, not a hidden score-fusion alpha.
    """

    if len(query_ids) != 16 or len(set(query_ids)) != 16 or set(query_ids) != set(query_texts):
        raise RerankingPipelineError("candidate generation requires exactly sixteen frozen queries")
    query_matrix = np.asarray(query_vectors, dtype=np.float32)
    if query_matrix.shape != (16, 2048) or not bool(np.isfinite(query_matrix).all()):
        raise RerankingPipelineError("query vectors are malformed")
    if len(matrices.canonical_ids) < 100:
        raise RerankingPipelineError("catalog is too small for the candidate contract")
    ids = np.asarray(matrices.canonical_ids, dtype=str)
    index_by_id = {canonical_id: index for index, canonical_id in enumerate(ids)}
    rows: list[dict[str, object]] = []
    for query_id, vector in zip(query_ids, query_matrix, strict=True):
        text_order = _stable_order(np.asarray(matrices.text @ vector, dtype=np.float64), ids)
        image_order = _stable_order(np.asarray(matrices.image @ vector, dtype=np.float64), ids)
        text_ranks = _ranks(text_order)
        image_ranks = _ranks(image_order)
        for condition in conditions:
            selected = set(ids[text_order[: condition.text_depth]]) | set(
                ids[image_order[: condition.image_depth]]
            )
            if not selected or len(selected) > 100:
                raise RerankingPipelineError("candidate cap produced an invalid candidate set")
            candidate_ids = sorted(selected)
            candidates = [
                {
                    "canonical_id": canonical_id,
                    "text_rank": _optional_rank(
                        text_ranks, canonical_id, condition.text_depth, index_by_id
                    ),
                    "image_rank": _optional_rank(
                        image_ranks, canonical_id, condition.image_depth, index_by_id
                    ),
                }
                for canonical_id in candidate_ids
            ]
            rows.append(
                {
                    "query_id": query_id,
                    "condition_id": condition.condition_id,
                    "candidate_count": len(candidates),
                    "candidates": candidates,
                }
            )
    return {
        "schema_version": "1",
        "artifact_kind": "reranker_development_candidate_bundle",
        "product_generation_signature": product_generation_signature,
        "query_generation_signature": query_generation_signature,
        "query_count": len(query_ids),
        "condition_count": len(conditions),
        "candidate_budget": 100,
        "conditions": [
            {
                "condition_id": item.condition_id,
                "text_depth": item.text_depth,
                "image_depth": item.image_depth,
            }
            for item in conditions
        ],
        "rows": rows,
    }


def run_reranking(
    *,
    candidates: Mapping[str, object],
    query_texts: Mapping[str, str],
    products: Mapping[str, RerankerProduct],
    adapter: RerankerAdapter,
    top_k: int,
    experiment_config_checksum: str,
    reranker_config_checksum: str,
) -> dict[str, object]:
    """Score fixed candidates and create rankings without expanding their scope."""

    rows = _validate_candidate_bundle(candidates, query_texts=query_texts)
    if top_k != 10:
        raise RerankingPipelineError("reranking top-k must remain ten")
    rankings: list[dict[str, object]] = []
    for row in rows:
        query_id = cast(str, row["query_id"])
        condition_id = cast(str, row["condition_id"])
        raw_candidates = cast(list[Mapping[str, object]], row["candidates"])
        selected: list[RerankerProduct] = []
        for raw_candidate in raw_candidates:
            canonical_id = raw_candidate.get("canonical_id")
            if not isinstance(canonical_id, str) or canonical_id not in products:
                raise RerankingPipelineError("reranker candidate is absent from product inputs")
            selected.append(products[canonical_id])
        scores = validate_reranker_scores(
            adapter.score_pairs(query_texts[query_id], selected), expected_count=len(selected)
        )
        candidate_ids = np.asarray([product.canonical_id for product in selected], dtype=str)
        order = _stable_order(np.asarray(scores, dtype=np.float64), candidate_ids)
        ranked = [candidate_ids[index] for index in order[:top_k]]
        rankings.append(
            {
                "query_id": query_id,
                "condition_id": condition_id,
                "canonical_ids": ranked,
                "scores": [float(scores[index]) for index in order[:top_k]],
            }
        )
    runtime = adapter.describe_runtime()
    fake = runtime.get("adapter") == "deterministic_fake_reranker"
    return {
        "schema_version": "1",
        "artifact_kind": "reranker_development_rankings",
        "artifact_mode": "test" if fake else "official",
        "experiment_config_checksum": experiment_config_checksum,
        "reranker_config_checksum": reranker_config_checksum,
        "candidate_bundle_checksum": _content_checksum(candidates),
        "runtime": dict(sorted(runtime.items())),
        "query_count": 16,
        "condition_count": 3,
        "top_k": top_k,
        "rankings": rankings,
    }


def write_reranking_artifact(*, output_dir: Path, artifact: Mapping[str, object]) -> Path:
    """Atomically publish either a test artifact or an official reranking output."""

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "reranker-rankings.json"
    _write_json(destination, artifact)
    return destination


def prepare_reranking_annotation_bundle(
    *,
    rankings: Mapping[str, object],
    rankings_path: Path,
    query_texts: Mapping[str, str],
    products: Mapping[str, RerankerProduct],
    output_dir: Path,
    presentation_seed: str,
    human_ceiling: int,
) -> dict[str, object]:
    """Publish the origin-blind top-10 union only for an official model run."""

    if rankings.get("artifact_mode") != "official":
        raise RerankingPipelineError("fake reranker output cannot enter human evaluation")
    raw = rankings.get("rankings")
    if not isinstance(raw, list) or len(raw) != 48 or not presentation_seed:
        raise RerankingPipelineError("reranking rankings do not match the Development contract")
    pool: dict[str, set[str]] = {query_id: set() for query_id in query_texts}
    for row in raw:
        if not isinstance(row, Mapping):
            raise RerankingPipelineError("reranking row is malformed")
        query_id = row.get("query_id")
        ids = row.get("canonical_ids")
        if (
            not isinstance(query_id, str)
            or query_id not in pool
            or not isinstance(ids, list)
            or len(ids) != 10
            or len(set(ids)) != 10
            or not all(isinstance(item, str) and item in products for item in ids)
        ):
            raise RerankingPipelineError("reranking row is malformed")
        pool[query_id].update(ids)
    visible: list[dict[str, object]] = []
    for query_id in sorted(pool):
        for canonical_id in sorted(
            pool[query_id],
            key=lambda item: hashlib.sha256(
                f"{presentation_seed}\0{query_id}\0{item}".encode()
            ).hexdigest(),
        ):
            product = products[canonical_id]
            visible.append(
                {
                    "query_id": query_id,
                    "query_text": query_texts[query_id],
                    "canonical_id": canonical_id,
                    "image_path": os.path.relpath(product.image_path, output_dir),
                }
            )
    if len(visible) > human_ceiling:
        raise RerankingPipelineError("reranking pool exceeds its human-review ceiling")
    pool_artifact = {
        "schema_version": "1",
        "artifact_kind": "reranker_development_blinded_pool",
        "pool_checksum": _content_checksum(visible),
        "pair_count": len(visible),
        "rows": visible,
    }
    _write_json(output_dir / "judgment-pool.json", pool_artifact)
    from styleos.retrieval.fusion_evaluation import write_blinded_annotation_html

    write_blinded_annotation_html(
        output_dir / "annotation.html",
        pool_artifact,
        storage_namespace="styleos-reranker-development-r1",
        export_filename="reranker-development-judgments.jsonl",
    )
    manifest = {
        "schema_version": "1",
        "artifact_kind": "reranker_development_annotation_bundle",
        "status": "awaiting_human_judgments",
        "pair_count": len(visible),
        "pool_checksum": pool_artifact["pool_checksum"],
        "human_ceiling": human_ceiling,
        "rankings_checksum": _checksum_file(rankings_path),
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def resolve_reranking_inputs(
    *, config: RerankingExperimentConfig, root: Path
) -> tuple[
    ProductMatrices,
    dict[str, str],
    tuple[tuple[float, ...], ...],
    str,
    dict[str, RerankerProduct],
]:
    """Load only accepted catalog/query artifacts in their common canonical order."""

    paths = config.resolve_paths(root)
    job = load_embedding_job_config(paths["product_job_config_path"])
    query_config = load_development_query_config(paths["development_query_config_path"])
    _validate_config_lineage(config, job_checksum=job.content_checksum, query_checksum=query_config.content_checksum, reranker_checksum=config.reranker_config_checksum)
    matrices = load_completed_product_matrices(job.resolve_paths(root)["output_dir"], job_config=job)
    queries = load_completed_development_queries(
        config=query_config, output_dir=query_config.resolve_paths(root)["output_dir"]
    )
    inputs = load_embedding_inputs(
        eligible_set_path=job.resolve_paths(root)["eligible_set_path"],
        metadata_documents_path=job.resolve_paths(root)["metadata_documents_path"],
        image_outcomes_path=job.resolve_paths(root)["image_outcomes_path"],
        image_dir=job.resolve_paths(root)["image_dir"],
    )
    if inputs.content_checksum != job.expected_input_checksum or tuple(
        record.canonical_id for record in inputs.records
    ) != matrices.canonical_ids:
        raise RerankingPipelineError("accepted product records do not align with reranking matrices")
    query_texts = {query.query_id: query.text for query in query_config.queries}
    if tuple(query_texts) != queries.query_ids:
        raise RerankingPipelineError("reranking query texts do not align with vectors")
    products = {
        record.canonical_id: RerankerProduct(
            canonical_id=record.canonical_id,
            document=record.document,
            image_path=record.image_path,
        )
        for record in inputs.records
    }
    return matrices, query_texts, queries.vectors, queries.generation_signature, products


def _validate_config_lineage(
    config: RerankingExperimentConfig,
    *,
    job_checksum: str,
    query_checksum: str,
    reranker_checksum: str,
) -> None:
    if job_checksum != config.product_job_config_checksum:
        raise RerankingPipelineError("product job config checksum differs")
    if query_checksum != config.development_query_config_checksum:
        raise RerankingPipelineError("Development query config checksum differs")
    if reranker_checksum != config.reranker_config_checksum:
        raise RerankingPipelineError("reranker config checksum differs")


def _validate_candidate_bundle(
    candidates: Mapping[str, object], *, query_texts: Mapping[str, str]
) -> list[Mapping[str, object]]:
    rows = candidates.get("rows")
    if (
        candidates.get("artifact_kind") != "reranker_development_candidate_bundle"
        or candidates.get("query_count") != 16
        or candidates.get("condition_count") != 3
        or candidates.get("candidate_budget") != 100
        or not isinstance(rows, list)
        or len(rows) != 48
    ):
        raise RerankingPipelineError("candidate bundle does not match the frozen Development contract")
    expected = {(query_id, condition) for query_id in query_texts for condition in ("text-100-image-0", "text-50-image-50", "text-0-image-100")}
    observed: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise RerankingPipelineError("candidate row is malformed")
        query_id = row.get("query_id")
        condition_id = row.get("condition_id")
        raw_candidates = row.get("candidates")
        candidate_count = row.get("candidate_count")
        if (
            not isinstance(query_id, str)
            or not isinstance(condition_id, str)
            or not isinstance(candidate_count, int)
            or not isinstance(raw_candidates, list)
            or not 1 <= candidate_count <= 100
            or len(raw_candidates) != candidate_count
        ):
            raise RerankingPipelineError("candidate row is malformed")
        key = (query_id, condition_id)
        if key in observed:
            raise RerankingPipelineError("candidate bundle repeats a query condition")
        observed.add(key)
    if observed != expected:
        raise RerankingPipelineError("candidate bundle query conditions differ")
    return cast(list[Mapping[str, object]], rows)


def _stable_order(scores: np.ndarray, ids: np.ndarray) -> np.ndarray:
    if scores.shape != ids.shape or not bool(np.isfinite(scores).all()):
        raise RerankingPipelineError("ranking scores are malformed")
    return np.lexsort((ids, -scores))


def _ranks(order: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int64)
    return ranks


def _optional_rank(
    ranks: np.ndarray, canonical_id: str, depth: int, index_by_id: Mapping[str, int]
) -> int | None:
    position = index_by_id.get(canonical_id)
    if position is None:
        raise RerankingPipelineError("candidate identity is absent from the catalog")
    rank = int(ranks[position])
    return rank if rank <= depth else None


def _content_checksum(value: object) -> str:
    return "sha256:" + hashlib.sha256(canonical_content_bytes(value)).hexdigest()


def _checksum_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)
