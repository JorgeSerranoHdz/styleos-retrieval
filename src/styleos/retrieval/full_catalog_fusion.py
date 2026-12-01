"""Full-catalog Development ranking over published dual-modality matrices.

This bridge deliberately has no encoder dependency.  Product vectors must first
be produced by the resumable generation stage; this module verifies those final
artifacts and materializes only Development rankings.  Held-out Test queries are
intentionally not accepted here until a Development winner has been frozen.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from styleos.canonical import canonical_content_bytes
from styleos.embeddings.config import EmbeddingJobConfig
from styleos.embeddings.contracts import validate_embedding_batch

_ALPHA_UNITS = tuple(range(21))
_FLOAT_SIZE = 4
_RRF_CONSTANT = 60


class FullCatalogFusionError(ValueError):
    """Raised when full-catalog ranking evidence is incomplete or inconsistent."""


@dataclass(frozen=True, slots=True)
class ProductMatrices:
    """Verified, aligned product matrices from one completed generation job."""

    canonical_ids: tuple[str, ...]
    text: NDArray[np.float32]
    image: NDArray[np.float32]
    generation_signature: str


def load_completed_product_matrices(
    output_dir: Path, *, job_config: EmbeddingJobConfig
) -> ProductMatrices:
    """Load final product matrices only when their manifest and checksums agree."""

    manifest_path = output_dir / "embedding-manifest.json"
    if not manifest_path.is_file():
        raise FullCatalogFusionError("product embedding manifest is missing")
    manifest = _read_object(manifest_path)
    if manifest.get("status") not in {"complete", "test_complete"}:
        raise FullCatalogFusionError("product embedding manifest is not complete")
    if manifest.get("job_config_checksum") != job_config.content_checksum:
        raise FullCatalogFusionError("product matrices belong to a different job")
    if manifest.get("input_checksum") != job_config.expected_input_checksum:
        raise FullCatalogFusionError("product matrix input contract differs")
    if manifest.get("metadata_variant") != "compact_core":
        raise FullCatalogFusionError("product matrices do not use compact_core")
    if manifest.get("visual_token_budget") != 256:
        raise FullCatalogFusionError("product matrices do not use 256 visual tokens")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping) or runtime.get("visual_token_budget") != "256":
        raise FullCatalogFusionError("product matrix runtime did not enforce 256 tokens")
    row_count = manifest.get("row_count")
    dimension = manifest.get("dimension")
    signature = manifest.get("run_signature")
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(row_count, int)
        or row_count < 1
        or row_count != job_config.expected_count
        or dimension != 2048
        or not isinstance(signature, str)
        or not isinstance(artifacts, Mapping)
    ):
        raise FullCatalogFusionError("product embedding manifest is malformed")
    required = ("textual-products.f32.npy", "visual-products.f32.npy", "product-ids.json")
    for name in required:
        checksum = artifacts.get(name)
        path = output_dir / name
        if not isinstance(checksum, str) or not path.is_file() or _checksum_file(path) != checksum:
            raise FullCatalogFusionError("product embedding artifact checksum differs")
    identifiers = _read_object(output_dir / "product-ids.json").get("canonical_ids")
    if not isinstance(identifiers, list) or not all(isinstance(item, str) for item in identifiers):
        raise FullCatalogFusionError("product IDs are malformed")
    canonical_ids = tuple(identifiers)
    if len(canonical_ids) != row_count or len(set(canonical_ids)) != row_count:
        raise FullCatalogFusionError("product ID count or uniqueness is invalid")
    text = np.load(output_dir / "textual-products.f32.npy", mmap_mode="r")
    image = np.load(output_dir / "visual-products.f32.npy", mmap_mode="r")
    for matrix in (text, image):
        if matrix.shape != (row_count, dimension) or matrix.dtype != np.dtype("float32"):
            raise FullCatalogFusionError("product matrix shape or dtype is invalid")
        if not bool(np.isfinite(matrix).all()):
            raise FullCatalogFusionError("product matrix contains non-finite values")
        norms = np.linalg.vector_norm(matrix, axis=1)
        if not bool(np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4)):
            raise FullCatalogFusionError("product matrix rows are not L2-normalized")
    return ProductMatrices(canonical_ids, text, image, signature)


def evaluate_development_fusion(
    *,
    matrices: ProductMatrices,
    query_ids: Sequence[str],
    query_vectors: Sequence[Sequence[float]],
    top_k: int = 10,
) -> dict[str, object]:
    """Rank the 42 fixed conditions for exactly sixteen Development queries."""

    if len(query_ids) != 16 or len(set(query_ids)) != 16:
        raise FullCatalogFusionError("Development requires exactly sixteen unique queries")
    if top_k != 10 or len(matrices.canonical_ids) < top_k:
        raise FullCatalogFusionError("Development ranking depth requires ten products")
    queries = np.asarray(validate_embedding_batch(query_vectors, len(query_ids)), dtype=np.float32)
    rankings: list[dict[str, object]] = []
    for query_id, query in zip(query_ids, queries, strict=True):
        image_scores = np.asarray(matrices.image @ query, dtype=np.float64)
        text_scores = np.asarray(matrices.text @ query, dtype=np.float64)
        image_z = _z_score(image_scores, "image")
        text_z = _z_score(text_scores, "text")
        image_ranks = _one_based_ranks(image_scores, matrices.canonical_ids)
        text_ranks = _one_based_ranks(text_scores, matrices.canonical_ids)
        per_query: dict[str, list[str]] = {}
        for units in _ALPHA_UNITS:
            alpha = units / 20
            suffix = f"{units:02d}"
            conditions = (
                (f"z-score-alpha-{suffix}", "z_score_weighted", alpha * image_z + (1 - alpha) * text_z),
                (f"rrf-alpha-{suffix}", "weighted_rrf", alpha / (_RRF_CONSTANT + image_ranks) + (1 - alpha) / (_RRF_CONSTANT + text_ranks)),
            )
            for condition_id, method, scores in conditions:
                ordered = _stable_order(scores, matrices.canonical_ids)[:top_k]
                ids = [matrices.canonical_ids[position] for position in ordered]
                per_query[condition_id] = ids
                rankings.append({
                    "query_id": query_id,
                    "condition_id": condition_id,
                    "method": method,
                    "alpha": alpha,
                    "canonical_ids": ids,
                })
        if per_query["z-score-alpha-00"] != per_query["rrf-alpha-00"]:
            raise FullCatalogFusionError("text-only endpoints differ")
        if per_query["z-score-alpha-20"] != per_query["rrf-alpha-20"]:
            raise FullCatalogFusionError("image-only endpoints differ")
    return {
        "schema_version": "1",
        "artifact_kind": "full_catalog_development_fusion_rankings",
        "generation_signature": matrices.generation_signature,
        "product_count": len(matrices.canonical_ids),
        "development_query_count": len(query_ids),
        "condition_count": 42,
        "distinct_condition_count": 40,
        "alpha_semantics": "image_weight",
        "top_k": top_k,
        "rrf_constant": _RRF_CONSTANT,
        "rankings": rankings,
    }


def write_development_rankings(*, output_dir: Path, rankings: Mapping[str, object]) -> Path:
    """Atomically publish Development-only ranking evidence."""

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "development-rankings.json"
    temporary = destination.with_suffix(".json.incomplete")
    temporary.write_text(json.dumps(rankings, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(destination)
    return destination


def write_development_ranking_bundle(
    *,
    output_dir: Path,
    rankings: Mapping[str, object],
    product_job_config_checksum: str,
    query_config_checksum: str,
    query_generation_signature: str,
) -> tuple[Path, Path]:
    """Publish Development rankings with explicit product/query lineage."""

    rankings_path = write_development_rankings(output_dir=output_dir, rankings=rankings)
    manifest = {
        "schema_version": "1",
        "artifact_kind": "full_catalog_development_fusion_bundle",
        "product_job_config_checksum": product_job_config_checksum,
        "product_generation_signature": rankings.get("generation_signature"),
        "query_config_checksum": query_config_checksum,
        "query_generation_signature": query_generation_signature,
        "development_query_count": rankings.get("development_query_count"),
        "product_count": rankings.get("product_count"),
        "condition_count": rankings.get("condition_count"),
        "distinct_condition_count": rankings.get("distinct_condition_count"),
        "top_k": rankings.get("top_k"),
        "artifacts": {
            "development-rankings.json": _checksum_file(rankings_path),
        },
    }
    manifest_path = output_dir / "development-ranking-manifest.json"
    temporary = manifest_path.with_suffix(".json.incomplete")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(manifest_path)
    return rankings_path, manifest_path


def build_development_pool_inventory(
    *, rankings: Mapping[str, object], human_ceiling: int = 800
) -> dict[str, object]:
    """Measure the blinded Development judgment workload before annotation.

    The Test rankings must remain unseen while selecting a Development winner.  Its
    maximum possible pool is nevertheless known: three distinct systems, ten
    products per ranking and twelve queries.  This lets the human-workload gate be
    decided conservatively without contaminating the held-out split.
    """

    if human_ceiling < 1:
        raise FullCatalogFusionError("human ceiling must be positive")
    expected_queries = rankings.get("development_query_count")
    expected_conditions = rankings.get("condition_count")
    top_k = rankings.get("top_k")
    raw_rankings = rankings.get("rankings")
    if (
        not isinstance(expected_queries, int)
        or expected_queries != 16
        or not isinstance(expected_conditions, int)
        or expected_conditions != 42
        or not isinstance(top_k, int)
        or top_k != 10
        or not isinstance(raw_rankings, list)
        or len(raw_rankings) != expected_queries * expected_conditions
    ):
        raise FullCatalogFusionError("Development rankings do not match the frozen pool contract")

    pairs: set[tuple[str, str]] = set()
    query_ids: set[str] = set()
    condition_pairs: set[tuple[str, str]] = set()
    per_query_pairs: dict[str, set[str]] = {}
    for row in raw_rankings:
        if not isinstance(row, Mapping):
            raise FullCatalogFusionError("Development ranking row is malformed")
        query_id = row.get("query_id")
        condition_id = row.get("condition_id")
        canonical_ids = row.get("canonical_ids")
        if (
            not isinstance(query_id, str)
            or not query_id
            or not isinstance(condition_id, str)
            or not condition_id
            or not isinstance(canonical_ids, list)
            or len(canonical_ids) != top_k
            or not all(isinstance(item, str) and item for item in canonical_ids)
            or len(set(canonical_ids)) != top_k
        ):
            raise FullCatalogFusionError("Development ranking row is malformed")
        condition_pair = (query_id, condition_id)
        if condition_pair in condition_pairs:
            raise FullCatalogFusionError("Development rankings duplicate a query/condition")
        condition_pairs.add(condition_pair)
        query_ids.add(query_id)
        per_query_pairs.setdefault(query_id, set()).update(canonical_ids)
        pairs.update((query_id, canonical_id) for canonical_id in canonical_ids)
    if len(query_ids) != expected_queries:
        raise FullCatalogFusionError("Development rankings do not cover sixteen queries")

    maximum_held_out_test_pairs = 12 * 3 * top_k
    return {
        "schema_version": "1",
        "artifact_kind": "full_catalog_development_pool_inventory",
        "development_query_count": len(query_ids),
        "development_condition_count": expected_conditions,
        "top_k": top_k,
        "ranked_pair_occurrences": len(raw_rankings) * top_k,
        "development_unique_pairs": len(pairs),
        "per_query_unique_pairs": {
            query_id: len(per_query_pairs[query_id]) for query_id in sorted(per_query_pairs)
        },
        "maximum_held_out_test_pairs": maximum_held_out_test_pairs,
        "maximum_total_new_pairs_before_reuse": len(pairs) + maximum_held_out_test_pairs,
        "human_ceiling": human_ceiling,
        "within_human_ceiling": len(pairs) + maximum_held_out_test_pairs <= human_ceiling,
    }


def write_development_pool_inventory(
    *, output_dir: Path, inventory: Mapping[str, object], rankings_path: Path
) -> Path:
    """Publish the workload-gate evidence with the exact ranking checksum."""

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(inventory)
    payload["development_rankings_checksum"] = _checksum_file(rankings_path)
    destination = output_dir / "development-pool-inventory.json"
    temporary = destination.with_suffix(".json.incomplete")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(destination)
    return destination


def prepare_development_annotation_bundle(
    *,
    rankings: Mapping[str, object],
    rankings_path: Path,
    query_text_by_id: Mapping[str, str],
    query_config_checksum: str,
    catalog_path: Path,
    image_dir: Path,
    output_dir: Path,
    presentation_seed: str,
) -> dict[str, object]:
    """Publish a deterministic, origin-blind human-annotation bundle.

    The output contains no method, alpha, rank, score or metadata.  It only binds
    each permitted query-product pair to its product image and preserves the input
    lineage separately in a manifest for later scoring.
    """

    inventory = build_development_pool_inventory(rankings=rankings)
    raw_rankings = rankings.get("rankings")
    if not isinstance(raw_rankings, list):
        raise FullCatalogFusionError("Development rankings are malformed")
    expected_query_ids: set[str] = set()
    for ranking in raw_rankings:
        if not isinstance(ranking, Mapping):
            raise FullCatalogFusionError("Development rankings are malformed")
        query_id = ranking.get("query_id")
        if not isinstance(query_id, str) or not query_id:
            raise FullCatalogFusionError("Development rankings are malformed")
        expected_query_ids.add(cast(str, query_id))
    if set(query_text_by_id) != expected_query_ids or any(
        not isinstance(text, str) or not text.strip() for text in query_text_by_id.values()
    ):
        raise FullCatalogFusionError("annotation query texts do not match Development rankings")
    if not query_config_checksum.startswith("sha256:") or len(query_config_checksum) != 71:
        raise FullCatalogFusionError("annotation query config checksum is malformed")
    if not presentation_seed:
        raise FullCatalogFusionError("annotation presentation seed is required")

    article_by_id = _catalog_articles(catalog_path)
    pooled_ids: dict[str, set[str]] = {query_id: set() for query_id in expected_query_ids}
    for ranking in raw_rankings:
        if not isinstance(ranking, Mapping):
            raise FullCatalogFusionError("Development rankings are malformed")
        query_id = ranking.get("query_id")
        canonical_ids = ranking.get("canonical_ids")
        if not isinstance(query_id, str) or not isinstance(canonical_ids, list):
            raise FullCatalogFusionError("Development rankings are malformed")
        pooled_ids[query_id].update(canonical_ids)

    rows: list[dict[str, object]] = []
    for raw_query_id in sorted(expected_query_ids):
        query_id = cast(str, raw_query_id)
        presentation_keys = {
            canonical_id: _presentation_key(
                presentation_seed, cast(str, raw_query_id), canonical_id
            )
            for canonical_id in pooled_ids[query_id]
        }
        for canonical_id in sorted(pooled_ids[query_id], key=presentation_keys.__getitem__):
            article_id = article_by_id.get(canonical_id)
            if article_id is None:
                raise FullCatalogFusionError("pooled product is absent from the catalog")
            image_path = image_dir / f"{article_id}.jpg"
            if not image_path.is_file():
                raise FullCatalogFusionError("pooled product image is missing")
            rows.append(
                {
                    "query_id": query_id,
                    "query_text": query_text_by_id[query_id],
                    "canonical_id": canonical_id,
                    "image_path": os.path.relpath(image_path, output_dir),
                }
            )
    if len(rows) != inventory["development_unique_pairs"]:
        raise FullCatalogFusionError("annotation pool differs from measured Development union")

    pool_checksum = _content_checksum(rows)
    pool = {
        "schema_version": "1",
        "artifact_kind": "full_catalog_development_blinded_pool",
        "pool_checksum": pool_checksum,
        "pair_count": len(rows),
        "rows": rows,
    }
    _write_json(output_dir / "judgment-pool.json", pool)
    _write_jsonl(
        output_dir / "judgments-template.jsonl",
        [
            {
                "judgment_id": None,
                "query_id": row["query_id"],
                "canonical_id": row["canonical_id"],
                "query_fit": None,
                "cannot_judge": False,
                "reviewer_id": None,
                "created_at": None,
                "supersedes": None,
                "confidence": None,
                "comment": None,
            }
            for row in rows
        ],
    )
    from styleos.retrieval.fusion_evaluation import write_blinded_annotation_html

    write_blinded_annotation_html(
        output_dir / "annotation.html",
        pool,
        storage_namespace="styleos-full-catalog-development",
        export_filename="full-catalog-development-judgments.jsonl",
    )
    manifest = {
        "schema_version": "1",
        "artifact_kind": "full_catalog_development_annotation_bundle",
        "status": "awaiting_human_judgments",
        "pair_count": len(rows),
        "pool_checksum": pool_checksum,
        "presentation_seed": presentation_seed,
        "query_config_checksum": query_config_checksum,
        "development_rankings_checksum": _checksum_file(rankings_path),
        "human_ceiling": inventory["human_ceiling"],
        "maximum_total_new_pairs_before_reuse": inventory[
            "maximum_total_new_pairs_before_reuse"
        ],
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def _z_score(values: NDArray[np.float64], label: str) -> NDArray[np.float64]:
    deviation = float(values.std())
    if deviation <= 1e-8:
        raise FullCatalogFusionError(f"{label} score distribution has near-zero variance")
    return (values - float(values.mean())) / deviation


def _one_based_ranks(scores: NDArray[np.float64], ids: Sequence[str]) -> NDArray[np.int64]:
    ranks = np.empty(len(ids), dtype=np.int64)
    ranks[_stable_order(scores, ids)] = np.arange(1, len(ids) + 1, dtype=np.int64)
    return ranks


def _stable_order(scores: NDArray[np.float64], ids: Sequence[str]) -> NDArray[np.intp]:
    if len(scores) != len(ids) or not bool(np.isfinite(scores).all()):
        raise FullCatalogFusionError("ranking scores are malformed")
    return np.lexsort((np.asarray(ids, dtype=str), -scores))


def _read_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise FullCatalogFusionError(f"{path.name} must contain a JSON object")
    return value


def _catalog_articles(catalog_path: Path) -> dict[str, str]:
    if not catalog_path.is_file():
        raise FullCatalogFusionError("catalog is missing")
    articles: dict[str, str] = {}
    for line in catalog_path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, Mapping):
            raise FullCatalogFusionError("catalog row is malformed")
        canonical_id = raw.get("canonical_id")
        article_id = raw.get("article_id")
        if (
            not isinstance(canonical_id, str)
            or not canonical_id
            or not isinstance(article_id, str)
            or not article_id
            or canonical_id in articles
        ):
            raise FullCatalogFusionError("catalog identity is malformed")
        articles[canonical_id] = article_id
    return articles


def _presentation_key(seed: str, query_id: str, canonical_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{query_id}\0{canonical_id}".encode()).hexdigest()


def _content_checksum(value: object) -> str:
    return "sha256:" + hashlib.sha256(canonical_content_bytes(value)).hexdigest()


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


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


def _checksum_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"
