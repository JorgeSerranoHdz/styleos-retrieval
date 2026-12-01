"""Deterministic, blinded visual-resolution retrieval quality pilot."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from array import array
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from styleos.canonical import canonical_content_bytes
from styleos.embeddings.config import ResolutionQualityPilotConfig
from styleos.embeddings.contracts import EncoderAdapter, validate_embedding_batch

_FLOAT_SIZE = 4


class ResolutionPilotError(RuntimeError):
    """Raised when the pilot cannot remain complete, comparable and blinded."""


class ResolutionPilotPoolLimitExceeded(ResolutionPilotError):
    """Raised before annotation when the frozen human-load limit is exceeded."""


@dataclass(frozen=True, slots=True)
class ResolutionPilotProduct:
    """One validated product in the common resolution-pilot sample."""

    family: str
    canonical_id: str
    article_id: str
    product_code: str
    product_type_name: str
    product_group_name: str
    document: str
    document_checksum: str
    image_path: Path
    image_checksum: str


@dataclass(frozen=True, slots=True)
class ResolutionPilotJudgment:
    """One blinded human Query Fit judgment."""

    judgment_id: str
    query_id: str
    canonical_id: str
    query_fit: int | None
    cannot_judge: bool
    reviewer_id: str
    created_at: str
    supersedes: str | None

    def __post_init__(self) -> None:
        if (
            not self.judgment_id
            or not self.query_id
            or not self.canonical_id
            or not self.reviewer_id.strip()
            or not self.created_at
        ):
            raise ResolutionPilotError("judgment identity must be non-empty")
        if self.cannot_judge:
            if self.query_fit is not None:
                raise ResolutionPilotError("cannot_judge cannot include a grade")
        elif self.query_fit not in {0, 1, 2, 3}:
            raise ResolutionPilotError("query_fit must be an integer from 0 to 3")


@dataclass(frozen=True, slots=True)
class MatrixArtifact:
    """Validated float32 matrix with explicit row identity."""

    row_ids: tuple[str, ...]
    vectors: tuple[tuple[float, ...], ...]
    manifest: Mapping[str, object]


def select_resolution_pilot_products(
    *, config: ResolutionQualityPilotConfig, paths: Mapping[str, Path]
) -> tuple[ResolutionPilotProduct, ...]:
    """Select 30 products per family without query, embedding or judgment leakage."""

    eligible_ids = _load_eligible_ids(paths["eligible_set_path"])
    documents = _load_documents(paths["metadata_documents_path"])
    image_checksums = _load_image_checksums(paths["image_outcomes_path"])
    family_by_group = {
        product_group: family for family, product_group in config.product_groups.items()
    }
    candidates: dict[str, dict[str, dict[str, object]]] = {
        family: {} for family in config.product_groups
    }
    for line in paths["catalog_path"].read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ResolutionPilotError("catalog row must be an object")
        canonical_id = raw.get("canonical_id")
        product_group = raw.get("product_group_name")
        if not isinstance(canonical_id, str) or canonical_id not in eligible_ids:
            continue
        if not isinstance(product_group, str) or product_group not in family_by_group:
            continue
        required = {
            key: raw.get(key)
            for key in (
                "article_id",
                "product_code",
                "product_type_name",
                "product_group_name",
            )
        }
        if any(not isinstance(value, str) or not value for value in required.values()):
            raise ResolutionPilotError(
                "eligible pilot candidate lacks catalog identity"
            )
        family = family_by_group[product_group]
        product_code = str(required["product_code"])
        previous = candidates[family].get(product_code)
        if previous is None or _sample_key(
            config.sample_seed, canonical_id
        ) < _sample_key(config.sample_seed, str(previous["canonical_id"])):
            candidates[family][product_code] = {
                "family": family,
                "canonical_id": canonical_id,
                **required,
            }

    selected_rows: list[dict[str, object]] = []
    for family in config.product_groups:
        by_type: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in candidates[family].values():
            by_type[str(row["product_type_name"])].append(row)
        for rows in by_type.values():
            rows.sort(
                key=lambda row: _sample_key(
                    config.sample_seed, str(row["canonical_id"])
                )
            )
        family_rows: list[dict[str, object]] = []
        type_names = sorted(by_type)
        while len(family_rows) < config.products_per_group:
            progressed = False
            for product_type in type_names:
                if by_type[product_type]:
                    family_rows.append(by_type[product_type].pop(0))
                    progressed = True
                    if len(family_rows) == config.products_per_group:
                        break
            if not progressed:
                raise ResolutionPilotError(
                    f"family {family} cannot supply {config.products_per_group} products"
                )
        selected_rows.extend(family_rows)

    products: list[ResolutionPilotProduct] = []
    for row in selected_rows:
        canonical_id = str(row["canonical_id"])
        article_id = str(row["article_id"])
        document_evidence = documents.get(canonical_id)
        image_checksum = image_checksums.get(canonical_id)
        if document_evidence is None or image_checksum is None:
            raise ResolutionPilotError("selected product lacks source evidence")
        image_path = paths["image_dir"] / f"{article_id}.jpg"
        if not image_path.is_file() or _file_checksum(image_path) != image_checksum:
            raise ResolutionPilotError(
                "selected image does not match acquisition evidence"
            )
        document, document_checksum = document_evidence
        products.append(
            ResolutionPilotProduct(
                family=str(row["family"]),
                canonical_id=canonical_id,
                article_id=article_id,
                product_code=str(row["product_code"]),
                product_type_name=str(row["product_type_name"]),
                product_group_name=str(row["product_group_name"]),
                document=document,
                document_checksum=document_checksum,
                image_path=image_path,
                image_checksum=image_checksum,
            )
        )
    expected_count = len(config.product_groups) * config.products_per_group
    if len(products) != expected_count:
        raise ResolutionPilotError("resolution-pilot sample count is invalid")
    _validate_sample_products(config, products)
    return tuple(products)


def write_sample_manifest(
    *,
    config: ResolutionQualityPilotConfig,
    products: Sequence[ResolutionPilotProduct],
    project_root: Path,
    output_path: Path,
) -> dict[str, object]:
    """Publish the exact common sample used by all resolution conditions."""

    expected_count = len(config.product_groups) * config.products_per_group
    if len(products) != expected_count:
        raise ResolutionPilotError("resolution-pilot sample count is invalid")
    _validate_sample_products(config, products)
    rows = _sample_manifest_rows(products=products, project_root=project_root)
    manifest = {
        "schema_version": "1",
        "artifact_kind": "visual_resolution_pilot_sample",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "sample_checksum": resolution_pilot_sample_checksum(
            products=products, project_root=project_root
        ),
        "product_count": len(rows),
        "rows": rows,
    }
    _write_json_atomic(output_path, manifest)
    return manifest


def _sample_manifest_rows(
    *, products: Sequence[ResolutionPilotProduct], project_root: Path
) -> list[dict[str, object]]:
    return [
        {
            "position": position,
            "family": product.family,
            "canonical_id": product.canonical_id,
            "article_id": product.article_id,
            "product_code": product.product_code,
            "product_type_name": product.product_type_name,
            "product_group_name": product.product_group_name,
            "document": product.document,
            "document_checksum": product.document_checksum,
            "image_path": product.image_path.relative_to(project_root).as_posix(),
            "image_checksum": product.image_checksum,
        }
        for position, product in enumerate(products)
    ]


def resolution_pilot_sample_checksum(
    *, products: Sequence[ResolutionPilotProduct], project_root: Path
) -> str:
    """Return the checksum tying every image matrix to one ordered sample."""

    return _content_checksum(
        _sample_manifest_rows(products=products, project_root=project_root)
    )


def load_sample_manifest(
    *, config: ResolutionQualityPilotConfig, project_root: Path, path: Path
) -> tuple[ResolutionPilotProduct, ...]:
    """Load and fully validate a previously published common sample."""

    manifest = _read_object(path)
    if manifest.get("pilot_config_id") != config.config_id:
        raise ResolutionPilotError("sample references a different pilot config")
    if manifest.get("pilot_config_checksum") != config.content_checksum:
        raise ResolutionPilotError("sample references a different pilot checksum")
    raw_rows = manifest.get("rows")
    if not isinstance(raw_rows, list) or manifest.get("product_count") != len(raw_rows):
        raise ResolutionPilotError("sample rows are malformed")
    if manifest.get("sample_checksum") != _content_checksum(raw_rows):
        raise ResolutionPilotError("sample checksum does not match rows")
    products: list[ResolutionPilotProduct] = []
    for position, raw in enumerate(raw_rows):
        if not isinstance(raw, dict) or raw.get("position") != position:
            raise ResolutionPilotError("sample order is malformed")
        try:
            relative_image_path = Path(str(raw["image_path"]))
            if relative_image_path.is_absolute() or ".." in relative_image_path.parts:
                raise ResolutionPilotError("sample image path is unsafe")
            image_path = project_root / relative_image_path
            product = ResolutionPilotProduct(
                family=str(raw["family"]),
                canonical_id=str(raw["canonical_id"]),
                article_id=str(raw["article_id"]),
                product_code=str(raw["product_code"]),
                product_type_name=str(raw["product_type_name"]),
                product_group_name=str(raw["product_group_name"]),
                document=str(raw["document"]),
                document_checksum=str(raw["document_checksum"]),
                image_path=image_path,
                image_checksum=str(raw["image_checksum"]),
            )
        except KeyError as error:
            raise ResolutionPilotError("sample row lacks required evidence") from error
        if _text_checksum(product.document) != product.document_checksum:
            raise ResolutionPilotError("sample metadata checksum mismatch")
        if (
            not image_path.is_file()
            or _file_checksum(image_path) != product.image_checksum
        ):
            raise ResolutionPilotError("sample image checksum mismatch")
        products.append(product)
    expected_count = len(config.product_groups) * config.products_per_group
    if len(products) != expected_count:
        raise ResolutionPilotError("sample product count changed")
    _validate_sample_products(config, products)
    return tuple(products)


def _validate_sample_products(
    config: ResolutionQualityPilotConfig,
    products: Sequence[ResolutionPilotProduct],
) -> None:
    if len({product.product_code for product in products}) != len(products):
        raise ResolutionPilotError("resolution-pilot sample repeats a product_code")
    if len({product.canonical_id for product in products}) != len(products):
        raise ResolutionPilotError("resolution-pilot sample repeats a canonical ID")
    family_counts = {
        family: sum(product.family == family for product in products)
        for family in config.product_groups
    }
    if any(count != config.products_per_group for count in family_counts.values()):
        raise ResolutionPilotError("resolution-pilot family balance changed")
    if any(
        product.product_group_name != config.product_groups.get(product.family)
        for product in products
    ):
        raise ResolutionPilotError("resolution-pilot family mapping changed")


def generate_query_matrix(
    *,
    config: ResolutionQualityPilotConfig,
    encoder: EncoderAdapter,
    output_dir: Path,
) -> dict[str, object]:
    """Generate the one common query matrix shared by all image conditions."""

    row_ids = tuple(query.query_id for query in config.queries)
    vectors = validate_embedding_batch(
        encoder.encode_queries(tuple(query.text for query in config.queries)),
        len(row_ids),
    )
    return write_matrix_artifact(
        output_dir=output_dir,
        artifact_id="queries",
        row_ids=row_ids,
        vectors=vectors,
        lineage={
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "modality": "query",
        },
    )


def generate_image_matrix(
    *,
    config: ResolutionQualityPilotConfig,
    products: Sequence[ResolutionPilotProduct],
    encoder: EncoderAdapter,
    visual_token_budget: int,
    sample_checksum: str,
    output_dir: Path,
) -> dict[str, object]:
    """Generate one condition matrix over the exact common product order."""

    if visual_token_budget not in config.visual_token_budgets:
        raise ResolutionPilotError("visual token budget is not in the pilot contract")
    row_ids = tuple(product.canonical_id for product in products)
    vectors = validate_embedding_batch(
        encoder.encode_product_images(
            tuple(product.image_path for product in products)
        ),
        len(row_ids),
    )
    return write_matrix_artifact(
        output_dir=output_dir,
        artifact_id=f"images-{visual_token_budget}",
        row_ids=row_ids,
        vectors=vectors,
        lineage={
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "sample_checksum": sample_checksum,
            "modality": "product_image",
            "visual_token_budget": visual_token_budget,
        },
    )


def write_matrix_artifact(
    *,
    output_dir: Path,
    artifact_id: str,
    row_ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    lineage: Mapping[str, object],
) -> dict[str, object]:
    """Publish one little-endian float32 matrix and its checksum manifest."""

    validated = validate_embedding_batch(vectors, len(row_ids))
    if not row_ids or len(set(row_ids)) != len(row_ids):
        raise ResolutionPilotError("matrix row IDs must be non-empty and unique")
    matrix_dir = output_dir / "matrices"
    matrix_path = matrix_dir / f"{artifact_id}.f32"
    manifest_path = matrix_dir / f"{artifact_id}.json"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    temporary = matrix_path.with_suffix(matrix_path.suffix + ".incomplete")
    flat = array("f", (value for vector in validated for value in vector))
    if sys.byteorder != "little":
        flat.byteswap()
    with temporary.open("wb") as handle:
        flat.tofile(handle)
        handle.flush()
        os.fsync(handle.fileno())
    matrix_checksum = _file_checksum(temporary)
    expected_bytes = len(row_ids) * len(validated[0]) * _FLOAT_SIZE
    if temporary.stat().st_size != expected_bytes:
        raise ResolutionPilotError("matrix byte size is inconsistent")
    os.replace(temporary, matrix_path)
    manifest = {
        "schema_version": "1",
        "artifact_kind": "visual_resolution_pilot_matrix",
        "artifact_id": artifact_id,
        "row_count": len(row_ids),
        "dimension": len(validated[0]),
        "dtype": "float32-le",
        "matrix_path": matrix_path.name,
        "matrix_checksum": matrix_checksum,
        "row_ids": list(row_ids),
        "lineage": dict(lineage),
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def load_matrix_artifact(
    *,
    output_dir: Path,
    artifact_id: str,
    expected_lineage: Mapping[str, object] | None = None,
) -> MatrixArtifact:
    """Load a checksummed matrix without depending on NumPy."""

    manifest_path = output_dir / "matrices" / f"{artifact_id}.json"
    manifest = _read_object(manifest_path)
    raw_ids = manifest.get("row_ids")
    row_count = manifest.get("row_count")
    dimension = manifest.get("dimension")
    if (
        manifest.get("schema_version") != "1"
        or manifest.get("artifact_kind") != "visual_resolution_pilot_matrix"
        or manifest.get("artifact_id") != artifact_id
        or manifest.get("dtype") != "float32-le"
        or not isinstance(raw_ids, list)
        or not all(isinstance(value, str) for value in raw_ids)
        or len(set(raw_ids)) != len(raw_ids)
        or not isinstance(row_count, int)
        or not isinstance(dimension, int)
        or row_count != len(raw_ids)
        or dimension != 2048
    ):
        raise ResolutionPilotError("matrix manifest shape is malformed")
    matrix_name = manifest.get("matrix_path")
    if not isinstance(matrix_name, str) or Path(matrix_name).name != matrix_name:
        raise ResolutionPilotError("matrix manifest path is unsafe")
    matrix_path = manifest_path.parent / matrix_name
    if not matrix_path.is_file() or _file_checksum(matrix_path) != manifest.get(
        "matrix_checksum"
    ):
        raise ResolutionPilotError("matrix checksum mismatch")
    expected_bytes = row_count * dimension * _FLOAT_SIZE
    if matrix_path.stat().st_size != expected_bytes:
        raise ResolutionPilotError("matrix file size mismatch")
    values = array("f")
    with matrix_path.open("rb") as handle:
        values.fromfile(handle, row_count * dimension)
    if sys.byteorder != "little":
        values.byteswap()
    vectors = tuple(
        tuple(float(value) for value in values[start : start + dimension])
        for start in range(0, len(values), dimension)
    )
    validated = validate_embedding_batch(vectors, row_count)
    artifact = MatrixArtifact(tuple(raw_ids), validated, manifest)
    if expected_lineage is not None:
        _require_matrix_lineage(artifact, expected_lineage)
    return artifact


def _require_matrix_lineage(
    matrix: MatrixArtifact, expected: Mapping[str, object]
) -> None:
    lineage = matrix.manifest.get("lineage")
    if not isinstance(lineage, Mapping) or any(
        lineage.get(key) != value for key, value in expected.items()
    ):
        raise ResolutionPilotError("matrix lineage differs from the frozen pilot")


def build_blinded_pool(
    *,
    config: ResolutionQualityPilotConfig,
    products: Sequence[ResolutionPilotProduct],
    project_root: Path,
    output_dir: Path,
) -> dict[str, object]:
    """Rank all conditions, persist hidden provenance and publish a blinded pool."""

    query_matrix = load_matrix_artifact(output_dir=output_dir, artifact_id="queries")
    expected_query_ids = tuple(query.query_id for query in config.queries)
    if query_matrix.row_ids != expected_query_ids:
        raise ResolutionPilotError("query matrix order differs from pilot config")
    _require_matrix_lineage(
        query_matrix,
        {
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "modality": "query",
        },
    )
    product_ids = tuple(product.canonical_id for product in products)
    sample_checksum = resolution_pilot_sample_checksum(
        products=products, project_root=project_root
    )
    condition_matrices = {
        budget: load_matrix_artifact(
            output_dir=output_dir, artifact_id=f"images-{budget}"
        )
        for budget in config.visual_token_budgets
    }
    if any(matrix.row_ids != product_ids for matrix in condition_matrices.values()):
        raise ResolutionPilotError("condition product orders are not comparable")
    for budget, matrix in condition_matrices.items():
        _require_matrix_lineage(
            matrix,
            {
                "pilot_config_id": config.config_id,
                "pilot_config_checksum": config.content_checksum,
                "sample_checksum": sample_checksum,
                "modality": "product_image",
                "visual_token_budget": budget,
            },
        )

    hidden_rankings: list[dict[str, object]] = []
    pooled_ids: dict[str, set[str]] = {
        query_id: set() for query_id in expected_query_ids
    }
    for query_position, query in enumerate(config.queries):
        query_vector = query_matrix.vectors[query_position]
        for budget, matrix in condition_matrices.items():
            scored = [
                (
                    sum(
                        left * right
                        for left, right in zip(
                            query_vector, product_vector, strict=True
                        )
                    ),
                    canonical_id,
                )
                for canonical_id, product_vector in zip(
                    matrix.row_ids, matrix.vectors, strict=True
                )
            ]
            scored.sort(key=lambda value: (-value[0], value[1]))
            for rank, (score, canonical_id) in enumerate(
                scored[: config.top_k], start=1
            ):
                hidden_rankings.append(
                    {
                        "query_id": query.query_id,
                        "condition_id": f"visual-{budget}",
                        "visual_token_budget": budget,
                        "rank": rank,
                        "score": score,
                        "canonical_id": canonical_id,
                    }
                )
                pooled_ids[query.query_id].add(canonical_id)

    pool_pair_count = sum(len(values) for values in pooled_ids.values())
    inventory = {
        "schema_version": "1",
        "artifact_kind": "visual_resolution_hidden_rankings",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "condition_ids": [f"visual-{value}" for value in config.visual_token_budgets],
        "ranking_count": len(hidden_rankings),
        "pool_pair_count": pool_pair_count,
        "rankings": hidden_rankings,
    }
    _write_json_atomic(output_dir / "hidden-rankings.json", inventory)
    if pool_pair_count > config.maximum_pool_pairs:
        raise ResolutionPilotPoolLimitExceeded(
            f"blinded pool has {pool_pair_count} pairs; limit is "
            f"{config.maximum_pool_pairs}"
        )

    product_by_id = {product.canonical_id: product for product in products}
    visible_rows: list[dict[str, object]] = []
    annotation_rows: list[dict[str, object]] = []
    for query in config.queries:
        ordered_ids = sorted(
            pooled_ids[query.query_id],
            key=lambda canonical_id: _presentation_key(
                config.presentation_seed, query.query_id, canonical_id
            ),
        )
        for presentation_position, canonical_id in enumerate(ordered_ids, start=1):
            product = product_by_id[canonical_id]
            visible_rows.append(
                {
                    "query_id": query.query_id,
                    "query_family": query.family,
                    "query_language": query.language,
                    "query_text": query.text,
                    "presentation_position": presentation_position,
                    "canonical_id": canonical_id,
                    "image_path": "/"
                    + product.image_path.relative_to(project_root).as_posix(),
                    "document": product.document,
                    "document_checksum": product.document_checksum,
                }
            )
            annotation_rows.append(
                {
                    "judgment_id": None,
                    "query_id": query.query_id,
                    "canonical_id": canonical_id,
                    "query_fit": None,
                    "cannot_judge": False,
                    "reviewer_id": None,
                    "created_at": None,
                    "supersedes": None,
                    "confidence": None,
                    "comment": None,
                }
            )
    visible_pool = {
        "schema_version": "1",
        "artifact_kind": "visual_resolution_blinded_pool",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "pool_pair_count": len(visible_rows),
        "pool_checksum": _content_checksum(visible_rows),
        "rows": visible_rows,
    }
    _write_json_atomic(output_dir / "blinded-pool.json", visible_pool)
    _write_jsonl_atomic(output_dir / "judgments-template.jsonl", annotation_rows)
    write_annotation_html(output_dir / "annotation.html", visible_pool)
    return visible_pool


def load_complete_judgments(
    *,
    config: ResolutionQualityPilotConfig,
    pool_path: Path,
    judgments_path: Path,
) -> tuple[ResolutionPilotJudgment, ...]:
    """Load the latest complete judgment set from an append-only audit trail."""

    pool = _read_object(pool_path)
    raw_rows = pool.get("rows")
    if (
        pool.get("schema_version") != "1"
        or pool.get("artifact_kind") != "visual_resolution_blinded_pool"
        or pool.get("pilot_config_id") != config.config_id
        or pool.get("pilot_config_checksum") != config.content_checksum
        or not isinstance(raw_rows, list)
        or pool.get("pool_pair_count") != len(raw_rows)
        or pool.get("pool_checksum") != _content_checksum(raw_rows)
    ):
        raise ResolutionPilotError("blinded pool rows are malformed")
    expected_pairs: set[tuple[str, str]] = set()
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ResolutionPilotError("blinded pool row must be an object")
        query_id = row.get("query_id")
        canonical_id = row.get("canonical_id")
        if (
            not isinstance(query_id, str)
            or not query_id
            or not isinstance(canonical_id, str)
            or not canonical_id
            or (query_id, canonical_id) in expected_pairs
        ):
            raise ResolutionPilotError("blinded pool pair identity is malformed")
        expected_pairs.add((query_id, canonical_id))
    latest_by_pair: dict[tuple[str, str], ResolutionPilotJudgment] = {}
    observed_ids: set[str] = set()
    for line in judgments_path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ResolutionPilotError("judgment row must be an object")
        judgment_id = raw.get("judgment_id")
        query_id = raw.get("query_id")
        canonical_id = raw.get("canonical_id")
        query_fit = raw.get("query_fit")
        cannot_judge = raw.get("cannot_judge")
        reviewer_id = raw.get("reviewer_id")
        created_at = raw.get("created_at")
        supersedes = raw.get("supersedes")
        if (
            not isinstance(judgment_id, str)
            or not judgment_id
            or not isinstance(query_id, str)
            or not isinstance(canonical_id, str)
            or not isinstance(cannot_judge, bool)
            or not isinstance(reviewer_id, str)
            or not reviewer_id.strip()
            or not isinstance(created_at, str)
            or not created_at
            or (supersedes is not None and not isinstance(supersedes, str))
            or (isinstance(supersedes, str) and not supersedes)
            or (query_fit is not None and type(query_fit) is not int)
        ):
            raise ResolutionPilotError("judgment row has invalid types")
        try:
            parsed_timestamp = datetime.fromisoformat(created_at)
        except ValueError as error:
            raise ResolutionPilotError("judgment timestamp is not ISO 8601") from error
        if parsed_timestamp.tzinfo is None:
            raise ResolutionPilotError("judgment timestamp requires a timezone")
        pair = (query_id, canonical_id)
        if pair not in expected_pairs or judgment_id in observed_ids:
            raise ResolutionPilotError("judgment pair is unknown or ID is duplicated")
        previous = latest_by_pair.get(pair)
        if previous is None and supersedes is not None:
            raise ResolutionPilotError(
                "first judgment for a pair cannot supersede another"
            )
        if previous is not None and supersedes != previous.judgment_id:
            raise ResolutionPilotError(
                "judgment correction must supersede the latest row"
            )
        judgment = ResolutionPilotJudgment(
            judgment_id=judgment_id,
            query_id=query_id,
            canonical_id=canonical_id,
            query_fit=query_fit,
            cannot_judge=cannot_judge,
            reviewer_id=reviewer_id,
            created_at=created_at,
            supersedes=supersedes,
        )
        observed_ids.add(judgment_id)
        latest_by_pair[pair] = judgment
    missing = expected_pairs - set(latest_by_pair)
    if missing:
        raise ResolutionPilotError(f"judgments are incomplete: {len(missing)} missing")
    judgments = tuple(latest_by_pair[pair] for pair in sorted(expected_pairs))
    if any(judgment.cannot_judge for judgment in judgments):
        raise ResolutionPilotError(
            "cannot_judge pairs require resolution before scoring"
        )
    return judgments


def evaluate_resolution_pilot(
    *,
    config: ResolutionQualityPilotConfig,
    hidden_rankings_path: Path,
    judgments: Sequence[ResolutionPilotJudgment],
) -> dict[str, object]:
    """Apply the frozen non-inferiority rule without retrospective tie-breaking."""

    raw_hidden = _read_object(hidden_rankings_path)
    if (
        raw_hidden.get("schema_version") != "1"
        or raw_hidden.get("artifact_kind") != "visual_resolution_hidden_rankings"
        or raw_hidden.get("pilot_config_id") != config.config_id
        or raw_hidden.get("pilot_config_checksum") != config.content_checksum
    ):
        raise ResolutionPilotError("hidden rankings differ from the frozen pilot")
    raw_rankings = raw_hidden.get("rankings")
    if not isinstance(raw_rankings, list):
        raise ResolutionPilotError("hidden rankings are malformed")
    grades = {
        (judgment.query_id, judgment.canonical_id): judgment.query_fit
        for judgment in judgments
    }
    if any(value is None for value in grades.values()):
        raise ResolutionPilotError("all usable judgments require a grade")
    numeric_grades = {
        pair: value for pair, value in grades.items() if value is not None
    }
    rankings: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for raw in raw_rankings:
        if not isinstance(raw, dict):
            raise ResolutionPilotError("ranking row must be an object")
        query_id = raw.get("query_id")
        condition_id = raw.get("condition_id")
        canonical_id = raw.get("canonical_id")
        rank = raw.get("rank")
        if (
            not isinstance(query_id, str)
            or not isinstance(condition_id, str)
            or not isinstance(canonical_id, str)
            or type(rank) is not int
        ):
            raise ResolutionPilotError("ranking row identity is malformed")
        ranking = rankings[condition_id][query_id]
        if rank != len(ranking) + 1:
            raise ResolutionPilotError("ranking positions are incomplete or unordered")
        ranking.append(canonical_id)

    condition_ids = tuple(f"visual-{budget}" for budget in config.visual_token_budgets)
    query_ids = tuple(query.query_id for query in config.queries)
    expected_keys = {
        (query_id, condition_id)
        for condition_id in condition_ids
        for query_id in query_ids
    }
    observed_keys = {
        (query_id, condition_id)
        for condition_id, query_rankings in rankings.items()
        for query_id in query_rankings
    }
    if observed_keys != expected_keys:
        raise ResolutionPilotError("condition/query ranking coverage is incomplete")
    if any(
        len(rankings[condition_id][query_id]) != config.top_k
        for condition_id in condition_ids
        for query_id in query_ids
    ):
        raise ResolutionPilotError("ranking depth differs from top_k")
    if any(
        len(set(rankings[condition_id][query_id])) != config.top_k
        for condition_id in condition_ids
        for query_id in query_ids
    ):
        raise ResolutionPilotError("ranking contains duplicate products")

    query_metrics: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    relevant_query_count = 0
    for query_id in query_ids:
        query_pool_grades = [
            grade
            for (judged_query, _), grade in numeric_grades.items()
            if judged_query == query_id
        ]
        if any(grade >= 2 for grade in query_pool_grades):
            relevant_query_count += 1
        ideal = sorted(query_pool_grades, reverse=True)[: config.top_k]
        for condition_id in condition_ids:
            ranked_grades = [
                numeric_grades[(query_id, canonical_id)]
                for canonical_id in rankings[condition_id][query_id]
            ]
            query_metrics[condition_id][query_id] = {
                "ndcg_at_10": _ndcg(ranked_grades, ideal),
                "precision_at_10": sum(grade >= 2 for grade in ranked_grades)
                / config.top_k,
                "mrr_grade_3": _reciprocal_rank(ranked_grades, target_grade=3),
            }

    aggregate: dict[str, dict[str, float]] = {}
    query_family = {query.query_id: query.family for query in config.queries}
    metric_names = ("ndcg_at_10", "precision_at_10", "mrr_grade_3")
    for condition_id in condition_ids:
        aggregate[condition_id] = {
            metric_name: sum(
                query_metrics[condition_id][query_id][metric_name]
                for query_id in query_ids
            )
            / len(query_ids)
            for metric_name in metric_names
        }
    family_metrics = {
        condition_id: {
            family: {
                metric_name: sum(
                    query_metrics[condition_id][query_id][metric_name]
                    for query_id in query_ids
                    if query_family[query_id] == family
                )
                / sum(query_family[query_id] == family for query_id in query_ids)
                for metric_name in metric_names
            }
            for family in sorted(set(query_family.values()))
        }
        for condition_id in condition_ids
    }
    condition_unique_contribution = {
        condition_id: {
            query_id: len(
                set(rankings[condition_id][query_id])
                - set().union(
                    *(
                        set(rankings[other_id][query_id])
                        for other_id in condition_ids
                        if other_id != condition_id
                    )
                )
            )
            for query_id in query_ids
        }
        for condition_id in condition_ids
    }

    reference_id = f"visual-{config.reference_visual_tokens}"
    ranking_overlap_diagnostics: dict[str, dict[str, object]] = {}
    for condition_id in condition_ids:
        if condition_id == reference_id:
            continue
        per_query = {
            query_id: {
                "jaccard_at_10": _jaccard(
                    rankings[condition_id][query_id], rankings[reference_id][query_id]
                ),
                "rbo_at_10_p_0_9": _rank_biased_overlap(
                    rankings[condition_id][query_id],
                    rankings[reference_id][query_id],
                    persistence=0.9,
                ),
            }
            for query_id in query_ids
        }
        ranking_overlap_diagnostics[condition_id] = {
            "reference_condition_id": reference_id,
            "mean_jaccard_at_10": sum(
                values["jaccard_at_10"] for values in per_query.values()
            )
            / len(per_query),
            "mean_rbo_at_10_p_0_9": sum(
                values["rbo_at_10_p_0_9"] for values in per_query.values()
            )
            / len(per_query),
            "unique_pool_pair_contribution": sum(
                condition_unique_contribution[condition_id].values()
            ),
            "unique_pool_pair_contribution_per_query": condition_unique_contribution[
                condition_id
            ],
            "per_query": per_query,
        }
    comparisons: dict[str, dict[str, object]] = {}
    selected: int | None = None
    evidence_sufficient = relevant_query_count >= config.minimum_queries_with_relevant
    for budget in config.visual_token_budgets:
        if budget == config.reference_visual_tokens:
            continue
        condition_id = f"visual-{budget}"
        deltas = [
            query_metrics[condition_id][query_id]["ndcg_at_10"]
            - query_metrics[reference_id][query_id]["ndcg_at_10"]
            for query_id in query_ids
        ]
        lower, upper = _paired_bootstrap_interval(
            deltas,
            resamples=config.bootstrap_resamples,
            seed=config.bootstrap_seed,
        )
        family_deltas = {
            family: sum(
                delta
                for query_id, delta in zip(query_ids, deltas, strict=True)
                if query_family[query_id] == family
            )
            / sum(query_family[query_id] == family for query_id in query_ids)
            for family in sorted(set(query_family.values()))
        }
        eligible = (
            evidence_sufficient
            and lower >= -config.noninferiority_margin
            and all(
                delta >= -config.family_regression_margin
                for delta in family_deltas.values()
            )
        )
        comparisons[condition_id] = {
            "reference_condition_id": reference_id,
            "mean_ndcg_delta": sum(deltas) / len(deltas),
            "bootstrap_95_percentile_interval": [lower, upper],
            "family_mean_ndcg_deltas": family_deltas,
            "eligible": eligible,
        }
        if selected is None and eligible:
            selected = budget
    if evidence_sufficient and selected is None:
        selected = config.reference_visual_tokens

    return {
        "schema_version": "1",
        "status": "selected" if selected is not None else "inconclusive",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "relevant_query_count": relevant_query_count,
        "minimum_queries_with_relevant": config.minimum_queries_with_relevant,
        "evidence_sufficient": evidence_sufficient,
        "judged_pool_pair_count": len(numeric_grades),
        "aggregate_metrics": aggregate,
        "family_metrics": family_metrics,
        "unique_pool_pair_contribution": condition_unique_contribution,
        "ranking_overlap_diagnostics": ranking_overlap_diagnostics,
        "comparisons": comparisons,
        "selected_visual_token_budget": selected,
        "query_metrics": {key: dict(value) for key, value in query_metrics.items()},
    }


def _ndcg(ranked_grades: Sequence[int], ideal_grades: Sequence[int]) -> float:
    ideal_dcg = _dcg(ideal_grades)
    return _dcg(ranked_grades) / ideal_dcg if ideal_dcg else 0.0


def _dcg(grades: Sequence[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(position + 2)
        for position, grade in enumerate(grades)
    )


def _reciprocal_rank(grades: Sequence[int], *, target_grade: int) -> float:
    return next(
        (
            1.0 / position
            for position, grade in enumerate(grades, start=1)
            if grade == target_grade
        ),
        0.0,
    )


def _jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def _rank_biased_overlap(
    left: Sequence[str], right: Sequence[str], *, persistence: float
) -> float:
    """Finite extrapolated RBO: overlap with extra weight near the top."""

    if not 0.0 < persistence < 1.0:
        raise ResolutionPilotError("RBO persistence must be between zero and one")
    depth = max(len(left), len(right))
    if depth == 0:
        return 1.0
    left_seen: set[str] = set()
    right_seen: set[str] = set()
    weighted_overlap = 0.0
    agreement_at_depth = 0.0
    for position in range(1, depth + 1):
        if position <= len(left):
            left_seen.add(left[position - 1])
        if position <= len(right):
            right_seen.add(right[position - 1])
        agreement_at_depth = len(left_seen & right_seen) / position
        weighted_overlap += (
            (1.0 - persistence) * agreement_at_depth * persistence ** (position - 1)
        )
    return weighted_overlap + agreement_at_depth * persistence**depth


def _paired_bootstrap_interval(
    deltas: Sequence[float], *, resamples: int, seed: int
) -> tuple[float, float]:
    if not deltas:
        raise ResolutionPilotError("bootstrap requires at least one paired delta")
    generator = random.Random(seed)
    means = sorted(
        sum(generator.choice(deltas) for _ in deltas) / len(deltas)
        for _ in range(resamples)
    )
    lower_index = max(0, math.floor(0.025 * resamples))
    upper_index = min(resamples - 1, math.ceil(0.975 * resamples) - 1)
    return means[lower_index], means[upper_index]


def _load_eligible_ids(path: Path) -> set[str]:
    raw = _read_object(path).get("canonical_ids")
    if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
        raise ResolutionPilotError("eligible set has no valid canonical IDs")
    if len(set(raw)) != len(raw):
        raise ResolutionPilotError("eligible set contains duplicate IDs")
    return set(raw)


def _load_documents(path: Path) -> dict[str, tuple[str, str]]:
    documents: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ResolutionPilotError("metadata document row must be an object")
        canonical_id = raw.get("canonical_id")
        document = raw.get("document")
        checksum = raw.get("checksum")
        if (
            not isinstance(canonical_id, str)
            or not isinstance(document, str)
            or not isinstance(checksum, str)
            or canonical_id in documents
            or _text_checksum(document) != checksum
        ):
            raise ResolutionPilotError("metadata document evidence is inconsistent")
        documents[canonical_id] = (document, checksum)
    return documents


def _load_image_checksums(path: Path) -> dict[str, str]:
    raw = _read_object(path).get("outcomes")
    if not isinstance(raw, list):
        raise ResolutionPilotError("image outcomes are malformed")
    checksums: dict[str, str] = {}
    for outcome in raw:
        if not isinstance(outcome, dict) or outcome.get("status") != "success":
            continue
        canonical_id = outcome.get("canonical_id")
        checksum = outcome.get("byte_checksum")
        if (
            not isinstance(canonical_id, str)
            or not isinstance(checksum, str)
            or canonical_id in checksums
        ):
            raise ResolutionPilotError("image outcome evidence is inconsistent")
        checksums[canonical_id] = checksum
    return checksums


def _sample_key(seed: str, canonical_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{canonical_id}".encode()).hexdigest()


def _presentation_key(seed: str, query_id: str, canonical_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{query_id}\0{canonical_id}".encode()).hexdigest()


def _content_checksum(value: object) -> str:
    return "sha256:" + hashlib.sha256(canonical_content_bytes(value)).hexdigest()


def _text_checksum(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _read_object(path: Path) -> Mapping[str, object]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ResolutionPilotError(f"{path.name} must contain a JSON object")
    return raw


def write_annotation_html(
    path: Path,
    pool: Mapping[str, object],
    *,
    initial_history: Sequence[Mapping[str, object]] = (),
) -> None:
    """Render the blinded UI, optionally preloading reusable audited judgments."""

    rows = pool.get("rows")
    if not isinstance(rows, list):
        raise ResolutionPilotError("cannot render annotation UI without pool rows")
    encoded_rows = (
        json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    encoded_history = (
        json.dumps(initial_history, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    storage_key = f"styleos-resolution-pilot:{pool.get('pool_checksum', 'unknown')}"
    html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>StyleOS · evaluación visual ciega</title>
  <style>
    :root {{ color-scheme: light; font-family: ui-sans-serif, system-ui, sans-serif; }}
    body {{ margin: 0; background: #f5f5f2; color: #171714; }}
    main {{ max-width: 920px; margin: 0 auto; padding: 28px 20px 60px; }}
    header {{ display:flex; gap:16px; justify-content:space-between; align-items:end; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .muted {{ color:#68685f; }}
    .card {{ margin-top:20px; background:white; border-radius:18px; padding:20px;
             box-shadow:0 5px 24px #00000012; }}
    .query {{ font-size:21px; line-height:1.35; margin:0 0 18px; }}
    .product {{ display:grid; grid-template-columns:minmax(240px, 44%) 1fr; gap:22px; }}
    img {{ width:100%; max-height:560px; object-fit:contain; background:#fafafa; }}
    .document {{ white-space:pre-wrap; line-height:1.45; font-size:14px; }}
    .grades {{ display:grid; grid-template-columns:repeat(5,1fr); gap:8px; margin-top:20px; }}
    button {{ border:1px solid #c9c9bf; background:#fff; border-radius:10px;
              padding:11px 8px; cursor:pointer; font-weight:650; }}
    button:hover {{ border-color:#171714; }}
    .cannot {{ color:#8a3b2d; }}
    .toolbar {{ display:flex; gap:10px; align-items:center; margin-top:16px; }}
    input {{ padding:9px 11px; border:1px solid #c9c9bf; border-radius:9px; }}
    #export {{ margin-left:auto; background:#171714; color:#fff; }}
    @media (max-width:720px) {{ .product {{ grid-template-columns:1fr; }}
      .grades {{ grid-template-columns:repeat(2,1fr); }} }}
  </style>
</head>
<body><main>
  <header><div><h1>Evaluación visual ciega</h1>
    <div class="muted">Valora el encaje del producto con la query. No se muestra el sistema de origen.</div>
  </div><strong id="progress"></strong></header>
  <section class="card" id="card">
    <p class="query" id="query"></p>
    <div class="product"><img id="image" alt="Producto H&M">
      <div><div class="muted" id="identity"></div><p class="document" id="document"></p></div>
    </div>
    <div class="grades">
      <button data-grade="0">0 · no encaja</button><button data-grade="1">1 · débil</button>
      <button data-grade="2">2 · razonable</button><button data-grade="3">3 · claro</button>
      <button class="cannot" data-cannot="true">no puedo juzgar</button>
    </div>
  </section>
  <div class="toolbar"><label>Reviewer <input id="reviewer" placeholder="reviewer ID"></label>
    <button id="previous">Anterior</button><button id="export">Exportar JSONL</button></div>
</main>
<script>
const rows={encoded_rows};
const initialHistory={encoded_history};
const storageKey={json.dumps(storage_key)};
const saved=JSON.parse(localStorage.getItem(storageKey)||'{{}}');
const key=r=>r.query_id+'|'+r.canonical_id;
const initialJudgments=Object.fromEntries(initialHistory.map(j=>[j.query_id+'|'+j.canonical_id,j]));
const judgments={{...initialJudgments,...(saved.judgments||{{}})}};
const history=(saved.history&&saved.history.length)?saved.history:initialHistory;
const firstPending=rows.findIndex(r=>!judgments[key(r)]);
let index=Math.min(Number(saved.index??(firstPending<0?rows.length-1:firstPending)),rows.length-1);
const reviewer=document.getElementById('reviewer');
reviewer.value=saved.reviewer||(initialHistory.at(-1)?.reviewer_id||'');
function persist(){{localStorage.setItem(storageKey,JSON.stringify({{index,judgments,history,reviewer:reviewer.value}}));}}
function render(){{const r=rows[index]; document.getElementById('query').textContent=r.query_text;
  document.getElementById('image').src=r.image_path; document.getElementById('identity').textContent=r.canonical_id;
  document.getElementById('document').textContent=r.document;
  const done=Object.keys(judgments).length; document.getElementById('progress').textContent=`${{done}} / ${{rows.length}}`;
}}
function record(value,cannot){{const reviewerId=reviewer.value.trim();if(!reviewerId){{
  alert('Indica el reviewer antes de valorar.');reviewer.focus();return;}}
  const r=rows[index];const previous=judgments[key(r)];const timestamp=new Date().toISOString();
  const suffix=(globalThis.crypto&&crypto.randomUUID)?crypto.randomUUID():Math.random().toString(36).slice(2);
  const judgment={{judgment_id:`${{r.query_id}}|${{r.canonical_id}}|${{timestamp}}|${{suffix}}`,
  query_id:r.query_id,canonical_id:r.canonical_id,query_fit:value,cannot_judge:cannot,
  reviewer_id:reviewerId,created_at:timestamp,supersedes:previous?previous.judgment_id:null,
  confidence:null,comment:null}};judgments[key(r)]=judgment;history.push(judgment);
  const later=rows.findIndex((candidate,position)=>position>index&&!judgments[key(candidate)]);
  const earlier=rows.findIndex(candidate=>!judgments[key(candidate)]);
  index=later>=0?later:(earlier>=0?earlier:rows.length-1); persist(); render();}}
document.querySelectorAll('[data-grade]').forEach(b=>b.onclick=()=>record(Number(b.dataset.grade),false));
document.querySelector('[data-cannot]').onclick=()=>record(null,true);
document.getElementById('previous').onclick=()=>{{index=Math.max(0,index-1);persist();render();}};
reviewer.onchange=persist;
document.getElementById('export').onclick=()=>{{if(!reviewer.value.trim()){{
  alert('Indica el reviewer antes de exportar.');reviewer.focus();return;}}
  if(Object.keys(judgments).length!==rows.length){{
  alert('Completa todos los pares antes de exportar.');return;}}
  const body=history.map(j=>JSON.stringify(j)).join('\\n')+'\\n';
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([body],{{type:'application/jsonl'}}));
  link.download='resolution-pilot-judgments.jsonl';link.click();URL.revokeObjectURL(link.href);
}}; render();
</script></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(html, encoding="utf-8")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)
