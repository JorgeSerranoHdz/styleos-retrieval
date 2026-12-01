"""Catalog-scope correction for an already encoded visual-resolution pilot."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from styleos.embeddings.config import ResolutionQualityPilotConfig
from styleos.embeddings.resolution_pilot import (
    ResolutionPilotError,
    ResolutionPilotJudgment,
    build_blinded_pool,
    load_matrix_artifact,
    load_sample_manifest,
    resolution_pilot_sample_checksum,
    write_annotation_html,
    write_matrix_artifact,
)


class ResolutionPilotCorrectionError(ResolutionPilotError):
    """Raised when a catalog correction cannot preserve pilot evidence."""


def derive_catalog_corrected_pilot(
    *,
    config: ResolutionQualityPilotConfig,
    project_root: Path,
    source_output_dir: Path,
    target_output_dir: Path,
    admitted_ids: Sequence[str],
    source_judgments_path: Path,
    correction_lineage: Mapping[str, str],
) -> Mapping[str, object]:
    """Subset existing matrices, rerank, and preload reusable human judgments."""

    admitted = frozenset(admitted_ids)
    if not admitted or len(admitted) != len(admitted_ids):
        raise ResolutionPilotCorrectionError(
            "retrieval-admitted IDs must be non-empty and unique"
        )
    source_sample_path = source_output_dir / "sample.json"
    source_products = load_sample_manifest(
        config=config, project_root=project_root, path=source_sample_path
    )
    products = tuple(
        product for product in source_products if product.canonical_id in admitted
    )
    if not products or len(products) == len(source_products):
        raise ResolutionPilotCorrectionError(
            "catalog correction must remove at least one pilot product"
        )
    if any(product.product_group_name == "Underwear" for product in products):
        raise ResolutionPilotCorrectionError(
            "corrected sample still contains Underwear"
        )

    target_output_dir.mkdir(parents=True, exist_ok=True)
    source_sample = _read_object(source_sample_path)
    source_sample_checksum = source_sample.get("sample_checksum")
    if not isinstance(source_sample_checksum, str):
        raise ResolutionPilotCorrectionError("source sample checksum is missing")
    sample_checksum = resolution_pilot_sample_checksum(
        products=products, project_root=project_root
    )
    sample_rows = [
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
    _write_json(
        target_output_dir / "sample.json",
        {
            "schema_version": "1",
            "artifact_kind": "visual_resolution_catalog_corrected_sample",
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "source_sample_checksum": source_sample_checksum,
            "sample_checksum": sample_checksum,
            "product_count": len(sample_rows),
            "correction_lineage": dict(correction_lineage),
            "rows": sample_rows,
        },
    )

    query_matrix = load_matrix_artifact(
        output_dir=source_output_dir,
        artifact_id="queries",
        expected_lineage={
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "modality": "query",
        },
    )
    write_matrix_artifact(
        output_dir=target_output_dir,
        artifact_id="queries",
        row_ids=query_matrix.row_ids,
        vectors=query_matrix.vectors,
        lineage={
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "modality": "query",
            "derived_from_matrix_checksum": str(
                query_matrix.manifest["matrix_checksum"]
            ),
            **correction_lineage,
        },
    )
    retained_ids = tuple(product.canonical_id for product in products)
    for budget in config.visual_token_budgets:
        source_matrix = load_matrix_artifact(
            output_dir=source_output_dir,
            artifact_id=f"images-{budget}",
            expected_lineage={
                "pilot_config_id": config.config_id,
                "pilot_config_checksum": config.content_checksum,
                "sample_checksum": source_sample_checksum,
                "modality": "product_image",
                "visual_token_budget": budget,
            },
        )
        vector_by_id = dict(
            zip(source_matrix.row_ids, source_matrix.vectors, strict=True)
        )
        if any(canonical_id not in vector_by_id for canonical_id in retained_ids):
            raise ResolutionPilotCorrectionError(
                "source image matrix lacks a retained product"
            )
        write_matrix_artifact(
            output_dir=target_output_dir,
            artifact_id=f"images-{budget}",
            row_ids=retained_ids,
            vectors=tuple(vector_by_id[canonical_id] for canonical_id in retained_ids),
            lineage={
                "pilot_config_id": config.config_id,
                "pilot_config_checksum": config.content_checksum,
                "sample_checksum": sample_checksum,
                "modality": "product_image",
                "visual_token_budget": budget,
                "derived_from_matrix_checksum": str(
                    source_matrix.manifest["matrix_checksum"]
                ),
                **correction_lineage,
            },
        )

    pool = build_blinded_pool(
        config=config,
        products=products,
        project_root=project_root,
        output_dir=target_output_dir,
    )
    target_pairs = _pool_pairs(pool)
    source_pool = _read_object(source_output_dir / "blinded-pool.json")
    source_pairs = _pool_pairs(source_pool)
    history, latest = _load_judgment_history(
        source_judgments_path, expected_pairs=source_pairs
    )
    reusable_pairs = {
        pair for pair in target_pairs & source_pairs if not latest[pair].cannot_judge
    }
    carried_history = tuple(
        raw
        for raw in history
        if (str(raw["query_id"]), str(raw["canonical_id"])) in reusable_pairs
    )
    missing_pairs = target_pairs - reusable_pairs
    _write_jsonl(target_output_dir / "carried-judgments.jsonl", carried_history)
    pool_rows = pool.get("rows")
    if not isinstance(pool_rows, list):
        raise ResolutionPilotCorrectionError("corrected pool rows are missing")
    template_rows = [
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
        for row in pool_rows
        if isinstance(row, Mapping)
        and (str(row["query_id"]), str(row["canonical_id"])) in missing_pairs
    ]
    _write_jsonl(
        target_output_dir / "supplemental-judgments-template.jsonl", template_rows
    )
    write_annotation_html(
        target_output_dir / "annotation.html",
        pool,
        initial_history=carried_history,
    )
    report = {
        "schema_version": "1",
        "artifact_kind": "visual_resolution_catalog_correction",
        "status": "awaiting_supplemental_human_judgments",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "correction_lineage": dict(correction_lineage),
        "counts": {
            "source_sample_products": len(source_products),
            "corrected_sample_products": len(products),
            "removed_products": len(source_products) - len(products),
            "corrected_pool_pairs": len(target_pairs),
            "reused_final_judgments": len(reusable_pairs),
            "carried_history_rows": len(carried_history),
            "supplemental_judgments_required": len(missing_pairs),
        },
        "artifacts": {
            "source_judgments_checksum": _file_checksum(source_judgments_path),
            "source_sample_checksum": source_sample_checksum,
            "corrected_sample_checksum": sample_checksum,
            "corrected_pool_checksum": pool["pool_checksum"],
        },
    }
    _write_json(target_output_dir / "correction-report.json", report)
    return report


def _load_judgment_history(
    path: Path, *, expected_pairs: set[tuple[str, str]]
) -> tuple[
    tuple[Mapping[str, object], ...],
    Mapping[tuple[str, str], ResolutionPilotJudgment],
]:
    history: list[Mapping[str, object]] = []
    latest: dict[tuple[str, str], ResolutionPilotJudgment] = {}
    observed_ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ResolutionPilotCorrectionError(
                "judgment history row is not an object"
            )
        if (
            not isinstance(raw.get("judgment_id"), str)
            or not isinstance(raw.get("query_id"), str)
            or not isinstance(raw.get("canonical_id"), str)
            or (
                raw.get("query_fit") is not None
                and type(raw.get("query_fit")) is not int
            )
            or not isinstance(raw.get("cannot_judge"), bool)
            or not isinstance(raw.get("reviewer_id"), str)
            or not isinstance(raw.get("created_at"), str)
            or (
                raw.get("supersedes") is not None
                and not isinstance(raw.get("supersedes"), str)
            )
        ):
            raise ResolutionPilotCorrectionError("judgment history row is malformed")
        try:
            judgment = ResolutionPilotJudgment(
                judgment_id=raw["judgment_id"],
                query_id=raw["query_id"],
                canonical_id=raw["canonical_id"],
                query_fit=raw["query_fit"],
                cannot_judge=raw["cannot_judge"],
                reviewer_id=raw["reviewer_id"],
                created_at=raw["created_at"],
                supersedes=raw["supersedes"],
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResolutionPilotCorrectionError(
                "judgment history row is malformed"
            ) from error
        pair = (judgment.query_id, judgment.canonical_id)
        previous = latest.get(pair)
        if pair not in expected_pairs or judgment.judgment_id in observed_ids:
            raise ResolutionPilotCorrectionError(
                "judgment identity is unknown or duplicated"
            )
        if previous is None and judgment.supersedes is not None:
            raise ResolutionPilotCorrectionError(
                "first judgment cannot supersede another"
            )
        if previous is not None and judgment.supersedes != previous.judgment_id:
            raise ResolutionPilotCorrectionError("judgment history chain is broken")
        observed_ids.add(judgment.judgment_id)
        latest[pair] = judgment
        history.append(raw)
    if set(latest) != expected_pairs:
        raise ResolutionPilotCorrectionError("source judgments are incomplete")
    return tuple(history), latest


def _pool_pairs(pool: Mapping[str, object]) -> set[tuple[str, str]]:
    rows = pool.get("rows")
    if not isinstance(rows, list):
        raise ResolutionPilotCorrectionError("blinded pool rows are missing")
    pairs: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ResolutionPilotCorrectionError("blinded pool row is malformed")
        query_id = row.get("query_id")
        canonical_id = row.get("canonical_id")
        if not isinstance(query_id, str) or not isinstance(canonical_id, str):
            raise ResolutionPilotCorrectionError("blinded pool pair is malformed")
        pairs.add((query_id, canonical_id))
    if len(pairs) != len(rows):
        raise ResolutionPilotCorrectionError("blinded pool contains duplicate pairs")
    return pairs


def _read_object(path: Path) -> Mapping[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ResolutionPilotCorrectionError(f"{path.name} must contain an object")
    return value


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"
