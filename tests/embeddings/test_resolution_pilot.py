"""Tests for the visual-resolution quality pilot without loading Qwen."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from styleos.embeddings.config import (
    ResolutionQualityPilotConfig,
    load_resolution_quality_pilot_config,
)
from styleos.embeddings.contracts import DeterministicFakeEncoder
from styleos.embeddings.resolution_pilot import (
    ResolutionPilotPoolLimitExceeded,
    ResolutionPilotProduct,
    build_blinded_pool,
    evaluate_resolution_pilot,
    generate_image_matrix,
    generate_query_matrix,
    load_complete_judgments,
    load_matrix_artifact,
    resolution_pilot_sample_checksum,
    select_resolution_pilot_products,
    write_annotation_html,
    write_matrix_artifact,
)


def _config() -> ResolutionQualityPilotConfig:
    root = Path(__file__).resolve().parents[2]
    return load_resolution_quality_pilot_config(
        root / "configs/model-setup/qwen3-vl-resolution-quality-pilot-r1.json"
    )


def _vector(index: int) -> tuple[float, ...]:
    return tuple(1.0 if position == index else 0.0 for position in range(2048))


def _checksum_bytes(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def _checksum_text(value: str) -> str:
    return _checksum_bytes(value.encode("utf-8"))


def test_sample_is_balanced_deterministic_and_variant_free(tmp_path: Path) -> None:
    config = _config()
    catalog_path = tmp_path / "catalog.jsonl"
    eligible_path = tmp_path / "eligible.json"
    documents_path = tmp_path / "documents.jsonl"
    outcomes_path = tmp_path / "outcomes.json"
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    catalog_rows: list[dict[str, object]] = []
    document_rows: list[dict[str, object]] = []
    outcomes: list[dict[str, object]] = []
    canonical_ids: list[str] = []
    counter = 1
    for product_group in config.product_groups.values():
        for group_position in range(32):
            article_id = f"{counter:010d}"
            canonical_id = f"hm:{article_id}"
            product_code = f"{counter:07d}"
            document = f"Product {counter} metadata"
            image_bytes = f"image-{counter}".encode()
            image_path = image_dir / f"{article_id}.jpg"
            image_path.write_bytes(image_bytes)
            catalog_rows.append(
                {
                    "canonical_id": canonical_id,
                    "article_id": article_id,
                    "product_code": product_code,
                    "product_type_name": f"type-{group_position % 4}",
                    "product_group_name": product_group,
                }
            )
            document_rows.append(
                {
                    "canonical_id": canonical_id,
                    "document": document,
                    "checksum": _checksum_text(document),
                }
            )
            outcomes.append(
                {
                    "status": "success",
                    "canonical_id": canonical_id,
                    "byte_checksum": _checksum_bytes(image_bytes),
                }
            )
            canonical_ids.append(canonical_id)
            counter += 1
    catalog_path.write_text(
        "".join(json.dumps(row) + "\n" for row in catalog_rows), encoding="utf-8"
    )
    documents_path.write_text(
        "".join(json.dumps(row) + "\n" for row in document_rows), encoding="utf-8"
    )
    eligible_path.write_text(
        json.dumps({"canonical_ids": canonical_ids}), encoding="utf-8"
    )
    outcomes_path.write_text(json.dumps({"outcomes": outcomes}), encoding="utf-8")
    paths = {
        "catalog_path": catalog_path,
        "eligible_set_path": eligible_path,
        "metadata_documents_path": documents_path,
        "image_outcomes_path": outcomes_path,
        "image_dir": image_dir,
    }

    first = select_resolution_pilot_products(config=config, paths=paths)
    second = select_resolution_pilot_products(config=config, paths=paths)

    assert tuple(product.canonical_id for product in first) == tuple(
        product.canonical_id for product in second
    )
    assert len(first) == 180
    assert Counter(product.family for product in first) == {
        family: 30 for family in config.product_groups
    }
    assert len({product.product_code for product in first}) == 180


def test_blinded_pool_and_noninferiority_select_smallest_equal_condition(
    tmp_path: Path,
) -> None:
    config = _config()
    products = _products(20, tmp_path)
    sample_checksum = resolution_pilot_sample_checksum(
        products=products, project_root=tmp_path
    )
    query_vectors = tuple(_vector(index) for index in range(12))
    product_vectors = tuple(_vector(index) for index in range(20))
    write_matrix_artifact(
        output_dir=tmp_path,
        artifact_id="queries",
        row_ids=tuple(query.query_id for query in config.queries),
        vectors=query_vectors,
        lineage={
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "modality": "query",
        },
    )
    for budget in config.visual_token_budgets:
        write_matrix_artifact(
            output_dir=tmp_path,
            artifact_id=f"images-{budget}",
            row_ids=tuple(product.canonical_id for product in products),
            vectors=product_vectors,
            lineage={
                "pilot_config_id": config.config_id,
                "pilot_config_checksum": config.content_checksum,
                "sample_checksum": sample_checksum,
                "modality": "product_image",
                "visual_token_budget": budget,
            },
        )

    pool = build_blinded_pool(
        config=config, products=products, project_root=tmp_path, output_dir=tmp_path
    )
    rows = pool["rows"]
    assert isinstance(rows, list)
    assert len(rows) == 120
    assert all(
        not ({"condition_id", "rank", "score", "visual_token_budget"} & set(row))
        for row in rows
    )
    annotation_html = (tmp_path / "annotation.html").read_text(encoding="utf-8")
    assert "visual-256" not in annotation_html
    assert "visual_token_budget" not in annotation_html
    assert "join('\\n')+'\\n'" in annotation_html
    judgment_path = tmp_path / "judgments.jsonl"
    query_index = {query.query_id: index for index, query in enumerate(config.queries)}
    judgments = []
    for judgment_index, row in enumerate(rows):
        expected = f"hm:{query_index[row['query_id']]:010d}"
        judgments.append(
            {
                "judgment_id": f"judgment-{judgment_index}",
                "query_id": row["query_id"],
                "canonical_id": row["canonical_id"],
                "query_fit": 3 if row["canonical_id"] == expected else 0,
                "cannot_judge": False,
                "reviewer_id": "test-reviewer",
                "created_at": "2026-08-27T00:00:00Z",
                "supersedes": None,
            }
        )
    first = judgments[0]
    judgments.append(
        {
            **first,
            "judgment_id": "judgment-correction",
            "created_at": "2026-08-27T01:00:00Z",
            "supersedes": first["judgment_id"],
        }
    )
    judgment_path.write_text(
        "".join(json.dumps(row) + "\n" for row in judgments), encoding="utf-8"
    )
    complete = load_complete_judgments(
        config=config,
        pool_path=tmp_path / "blinded-pool.json",
        judgments_path=judgment_path,
    )
    assert len(complete) == len(rows)
    assert any(row.judgment_id == "judgment-correction" for row in complete)
    report = evaluate_resolution_pilot(
        config=config,
        hidden_rankings_path=tmp_path / "hidden-rankings.json",
        judgments=complete,
    )

    assert report["status"] == "selected"
    assert report["selected_visual_token_budget"] == 256
    comparisons = report["comparisons"]
    assert isinstance(comparisons, dict)
    assert comparisons["visual-256"]["eligible"] is True
    diagnostics = report["ranking_overlap_diagnostics"]
    assert isinstance(diagnostics, dict)
    assert diagnostics["visual-256"]["mean_jaccard_at_10"] == 1.0
    assert diagnostics["visual-256"]["mean_rbo_at_10_p_0_9"] == pytest.approx(1.0)


def test_pool_fails_closed_before_exceeding_human_load(tmp_path: Path) -> None:
    config = _config()
    products = _products(30, tmp_path)
    sample_checksum = resolution_pilot_sample_checksum(
        products=products, project_root=tmp_path
    )
    query_vectors = tuple(_vector(0) for _ in config.queries)
    write_matrix_artifact(
        output_dir=tmp_path,
        artifact_id="queries",
        row_ids=tuple(query.query_id for query in config.queries),
        vectors=query_vectors,
        lineage={
            "pilot_config_id": config.config_id,
            "pilot_config_checksum": config.content_checksum,
            "modality": "query",
        },
    )
    for condition_index, budget in enumerate(config.visual_token_budgets):
        vectors = tuple(
            _vector(
                0 if condition_index * 10 <= index < (condition_index + 1) * 10 else 1
            )
            for index in range(30)
        )
        write_matrix_artifact(
            output_dir=tmp_path,
            artifact_id=f"images-{budget}",
            row_ids=tuple(product.canonical_id for product in products),
            vectors=vectors,
            lineage={
                "pilot_config_id": config.config_id,
                "pilot_config_checksum": config.content_checksum,
                "sample_checksum": sample_checksum,
                "modality": "product_image",
                "visual_token_budget": budget,
            },
        )

    with pytest.raises(ResolutionPilotPoolLimitExceeded, match="360"):
        build_blinded_pool(
            config=config, products=products, project_root=tmp_path, output_dir=tmp_path
        )
    assert not (tmp_path / "blinded-pool.json").exists()


def test_fake_encoder_generates_query_and_image_artifacts(tmp_path: Path) -> None:
    config = _config()
    products = _products(180, tmp_path)
    encoder = DeterministicFakeEncoder()
    sample_checksum = resolution_pilot_sample_checksum(
        products=products, project_root=tmp_path
    )

    query_manifest = generate_query_matrix(
        config=config, encoder=encoder, output_dir=tmp_path
    )
    image_manifest = generate_image_matrix(
        config=config,
        products=products,
        encoder=encoder,
        visual_token_budget=256,
        sample_checksum=sample_checksum,
        output_dir=tmp_path,
    )

    assert query_manifest["row_count"] == 12
    assert image_manifest["row_count"] == 180
    assert (
        load_matrix_artifact(output_dir=tmp_path, artifact_id="images-256").manifest[
            "lineage"
        ]
        == image_manifest["lineage"]
    )


def test_annotation_page_preloads_reusable_judgment_history(tmp_path: Path) -> None:
    pool = {
        "pool_checksum": "sha256:corrected",
        "rows": [
            {
                "query_id": "query-1",
                "query_text": "A query",
                "canonical_id": "hm:0000000001",
                "image_path": "/image.jpg",
                "document": "Product: Shirt",
            },
            {
                "query_id": "query-1",
                "query_text": "A query",
                "canonical_id": "hm:0000000002",
                "image_path": "/image-2.jpg",
                "document": "Product: Trousers",
            },
        ],
    }
    history = (
        {
            "judgment_id": "judgment-1",
            "query_id": "query-1",
            "canonical_id": "hm:0000000001",
            "query_fit": 3,
            "cannot_judge": False,
            "reviewer_id": "test-reviewer",
            "created_at": "2026-08-28T00:00:00Z",
            "supersedes": None,
            "confidence": None,
            "comment": None,
        },
    )

    write_annotation_html(tmp_path / "annotation.html", pool, initial_history=history)

    html = (tmp_path / "annotation.html").read_text(encoding="utf-8")
    assert 'const initialHistory=[{"judgment_id":"judgment-1"' in html
    assert "const firstPending=rows.findIndex" in html
    assert "initialHistory.at(-1)?.reviewer_id" in html


def _products(count: int, root: Path) -> tuple[ResolutionPilotProduct, ...]:
    return tuple(
        ResolutionPilotProduct(
            family="upper_body",
            canonical_id=f"hm:{index:010d}",
            article_id=f"{index:010d}",
            product_code=f"{index:07d}",
            product_type_name="T-shirt",
            product_group_name="Garment Upper body",
            document=f"Product {index}",
            document_checksum=_checksum_text(f"Product {index}"),
            image_path=root / f"{index:010d}.jpg",
            image_checksum="sha256:" + "a" * 64,
        )
        for index in range(count)
    )
