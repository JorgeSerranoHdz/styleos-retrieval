"""Tests for the pre-model text-only retrieval pilot contract."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from styleos.catalog.contracts import CanonicalProduct
from styleos.catalog.hm import HmCatalogConfig, build_hm_catalog
from styleos.embeddings.contracts import DeterministicFakeEncoder
from styleos.embeddings.text_retrieval_pilot import (
    TextRetrievalPilotError,
    build_text_pilot_judgment_pool,
    evaluate_text_pilot_judgments,
    load_text_pilot_sample,
    load_text_retrieval_pilot_config,
    run_text_retrieval_pilot,
    select_text_pilot_products,
    write_text_pilot_annotation_html,
    write_text_pilot_matrix,
    write_text_pilot_sample,
)


def _config():  # type: ignore[no-untyped-def]
    root = Path(__file__).resolve().parents[2]
    return load_text_retrieval_pilot_config(
        root / "configs/evaluation/hm-menswear-text-retrieval-pilot-r1.json"
    )


@pytest.fixture
def pilot_products(tmp_path: Path) -> tuple[CanonicalProduct, ...]:
    config = _config()
    groups = {
        "upper_body": "Garment Upper body",
        "lower_body": "Garment Lower body",
        "accessories": "Accessories",
        "footwear": "Shoes",
        "socks": "Socks & Tights",
        "swimwear": "Swimwear",
        "nightwear": "Nightwear",
        "other": "Other",
    }
    source = []
    for stratum, quota in config.sample_quotas.items():
        for number in range(quota + 1):
            code = f"{stratum}-{number}"
            for colour in ("Blue", "Black"):
                source.append(
                    {
                        "index_group_name": "Menswear",
                        "article_id": f"{code}-{colour}",
                        "product_code": code,
                        "product_group_name": groups[stratum],
                        "product_type_name": stratum,
                        "colour_group_name": colour,
                        "detail_desc": f"Synthetic sample {code}",
                    }
                )
    source.append(
        source[0] | {"article_id": "excluded", "product_group_name": "Underwear"}
    )
    catalog = build_hm_catalog(
        source,
        HmCatalogConfig(
            "synthetic", "https://example.test/{article_id_prefix}/{article_id}"
        ),
    )
    paths = config.resolve_paths(tmp_path)
    paths["catalog_path"].parent.mkdir(parents=True)
    paths["catalog_path"].write_text(
        "".join(json.dumps(dict(p.as_json())) + "\n" for p in catalog.products)
    )
    paths["retrieval_set_path"].write_text(
        json.dumps(
            {
                "set_kind": "retrieval_admitted_products",
                "canonical_ids": [
                    p.canonical_id
                    for p in catalog.products
                    if p.product_group_name != "Underwear"
                ],
            }
        )
    )
    return select_text_pilot_products(config=config, paths=paths)


def test_text_pilot_selects_exact_underwear_free_600_product_code_sample(
    tmp_path: Path,
    pilot_products: tuple[CanonicalProduct, ...],
) -> None:
    config = _config()
    products = pilot_products

    assert len(products) == 600
    assert len({product.canonical_id for product in products}) == 600
    assert len({product.product_code for product in products}) == 600
    assert all(product.product_group_name != "Underwear" for product in products)

    manifest = write_text_pilot_sample(
        config=config, products=products, output_dir=tmp_path
    )
    rows = (tmp_path / "sample.jsonl").read_text(encoding="utf-8").splitlines()
    assert manifest["product_count"] == 600
    assert len(rows) == 600
    assert all("Department:" not in row for row in rows)
    assert all('"metadata_variant":"compact_core"' not in row for row in rows)


def test_draft_pilot_cannot_be_executed_until_human_freeze() -> None:
    with pytest.raises(TextRetrievalPilotError, match="approved frozen"):
        replace(_config(), state="draft").require_frozen()


def test_text_pilot_rejects_changed_sample_size() -> None:
    config = _config()
    with pytest.raises(TextRetrievalPilotError, match="600"):
        replace(config, sample_quotas={"upper_body": 599})


def test_text_pilot_runs_with_fake_encoder_and_reports_only_structural_metrics(
    tmp_path: Path,
    pilot_products: tuple[CanonicalProduct, ...],
) -> None:
    draft = _config()
    products = pilot_products
    write_text_pilot_sample(config=draft, products=products, output_dir=tmp_path)
    rows = load_text_pilot_sample(config=draft, output_dir=tmp_path)

    rankings, report = run_text_retrieval_pilot(
        config=replace(draft, state="frozen"),
        rows=rows,
        encoder=DeterministicFakeEncoder(),
    )

    ranking_rows = rankings["rankings"]
    assert isinstance(ranking_rows, list)
    assert len(ranking_rows) == 16
    assert report["structural_query_count"] == 8
    assert report["human_judgment_pairs_required"] == 80

    frozen = replace(draft, state="frozen")
    pool = build_text_pilot_judgment_pool(config=frozen, rows=rows, rankings=rankings)
    pool_rows = pool["rows"]
    assert isinstance(pool_rows, list)
    assert len(pool_rows) == 80
    write_text_pilot_annotation_html(tmp_path / "annotation.html", pool)
    annotation = (tmp_path / "annotation.html").read_text(encoding="utf-8")
    assert "El sistema de origen no se muestra" in annotation
    assert "text-pilot-judgments.jsonl" in annotation

    events = []
    for ranking in ranking_rows:
        if ranking["evaluation_kind"] != "judged":
            continue
        for position, canonical_id in enumerate(ranking["canonical_ids"]):
            events.append(
                {
                    "judgment_id": f"{ranking['query_id']}-{position}",
                    "query_id": ranking["query_id"],
                    "canonical_id": canonical_id,
                    "query_fit": 3,
                    "cannot_judge": False,
                    "reviewer_id": "tester",
                    "created_at": "2026-08-28T00:00:00+00:00",
                    "supersedes": None,
                }
            )
    judgments_path = tmp_path / "judgments.jsonl"
    judgments_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    human = evaluate_text_pilot_judgments(
        config=frozen, rankings=rankings, judgments_path=judgments_path
    )
    assert human["final_judgment_count"] == 80
    aggregate = human["aggregate"]
    assert isinstance(aggregate, dict)
    assert aggregate["ndcg_at_10"] == 1.0

    vectors = DeterministicFakeEncoder().encode_queries(["one", "two"])
    matrix = write_text_pilot_matrix(
        output_dir=tmp_path,
        artifact_id="test-vectors",
        row_ids=["one", "two"],
        vectors=vectors,
        lineage={"modality": "query"},
    )
    assert matrix["row_count"] == 2
    assert (tmp_path / "matrices" / "test-vectors.f32").is_file()
