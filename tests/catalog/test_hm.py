"""Tests for deterministic article-level H&M canonicalization."""

from __future__ import annotations

import pytest

from styleos.catalog.hm import HmCatalogConfig, build_hm_catalog


@pytest.fixture
def config() -> HmCatalogConfig:
    return HmCatalogConfig(
        source_revision="source-r1",
        image_url_template="https://example.test/images/{article_id_prefix}/{article_id}.jpg",
    )


def test_menswear_articles_keep_colorway_identity_and_leading_zeroes(
    config: HmCatalogConfig,
) -> None:
    catalog = build_hm_catalog(
        (
            {
                "article_id": "0012345001",
                "product_code": "0012345",
                "index_group_name": "Menswear",
                "prod_name": "  Linen shirt  ",
                "detail_desc": "  Blue\nlinen  ",
            },
            {
                "article_id": "0012345002",
                "product_code": "0012345",
                "index_group_name": "Menswear",
                "prod_name": "Linen shirt",
            },
        ),
        config,
    )

    assert [item.canonical_id for item in catalog.products] == [
        "hm:0012345001",
        "hm:0012345002",
    ]
    assert catalog.products[0].product_code == "0012345"
    assert catalog.products[0].product_name == "Linen shirt"
    assert catalog.products[0].detail_description == "Blue\nlinen"
    assert catalog.products[0].main_image_reference.endswith("001/0012345001.jpg")


def test_scope_missing_identity_and_duplicate_rows_are_classified_once(
    config: HmCatalogConfig,
) -> None:
    catalog = build_hm_catalog(
        (
            {"article_id": "1", "product_code": "p1", "index_group_name": "Ladieswear"},
            {"article_id": "2", "product_code": "", "index_group_name": "Menswear"},
            {"article_id": "3", "product_code": "p3", "index_group_name": "Menswear"},
            {"article_id": "3", "product_code": "p4", "index_group_name": "Menswear"},
        ),
        config,
    )

    assert [item.canonical_id for item in catalog.products] == ["hm:3"]
    assert [item.reason for item in catalog.exclusions] == [
        "outside_menswear_scope",
        "required_identity_missing",
        "duplicate_article_id",
    ]
    assert {item.source_order for item in catalog.products} | {
        item.source_order for item in catalog.exclusions
    } == {0, 1, 2, 3}


def test_invalid_image_template_is_rejected() -> None:
    with pytest.raises(ValueError, match="article_id_prefix"):
        HmCatalogConfig("r1", "https://example.test/{article_id}.jpg")
