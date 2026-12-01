"""Tests for explicit retrieval-use-case admission."""

from __future__ import annotations

from dataclasses import replace

import pytest

from styleos.catalog.admission import (
    RetrievalAdmissionError,
    apply_retrieval_admission,
)
from styleos.catalog.contracts import CanonicalProduct


def _product(article_id: str, product_group: str) -> CanonicalProduct:
    return CanonicalProduct(
        canonical_id=f"hm:{article_id}",
        source_key="hm-fashion-recommendations",
        source_revision="r1",
        source_order=int(article_id),
        article_id=article_id,
        product_code=article_id[:-3],
        product_name="Product",
        product_type_name="Type",
        product_group_name=product_group,
        graphical_appearance_name="Solid",
        colour_group_name="Black",
        perceived_colour_value_name="Dark",
        perceived_colour_master_name="Black",
        department_name="Department",
        index_name="Menswear",
        index_group_name="Menswear",
        section_name="Men",
        garment_group_name="Garment",
        detail_description="Description",
        main_image_reference=f"images/{article_id}.jpg",
        raw_metadata_checksum="sha256:" + "a" * 64,
    )


def test_admission_excludes_only_exact_product_group_and_preserves_order() -> None:
    shirt = _product("0000000001", "Garment Upper body")
    underwear = _product("0000000002", "Underwear")
    swimwear = _product("0000000003", "Swimwear")

    result = apply_retrieval_admission(
        products=(shirt, underwear, swimwear),
        upstream_eligible_ids=(
            swimwear.canonical_id,
            underwear.canonical_id,
            shirt.canonical_id,
        ),
        excluded_product_groups=("Underwear",),
    )

    assert result.admitted_ids == (swimwear.canonical_id, shirt.canonical_id)
    assert [dict(item) for item in result.exclusions] == [
        {
            "canonical_id": underwear.canonical_id,
            "reason": "excluded_product_group",
            "source_field": "product_group_name",
            "source_value": "Underwear",
        }
    ]


def test_admission_does_not_infer_scope_from_section_text() -> None:
    swimwear = replace(_product("0000000003", "Swimwear"), section_name="Men Underwear")

    result = apply_retrieval_admission(
        products=(swimwear,),
        upstream_eligible_ids=(swimwear.canonical_id,),
        excluded_product_groups=("Underwear",),
    )

    assert result.admitted_ids == (swimwear.canonical_id,)
    assert result.exclusions == ()


def test_admission_rejects_unknown_upstream_product() -> None:
    with pytest.raises(RetrievalAdmissionError, match="contains unknown products"):
        apply_retrieval_admission(
            products=(_product("0000000001", "Garment Upper body"),),
            upstream_eligible_ids=("hm:9999999999",),
            excluded_product_groups=("Underwear",),
        )
