"""Tests for the exact r1 metadata document template."""

from __future__ import annotations

import pytest

from styleos.catalog.contracts import CanonicalProduct
from styleos.catalog.metadata import (
    METADATA_VARIANTS,
    InvalidMetadataDocument,
    render_metadata_document,
    render_metadata_variant,
)


def _product(**overrides: object) -> CanonicalProduct:
    values: dict[str, object] = {
        "canonical_id": "hm:0012345001",
        "source_key": "hm",
        "source_revision": "r1",
        "source_order": 0,
        "article_id": "0012345001",
        "product_code": "0012345",
        "product_name": "  Linen\nshirt ",
        "product_type_name": "Shirt",
        "product_group_name": "Garment Upper body",
        "graphical_appearance_name": None,
        "colour_group_name": "Blue",
        "perceived_colour_value_name": None,
        "perceived_colour_master_name": None,
        "department_name": None,
        "index_name": "Menswear",
        "index_group_name": "Menswear",
        "section_name": None,
        "garment_group_name": None,
        "detail_description": "Soft\tlinen  for summer.",
        "main_image_reference": "https://example.test/001/0012345001.jpg",
        "raw_metadata_checksum": "sha256:" + "0" * 64,
    }
    values.update(overrides)
    return CanonicalProduct(**values)  # type: ignore[arg-type]


def test_renderer_uses_only_source_metadata_with_fixed_order() -> None:
    document = render_metadata_document(_product())

    assert document.document == (
        "Product: Linen shirt\n"
        "Product type: Shirt\n"
        "Product group: Garment Upper body\n"
        "Color: Blue\n"
        "Description: Soft linen for summer."
    )
    assert document.fields_used == (
        "product_name",
        "product_type_name",
        "product_group_name",
        "colour_group_name",
        "detail_description",
    )
    assert "H&M" not in document.document
    assert "0012345" not in document.document


def test_renderer_only_truncates_description_to_fixed_limit() -> None:
    document = render_metadata_document(_product(detail_description="x" * 2_000))

    assert len(document.document) == 1500
    assert document.was_truncated
    assert document.document.startswith("Product: Linen shirt")


def test_renderer_rejects_document_without_product_or_type() -> None:
    with pytest.raises(InvalidMetadataDocument):
        render_metadata_document(_product(product_name=None, product_type_name=None))


def test_candidate_variants_are_source_only_and_exclude_department() -> None:
    product = _product(
        department_name="Internal merchandising label",
        section_name="Contemporary Smart",
        garment_group_name="Dressed",
        graphical_appearance_name="Solid",
        perceived_colour_master_name="Blue",
        perceived_colour_value_name="Dark",
    )

    assert METADATA_VARIANTS == ("source_complete", "compact_core", "compact_context")
    complete = render_metadata_variant(product, "source_complete")
    core = render_metadata_variant(product, "compact_core")
    context = render_metadata_variant(product, "compact_context")

    assert "Internal merchandising label" not in complete.document
    assert "Department:" not in complete.document
    assert "Product: Linen shirt" in complete.document
    assert "Product:" not in core.document
    assert "Section:" not in core.document
    assert "Section: Contemporary Smart" in context.document
    assert "Description: Soft linen for summer." in core.document


def test_candidate_variant_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown metadata variant"):
        render_metadata_variant(_product(), "unknown")
