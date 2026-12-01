"""Immutable canonical contracts for article-level H&M retrieval."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType


def normalized_optional(value: str | None) -> str | None:
    """Trim source strings while preserving absent values as ``None``."""

    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


@dataclass(frozen=True, slots=True)
class CanonicalProduct:
    """One retrievable H&M article/colorway, independent of acquisition state."""

    canonical_id: str
    source_key: str
    source_revision: str
    source_order: int
    article_id: str
    product_code: str
    product_name: str | None
    product_type_name: str | None
    product_group_name: str | None
    graphical_appearance_name: str | None
    colour_group_name: str | None
    perceived_colour_value_name: str | None
    perceived_colour_master_name: str | None
    department_name: str | None
    index_name: str | None
    index_group_name: str
    section_name: str | None
    garment_group_name: str | None
    detail_description: str | None
    main_image_reference: str
    raw_metadata_checksum: str

    def __post_init__(self) -> None:
        for field_name in (
            "canonical_id",
            "source_key",
            "source_revision",
            "article_id",
            "product_code",
            "index_group_name",
            "main_image_reference",
            "raw_metadata_checksum",
        ):
            value = getattr(self, field_name)
            if not value or not value.strip():
                raise ValueError(f"{field_name} must be non-empty")
        if self.source_order < 0:
            raise ValueError("source_order must be non-negative")
        if self.canonical_id != f"hm:{self.article_id}":
            raise ValueError("canonical_id must be hm:{article_id}")
        if self.index_group_name != "Menswear":
            raise ValueError("canonical products must have index_group_name Menswear")

    def as_json(self) -> Mapping[str, object]:
        """Return a detached JSON-safe representation in contract field order."""

        return MappingProxyType(asdict(self))


@dataclass(frozen=True, slots=True)
class CatalogExclusion:
    """Deterministic classification for a source row omitted from the catalogue."""

    source_order: int
    source_id: str | None
    reason: str

    def __post_init__(self) -> None:
        if self.source_order < 0:
            raise ValueError("source_order must be non-negative")
        if not self.reason.strip():
            raise ValueError("reason must be non-empty")


@dataclass(frozen=True, slots=True)
class CanonicalCatalog:
    """Ordered canonical products plus exhaustive source-row exclusions."""

    products: tuple[CanonicalProduct, ...]
    exclusions: tuple[CatalogExclusion, ...]

    def __post_init__(self) -> None:
        ids = tuple(product.canonical_id for product in self.products)
        if len(set(ids)) != len(ids):
            raise ValueError("canonical product IDs must be unique")
        orders = tuple(product.source_order for product in self.products)
        if orders != tuple(sorted(orders)):
            raise ValueError("canonical products must retain ascending source order")
        classified_orders = orders + tuple(item.source_order for item in self.exclusions)
        if len(set(classified_orders)) != len(classified_orders):
            raise ValueError("every source row must be classified exactly once")
