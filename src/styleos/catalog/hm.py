"""Pure local H&M CSV reader and article-level canonical catalogue builder."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from styleos.catalog.contracts import (
    CanonicalCatalog,
    CanonicalProduct,
    CatalogExclusion,
    normalized_optional,
)

_REQUIRED_COLUMNS = frozenset({"article_id", "product_code", "index_group_name"})
_OPTIONAL_COLUMNS = (
    "prod_name",
    "product_type_name",
    "product_group_name",
    "graphical_appearance_name",
    "colour_group_name",
    "perceived_colour_value_name",
    "perceived_colour_master_name",
    "department_name",
    "index_name",
    "section_name",
    "garment_group_name",
    "detail_desc",
)


class HmCatalogError(ValueError):
    """Raised when a local H&M source cannot satisfy the pinned contract."""


@dataclass(frozen=True, slots=True)
class HmCatalogConfig:
    """The exact source revision and local image URL policy for H&M r1."""

    source_revision: str
    image_url_template: str
    source_key: str = "hm"

    def __post_init__(self) -> None:
        if self.source_key != "hm":
            raise ValueError("H&M canonical IDs require source_key hm")
        if not self.source_revision.strip():
            raise ValueError("source_revision must be non-empty")
        if "{article_id}" not in self.image_url_template:
            raise ValueError("image_url_template must contain {article_id}")
        if "{article_id_prefix}" not in self.image_url_template:
            raise ValueError("image_url_template must contain {article_id_prefix}")


def build_hm_catalog(
    rows: Iterable[Mapping[str, str | None]], config: HmCatalogConfig
) -> CanonicalCatalog:
    """Filter exact Menswear rows and preserve every article/colorway identity."""

    products: list[CanonicalProduct] = []
    exclusions: list[CatalogExclusion] = []
    seen_article_ids: set[str] = set()
    for source_order, raw in enumerate(rows):
        row = {str(key): value for key, value in raw.items()}
        article_id = normalized_optional(row.get("article_id"))
        index_group_name = normalized_optional(row.get("index_group_name"))
        if index_group_name != "Menswear":
            exclusions.append(
                CatalogExclusion(source_order, article_id, "outside_menswear_scope")
            )
            continue
        product_code = normalized_optional(row.get("product_code"))
        if article_id is None or product_code is None:
            exclusions.append(
                CatalogExclusion(source_order, article_id, "required_identity_missing")
            )
            continue
        if article_id in seen_article_ids:
            exclusions.append(
                CatalogExclusion(source_order, article_id, "duplicate_article_id")
            )
            continue
        seen_article_ids.add(article_id)
        products.append(_canonical_product(row, source_order, article_id, product_code, config))
    return CanonicalCatalog(tuple(products), tuple(exclusions))


def read_hm_articles(path: Path) -> tuple[Mapping[str, str | None], ...]:
    """Read a local CSV without fetching data or coercing identity strings."""

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = frozenset(reader.fieldnames or ())
        missing = sorted(_REQUIRED_COLUMNS - headers)
        if missing:
            raise HmCatalogError(f"H&M CSV missing required columns: {', '.join(missing)}")
        return tuple({key: value for key, value in row.items()} for row in reader)


def build_hm_catalog_from_csv(path: Path, config: HmCatalogConfig) -> CanonicalCatalog:
    """Build the catalogue from an already available local H&M metadata file."""

    return build_hm_catalog(read_hm_articles(path), config)


def _canonical_product(
    row: Mapping[str, str | None],
    source_order: int,
    article_id: str,
    product_code: str,
    config: HmCatalogConfig,
) -> CanonicalProduct:
    raw_bytes = json.dumps(
        {key: row.get(key) for key in sorted(row)},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    optional = {name: normalized_optional(row.get(name)) for name in _OPTIONAL_COLUMNS}
    return CanonicalProduct(
        canonical_id=f"hm:{article_id}",
        source_key=config.source_key,
        source_revision=config.source_revision,
        source_order=source_order,
        article_id=article_id,
        product_code=product_code,
        product_name=optional["prod_name"],
        product_type_name=optional["product_type_name"],
        product_group_name=optional["product_group_name"],
        graphical_appearance_name=optional["graphical_appearance_name"],
        colour_group_name=optional["colour_group_name"],
        perceived_colour_value_name=optional["perceived_colour_value_name"],
        perceived_colour_master_name=optional["perceived_colour_master_name"],
        department_name=optional["department_name"],
        index_name=optional["index_name"],
        index_group_name="Menswear",
        section_name=optional["section_name"],
        garment_group_name=optional["garment_group_name"],
        detail_description=optional["detail_desc"],
        main_image_reference=config.image_url_template.format(
            article_id=article_id,
            article_id_prefix=article_id[:3],
        ),
        raw_metadata_checksum=f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}",
    )
