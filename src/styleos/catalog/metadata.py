"""Deterministic source-metadata documents for text retrieval."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from styleos.catalog.contracts import CanonicalProduct

_FIELDS: tuple[tuple[str, str], ...] = (
    ("Product", "product_name"),
    ("Product type", "product_type_name"),
    ("Product group", "product_group_name"),
    ("Color", "colour_group_name"),
    ("Perceived color", "perceived_colour_value_name"),
    ("Master color", "perceived_colour_master_name"),
    ("Pattern or appearance", "graphical_appearance_name"),
    ("Department", "department_name"),
    ("Section", "section_name"),
    ("Garment group", "garment_group_name"),
)
_DESCRIPTION_LABEL = "Description"
_MAX_CHARACTERS = 1500

# These candidates deliberately reuse source attributes only.  They differ in the
# *selection and wording* of information, not in any inferred fashion labels.
METADATA_VARIANTS: tuple[str, ...] = (
    "source_complete",
    "compact_core",
    "compact_context",
)

_CANDIDATE_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    # The broadest useful source-only representation.  Department is intentionally
    # absent: its H&M values mix product semantics with internal/operational labels.
    "source_complete": (
        ("Product", "product_name"),
        ("Product type", "product_type_name"),
        ("Product group", "product_group_name"),
        ("Color", "colour_group_name"),
        ("Perceived color", "perceived_colour_value_name"),
        ("Master color", "perceived_colour_master_name"),
        ("Pattern or appearance", "graphical_appearance_name"),
        ("Section", "section_name"),
        ("Garment group", "garment_group_name"),
    ),
    # The smallest source-only document expected to complement image retrieval.
    "compact_core": (
        ("Type", "product_type_name"),
        ("Category", "product_group_name"),
        ("Color", "colour_group_name"),
        ("Color family", "perceived_colour_master_name"),
        ("Color tone", "perceived_colour_value_name"),
        ("Appearance", "graphical_appearance_name"),
    ),
    # Same semantic nucleus plus the two source taxonomies whose value will be
    # measured, rather than assumed.  They are never rewritten as cultural labels.
    "compact_context": (
        ("Type", "product_type_name"),
        ("Category", "product_group_name"),
        ("Color", "colour_group_name"),
        ("Color family", "perceived_colour_master_name"),
        ("Color tone", "perceived_colour_value_name"),
        ("Appearance", "graphical_appearance_name"),
        ("Section", "section_name"),
        ("Garment group", "garment_group_name"),
    ),
}


@dataclass(frozen=True, slots=True)
class MetadataDocument:
    """A rendered text document with explicit provenance and truncation state."""

    canonical_id: str
    document: str
    fields_used: tuple[str, ...]
    was_truncated: bool
    checksum: str


class InvalidMetadataDocument(ValueError):
    """Raised when source metadata cannot form a minimally meaningful document."""


def render_metadata_document(product: CanonicalProduct) -> MetadataDocument:
    """Render only normalized source fields under the fixed r1 template."""

    values = [
        (label, _collapse_whitespace(getattr(product, field)), field)
        for label, field in _FIELDS
    ]
    non_empty = [
        (label, value, field) for label, value, field in values if value is not None
    ]
    has_product_identity = any(
        field in {"product_name", "product_type_name"} for _, _, field in non_empty
    )
    if not has_product_identity:
        raise InvalidMetadataDocument("Product and Product type cannot both be empty")

    lines = [f"{label}: {value}" for label, value, _ in non_empty]
    fields_used = [field for _, _, field in non_empty]
    description = _collapse_whitespace(product.detail_description)
    was_truncated = False
    if description is not None:
        prefix = f"{_DESCRIPTION_LABEL}: "
        candidate = "\n".join((*lines, f"{prefix}{description}"))
        if len(candidate) > _MAX_CHARACTERS:
            available = _MAX_CHARACTERS - len("\n".join(lines)) - 1 - len(prefix)
            if available <= 0:
                raise InvalidMetadataDocument(
                    "fixed metadata fields exceed document limit"
                )
            description = description[:available]
            was_truncated = True
        lines.append(f"{prefix}{description}")
        fields_used.append("detail_description")
    document = "\n".join(lines)
    if len(document) > _MAX_CHARACTERS:
        raise AssertionError("metadata document exceeded fixed character limit")
    return MetadataDocument(
        canonical_id=product.canonical_id,
        document=document,
        fields_used=tuple(fields_used),
        was_truncated=was_truncated,
        checksum=f"sha256:{hashlib.sha256(document.encode('utf-8')).hexdigest()}",
    )


def render_metadata_variant(
    product: CanonicalProduct, variant: str
) -> MetadataDocument:
    """Render one r2 candidate document for the metadata representation study.

    ``render_metadata_document`` remains the immutable r1 renderer used by past
    artifacts.  Candidate documents are intentionally separate so the experiment
    cannot silently rewrite historical inputs or their checksums.
    """

    try:
        fields = _CANDIDATE_FIELDS[variant]
    except KeyError as error:
        raise ValueError(f"unknown metadata variant: {variant}") from error

    values = [
        (label, _collapse_whitespace(getattr(product, field)), field)
        for label, field in fields
    ]
    non_empty = [
        (label, value, field) for label, value, field in values if value is not None
    ]
    if not any(field == "product_type_name" for _, _, field in non_empty):
        raise InvalidMetadataDocument("Product type cannot be empty")

    lines = [f"{label}: {value}" for label, value, _ in non_empty]
    fields_used = [field for _, _, field in non_empty]
    description = _collapse_whitespace(product.detail_description)
    was_truncated = False
    if description is not None:
        prefix = f"{_DESCRIPTION_LABEL}: "
        candidate = "\n".join((*lines, f"{prefix}{description}"))
        if len(candidate) > _MAX_CHARACTERS:
            available = _MAX_CHARACTERS - len("\n".join(lines)) - 1 - len(prefix)
            if available <= 0:
                raise InvalidMetadataDocument(
                    "fixed metadata fields exceed document limit"
                )
            description = description[:available]
            was_truncated = True
        lines.append(f"{prefix}{description}")
        fields_used.append("detail_description")
    document = "\n".join(lines)
    if len(document) > _MAX_CHARACTERS:
        raise AssertionError("metadata document exceeded fixed character limit")
    return MetadataDocument(
        canonical_id=product.canonical_id,
        document=document,
        fields_used=tuple(fields_used),
        was_truncated=was_truncated,
        checksum=f"sha256:{hashlib.sha256(document.encode('utf-8')).hexdigest()}",
    )


def _collapse_whitespace(value: str | None) -> str | None:
    if value is None:
        return None
    collapsed = " ".join(value.split())
    return collapsed or None
