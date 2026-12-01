"""Deterministic use-case admission over an already valid canonical catalogue."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from styleos.catalog.contracts import CanonicalProduct
from styleos.configuration import FrozenConfig, load_frozen_config


class RetrievalAdmissionError(ValueError):
    """Raised when a retrieval-admission policy or its inputs are inconsistent."""


@dataclass(frozen=True, slots=True)
class RetrievalAdmissionPolicy:
    """Frozen policy separating source validity from product-use-case scope."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    catalog_path: PurePosixPath
    eligible_set_path: PurePosixPath
    output_dir: PurePosixPath
    excluded_product_groups: tuple[str, ...]
    rationale: str

    def __post_init__(self) -> None:
        if self.schema_version != "1" or self.state != "frozen":
            raise RetrievalAdmissionError(
                "admission policy must be schema 1 and frozen"
            )
        if not self.revision.strip() or not self.rationale.strip():
            raise RetrievalAdmissionError("policy revision and rationale are required")
        if not self.excluded_product_groups:
            raise RetrievalAdmissionError("at least one product group must be excluded")
        if any(not value.strip() for value in self.excluded_product_groups):
            raise RetrievalAdmissionError("excluded product groups must be non-empty")
        if (
            tuple(sorted(set(self.excluded_product_groups)))
            != self.excluded_product_groups
        ):
            raise RetrievalAdmissionError(
                "excluded product groups must be sorted and unique"
            )
        for field_name in ("catalog_path", "eligible_set_path", "output_dir"):
            value = getattr(self, field_name)
            if value.is_absolute() or ".." in value.parts:
                raise RetrievalAdmissionError(
                    f"{field_name} must be a safe relative path"
                )

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> RetrievalAdmissionPolicy:
        payload = config.payload
        groups = payload.get("excluded_product_groups")
        if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
            raise RetrievalAdmissionError("excluded_product_groups must be a list")
        if not all(isinstance(value, str) for value in groups):
            raise RetrievalAdmissionError("excluded product groups must be strings")
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_required_string(payload, "revision"),
            catalog_path=PurePosixPath(_required_string(payload, "catalog_path")),
            eligible_set_path=PurePosixPath(
                _required_string(payload, "eligible_set_path")
            ),
            output_dir=PurePosixPath(_required_string(payload, "output_dir")),
            excluded_product_groups=tuple(groups),
            rationale=_required_string(payload, "rationale"),
        )

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                field_name: root / Path(str(getattr(self, field_name)))
                for field_name in ("catalog_path", "eligible_set_path", "output_dir")
            }
        )


@dataclass(frozen=True, slots=True)
class RetrievalAdmissionResult:
    """Ordered admitted IDs plus exhaustive policy exclusions."""

    admitted_ids: tuple[str, ...]
    exclusions: tuple[Mapping[str, str], ...]
    upstream_set_checksum: str


def load_retrieval_admission_policy(path: Path) -> RetrievalAdmissionPolicy:
    """Load a checksum-protected retrieval-admission policy."""

    return RetrievalAdmissionPolicy.from_frozen(load_frozen_config(path))


def apply_retrieval_admission(
    *,
    products: Sequence[CanonicalProduct],
    upstream_eligible_ids: Sequence[str],
    excluded_product_groups: Sequence[str],
) -> RetrievalAdmissionResult:
    """Filter eligible products by exact source taxonomy while preserving order."""

    upstream_ids = tuple(upstream_eligible_ids)
    if not upstream_ids or len(set(upstream_ids)) != len(upstream_ids):
        raise RetrievalAdmissionError(
            "upstream eligible IDs must be non-empty and unique"
        )
    product_by_id = {product.canonical_id: product for product in products}
    if len(product_by_id) != len(products):
        raise RetrievalAdmissionError("canonical catalogue contains duplicate IDs")
    missing = set(upstream_ids) - set(product_by_id)
    if missing:
        raise RetrievalAdmissionError("upstream eligible set contains unknown products")
    excluded_groups = frozenset(excluded_product_groups)
    if not excluded_groups:
        raise RetrievalAdmissionError("excluded product groups cannot be empty")

    admitted_ids: list[str] = []
    exclusions: list[Mapping[str, str]] = []
    for canonical_id in upstream_ids:
        product = product_by_id[canonical_id]
        product_group = product.product_group_name
        if product_group in excluded_groups:
            assert product_group is not None
            exclusions.append(
                MappingProxyType(
                    {
                        "canonical_id": canonical_id,
                        "reason": "excluded_product_group",
                        "source_field": "product_group_name",
                        "source_value": product_group,
                    }
                )
            )
        else:
            admitted_ids.append(canonical_id)

    if len(admitted_ids) + len(exclusions) != len(upstream_ids):
        raise AssertionError("every upstream product must be classified exactly once")
    return RetrievalAdmissionResult(
        admitted_ids=tuple(admitted_ids),
        exclusions=tuple(exclusions),
        upstream_set_checksum=_checksum(upstream_ids),
    )


def _required_string(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RetrievalAdmissionError(f"{key} must be a non-empty string")
    return value


def _checksum(value: object) -> str:
    rendered = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(rendered).hexdigest()}"
