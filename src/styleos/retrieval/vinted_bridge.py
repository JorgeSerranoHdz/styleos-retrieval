"""Offline bridge translating StyleOS plans and constraints into native Vinted search specs."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

from styleos.retrieval.constraints import QueryConstraints

_STOPWORDS_SEARCH = re.compile(
    r"\b(?:men'?s|man|with|and|for|a|an|the|in|style|look|wearing)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class VintedSearchSpec:
    """Native Vinted catalog search link and filter summary for user-driven browsing."""

    label: str
    search_text: str
    price_to_eur: float | None
    price_from_eur: float | None
    color_hint: str | None
    category_hint: str | None
    excluded_notes: tuple[str, ...]
    vinted_url: str


def _compact_search_text(description: str, *, max_words: int = 8) -> str:
    cleaned = _STOPWORDS_SEARCH.sub(" ", description)
    words = re.findall(r"[A-Za-z0-9À-ÿ-]+", cleaned)
    return " ".join(words[:max_words]) if words else description.strip()


def _format_price(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.2f}"


def _build_url(
    domain: str,
    search_text: str,
    constraints: QueryConstraints,
) -> str:
    params: list[tuple[str, str]] = [("search_text", search_text)]
    if constraints.price is not None:
        if constraints.price.max_eur is not None:
            params.append(("price_to", _format_price(constraints.price.max_eur)))
        if constraints.price.min_eur is not None:
            params.append(("price_from", _format_price(constraints.price.min_eur)))
        params.append(("currency", constraints.price.currency))
    return f"https://{domain}/catalog?{urlencode(params)}"


def build_vinted_search_specs(
    query: str,
    constraints: QueryConstraints,
    plan: Mapping[str, Any] | None = None,
    *,
    domain: str = "www.vinted.es",
) -> tuple[VintedSearchSpec, ...]:
    """Build native Vinted search specifications without network requests or scraping."""

    excluded_notes: list[str] = []
    if constraints.excluded_types:
        excluded_notes.append("excluir tipos: " + ", ".join(constraints.excluded_types))
    if constraints.excluded_terms:
        excluded_notes.append("excluir términos: " + ", ".join(constraints.excluded_terms))
    if constraints.no_prominent_logos:
        excluded_notes.append("sin logos visibles")

    price_to = constraints.price.max_eur if constraints.price is not None else None
    price_from = constraints.price.min_eur if constraints.price is not None else None
    color_hint = (
        ", ".join(constraints.required_colors) if constraints.required_colors else None
    )

    searches = plan.get("searches") if isinstance(plan, Mapping) else None
    if isinstance(searches, list) and searches:
        specs: list[VintedSearchSpec] = []
        for idx, branch in enumerate(searches, start=1):
            if not isinstance(branch, Mapping):
                continue
            description = str(branch.get("description") or "").strip()
            if not description:
                continue
            raw_types = branch.get("types")
            types = (
                [str(item) for item in raw_types if isinstance(item, str)]
                if isinstance(raw_types, list)
                else []
            )
            if types and set(types) <= set(constraints.excluded_types):
                continue
            search_text = _compact_search_text(description)
            category_hint = ", ".join(types) if types else None
            specs.append(
                VintedSearchSpec(
                    label=f"Rama {idx}: {category_hint or 'Prenda'}",
                    search_text=search_text,
                    price_to_eur=price_to,
                    price_from_eur=price_from,
                    color_hint=color_hint,
                    category_hint=category_hint,
                    excluded_notes=tuple(excluded_notes),
                    vinted_url=_build_url(domain, search_text, constraints),
                )
            )
        if specs:
            return tuple(specs)

    fallback_text = _compact_search_text(query, max_words=6)
    category_hint = (
        ", ".join(constraints.required_types) if constraints.required_types else None
    )
    return (
        VintedSearchSpec(
            label="Búsqueda directa",
            search_text=fallback_text,
            price_to_eur=price_to,
            price_from_eur=price_from,
            color_hint=color_hint,
            category_hint=category_hint,
            excluded_notes=tuple(excluded_notes),
            vinted_url=_build_url(domain, fallback_text, constraints),
        ),
    )
