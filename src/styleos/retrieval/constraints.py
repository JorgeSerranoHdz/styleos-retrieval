"""Bilingual explicit-constraint extraction and deterministic eligibility auditing."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_NEGATION_SCOPE = re.compile(
    r"\b(?:sin|nada\s+de|evitar|no\s+quiero|without|skip|avoid|excluding|exclude|no)\b"
    r"\s+([^.,;!?]+)",
    re.IGNORECASE,
)

_MAX_PRICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:por\s+)?(?:menos\s+de|bajo|debajo\s+de|hasta|como\s+mucho|max(?:imo)?|"
        r"no\s+mas\s+de|under|below|less\s+than|up\s+to|at\s+most|max(?:imum)?)"
        r"\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:<=|<)\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)\s*(?:o\s+menos|or\s+less|max(?:imo)?)",
        re.IGNORECASE,
    ),
)

_MIN_PRICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:mas\s+de|por\s+encima\s+de|desde|min(?:imo)?|over|above|more\s+than|"
        r"at\s+least|from|min(?:imum)?)"
        r"\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:>=|>)\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
)

_TYPE_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:americanas?|blazers?|suit\s+jackets?)\b"), ("Blazer",)),
    (re.compile(r"\b(?:trajes?|suits?)\b"), ("Blazer", "Tailored Waistcoat")),
    (re.compile(r"\b(?:chaquetas?|cazadoras?|jackets?|harrington)\b"), ("Jacket",)),
    (re.compile(r"\b(?:abrigos?|gabardinas?|coats?|overcoats?)\b"), ("Coat",)),
    (re.compile(r"\b(?:chalecos?|vests?|gilets?|waistcoats?)\b"), ("Outdoor Waistcoat", "Tailored Waistcoat")),
    (re.compile(r"\b(?:sudaderas?|hoodies?|sweatshirts?)\b"), ("Hoodie", "Sweater")),
    (re.compile(r"\b(?:jerseis?|jersey|sweaters?|jumpers?)\b"), ("Sweater",)),
    (re.compile(r"\b(?:cardigans?)\b"), ("Cardigan",)),
    (re.compile(r"\b(?:polo\s+shirts?|polos?)\b"), ("Polo shirt",)),
    (re.compile(r"\b(?:camisetas?|t-?shirts?|tees?)\b"), ("T-shirt",)),
    (re.compile(r"\b(?:camisas?|shirts?)\b"), ("Shirt",)),
    (re.compile(r"\b(?:pantalon(?:es)?|trousers?|chinos?|vaqueros?|jeans?)\b"), ("Trousers",)),
    (re.compile(r"\b(?:zapatillas?|sneakers?|trainers?)\b"), ("Sneakers",)),
    (re.compile(r"\b(?:botas?|botines?|boots?|booties?)\b"), ("Boots", "Bootie")),
    (re.compile(r"\b(?:cinturon(?:es)?|belts?)\b"), ("Belt",)),
    (re.compile(r"\b(?:gorras?|caps?)\b"), ("Cap", "Cap/peaked")),
    (re.compile(r"\b(?:gorros?|beanies?)\b"), ("Beanie", "Hat/beanie")),
    (re.compile(r"\b(?:sombreros?|hats?)\b"), ("Hat/beanie", "Beanie", "Cap", "Cap/peaked", "Hat/brim", "Bucket hat", "Felt hat", "Straw hat")),
    (re.compile(r"\b(?:corbatas?|ties?)\b"), ("Tie",)),
    (re.compile(r"\b(?:gafas(?:\s+de\s+sol)?|sunglasses)\b"), ("Sunglasses",)),
    (re.compile(r"\b(?:bufandas?|scarves?|scarf)\b"), ("Scarf",)),
)

_EXCLUSION_TYPE_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:americanas?|blazers?)\b"), ("Blazer",)),
    (re.compile(r"\b(?:trajes?|suits?)\b"), ("Blazer", "Tailored Waistcoat")),
    (re.compile(r"\b(?:corbatas?|ties?)\b"), ("Tie",)),
    (re.compile(r"\b(?:sombreros?|gorras?|gorros?|hats?|caps?|beanies?)\b"), ("Hat/beanie", "Beanie", "Cap", "Cap/peaked", "Hat/brim", "Bucket hat", "Felt hat", "Straw hat")),
    (re.compile(r"\b(?:zapatillas?|sneakers?|trainers?)\b"), ("Sneakers",)),
    (re.compile(r"\b(?:botas?|botines?|boots?)\b"), ("Boots", "Bootie")),
    (re.compile(r"\b(?:faldas?|skirts?)\b"), ()),
)

_EXCLUSION_TERM_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:vaqueros?|jeans?|denim)\b"), ("jeans", "denim")),
    (re.compile(r"\b(?:logos?|logotipos?|branding|graficos?|prints?)\b"), ("logo", "print")),
    (re.compile(r"\b(?:camiseta\s+del\s+equipo|team\s+shirt|football\s+shirt)\b"), ("football", "team")),
)

_LOGO_EXCLUSION_PATTERN = re.compile(
    r"\b(?:sin|no|without|avoid)\s+(?:large\s+|prominent\s+|llamativos?\s+|grandes?\s+|visibles?\s+)?"
    r"(?:logos?|logotipos?|branding)\b",
    re.IGNORECASE,
)

# Specific multi-word colour rules run before single-word fallbacks.
_COLOR_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:verde\s+oscuro|dark\s+green)\b"), ("Dark Green",)),
    (re.compile(r"\b(?:verde\s+claro|light\s+green)\b"), ("Light Green",)),
    (re.compile(r"\b(?:azul\s+marino|navy|dark\s+blue)\b"), ("Dark Blue",)),
    (re.compile(r"\b(?:azul\s+claro|pale\s+blue|light\s+blue)\b"), ("Light Blue",)),
    (re.compile(r"\b(?:gris\s+oscuro|charcoal|dark\s+gr[ae]y)\b"), ("Dark Grey",)),
    (re.compile(r"\b(?:gris\s+claro|light\s+gr[ae]y)\b"), ("Light Grey",)),
    (re.compile(r"\b(?:marron(?:es)?\s+oscuro|dark\s+brown)\b"), ("Yellowish Brown", "Dark Beige")),
    (re.compile(r"\b(?:beige\s+oscuro|dark\s+beige)\b"), ("Dark Beige",)),
    (re.compile(r"\b(?:beige\s+claro|light\s+beige)\b"), ("Light Beige",)),
    (re.compile(r"\b(?:rosa\s+claro|light\s+pink)\b"), ("Light Pink",)),
    (re.compile(r"\b(?:off[- ]?white|blanco\s+roto|crudo)\b"), ("Off White",)),
    (
        re.compile(r"\b(?:pastel(?:es)?)\b"),
        ("Light Pink", "Light Blue", "Light Green", "Light Beige", "Light Yellow", "Light Purple", "Light Turquoise"),
    ),
    (re.compile(r"\b(?:negr[oa]s?|black)\b"), ("Black",)),
    (re.compile(r"\b(?:blanc[oa]s?|white)\b"), ("White", "Off White")),
    (re.compile(r"\b(?:gris(?:es)?|gr[ae]y)\b"), ("Grey", "Dark Grey", "Light Grey")),
    (re.compile(r"\b(?:azul(?:es)?|blue)\b"), ("Blue", "Dark Blue", "Light Blue")),
    (re.compile(r"\b(?:verdes?|green)\b"), ("Green", "Dark Green", "Light Green", "Greenish Khaki")),
    (re.compile(r"\b(?:roj[oa]s?|red)\b"), ("Red", "Dark Red", "Light Red")),
    (re.compile(r"\b(?:rosas?|pink)\b"), ("Pink", "Dark Pink", "Light Pink")),
    (re.compile(r"\b(?:beige|beis)\b"), ("Beige", "Dark Beige", "Light Beige", "Greyish Beige")),
    (re.compile(r"\b(?:marron(?:es)?|brown)\b"), ("Yellowish Brown", "Dark Beige")),
)

_MATERIAL_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:pana|corduroy)\b"), "corduroy"),
    (re.compile(r"\b(?:lino|linen)\b"), "linen"),
    (re.compile(r"\b(?:cuero|piel|leather)\b"), "leather"),
    (re.compile(r"\b(?:ante|suede)\b"), "suede"),
    (re.compile(r"\b(?:lana|merino|wool)\b"), "wool"),
    (re.compile(r"\b(?:denim|vaquer[oa]s?|jeans?)\b"), "denim"),
    (re.compile(r"\b(?:algodon|cotton)\b"), "cotton"),
    (re.compile(r"\b(?:sarga|twill)\b"), "twill"),
    (re.compile(r"\b(?:franela|flannel)\b"), "flannel"),
    (re.compile(r"\b(?:punto|knit(?:ted)?)\b"), "knit"),
)

_MATERIAL_TEXT_PATTERNS: dict[str, re.Pattern[str]] = {
    "corduroy": re.compile(r"\bcorduroy\b|\bcord\b", re.IGNORECASE),
    "linen": re.compile(r"\blinen\b", re.IGNORECASE),
    "leather": re.compile(r"\bleather\b|\bfaux leather\b", re.IGNORECASE),
    "suede": re.compile(r"\bsuede\b", re.IGNORECASE),
    "wool": re.compile(r"\bwool\b|\bmerino\b|\bcashmere\b", re.IGNORECASE),
    "denim": re.compile(r"\bdenim\b|\bjeans\b", re.IGNORECASE),
    "cotton": re.compile(r"\bcotton\b", re.IGNORECASE),
    "twill": re.compile(r"\btwill\b", re.IGNORECASE),
    "flannel": re.compile(r"\bflannel\b", re.IGNORECASE),
    "knit": re.compile(r"\bknit(?:ted)?\b|\bribbed\b", re.IGNORECASE),
}

_COLOR_NEIGHBORS: dict[str, tuple[str, ...]] = {
    "Dark Green": ("Green", "Greenish Khaki", "Other Green"),
    "Green": ("Dark Green", "Greenish Khaki", "Light Green"),
    "Light Green": ("Green", "Greenish Khaki"),
    "Light Grey": ("Grey", "Off White"),
    "Grey": ("Light Grey", "Dark Grey"),
    "Dark Grey": ("Grey", "Black"),
    "Dark Blue": ("Blue", "Other Blue"),
    "Blue": ("Dark Blue", "Light Blue"),
    "Light Blue": ("Blue", "Off White"),
    "Yellowish Brown": ("Dark Beige", "Beige", "Dark Orange"),
    "Dark Beige": ("Yellowish Brown", "Beige", "Greyish Beige"),
    "Beige": ("Light Beige", "Dark Beige", "Off White", "Greyish Beige"),
    "Light Beige": ("Beige", "Off White"),
    "White": ("Off White",),
    "Off White": ("White", "Light Beige"),
    "Dark Red": ("Red", "Other Red"),
    "Red": ("Dark Red", "Light Red"),
    "Light Pink": ("Pink", "Off White"),
    "Pink": ("Light Pink", "Dark Pink"),
}

_LOGO_APPEARANCES = frozenset({"Front print", "Placement print", "All over pattern"})
_LOGO_TEXT_PATTERN = re.compile(r"\b(?:logo|text\s+print|printed\s+motif|slogan)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class PriceConstraint:
    """Explicit monetary budget bounds extracted from a user request."""

    max_eur: float | None = None
    min_eur: float | None = None
    currency: str = "EUR"


@dataclass(frozen=True, slots=True)
class QueryConstraints:
    """Structured explicit requirements and exclusions parsed from a query."""

    price: PriceConstraint | None = None
    required_types: tuple[str, ...] = ()
    required_colors: tuple[str, ...] = ()
    excluded_types: tuple[str, ...] = ()
    excluded_terms: tuple[str, ...] = ()
    no_prominent_logos: bool = False
    required_materials: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FilterAudit:
    """Per-product deterministic constraint evaluation outcome."""

    checked: int
    satisfied: int
    violations: tuple[str, ...]
    unchecked: tuple[str, ...]


def _fold_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _strip_negated_clauses(text: str) -> str:
    return _NEGATION_SCOPE.sub(" ", text)


def _extract_bound(text: str, patterns: tuple[re.Pattern[str], ...]) -> float | None:
    for pattern in patterns:
        match = pattern.search(text)
        if match is not None:
            return float(match.group(1).replace(",", "."))
    return None


def extract_constraints(query: str) -> QueryConstraints:
    """Parse explicit price bounds, garment types, colours, and exclusions."""

    folded = _fold_ascii(query)
    max_price = _extract_bound(folded, _MAX_PRICE_PATTERNS)
    min_price = _extract_bound(folded, _MIN_PRICE_PATTERNS)
    price = (
        PriceConstraint(max_eur=max_price, min_eur=min_price)
        if max_price is not None or min_price is not None
        else None
    )

    excluded_types: list[str] = []
    excluded_terms: list[str] = []
    for neg_match in _NEGATION_SCOPE.finditer(folded):
        clause = neg_match.group(1)
        for pattern, types in _EXCLUSION_TYPE_RULES:
            if pattern.search(clause):
                excluded_types.extend(types)
        for pattern, terms in _EXCLUSION_TERM_RULES:
            if pattern.search(clause):
                excluded_terms.extend(terms)

    no_logos = bool(_LOGO_EXCLUSION_PATTERN.search(folded))
    positive_text = _strip_negated_clauses(folded)

    required_types: list[str] = []
    type_spans: list[tuple[int, int]] = []
    for pattern, types in _TYPE_RULES:
        for match in pattern.finditer(positive_text):
            start, end = match.span()
            if any(start < prev_end and end > prev_start for prev_start, prev_end in type_spans):
                continue
            type_spans.append((start, end))
            required_types.extend(types)

    required_colors: list[str] = []
    covered_spans: list[tuple[int, int]] = []
    for pattern, colors in _COLOR_RULES:
        for match in pattern.finditer(positive_text):
            start, end = match.span()
            if any(start < prev_end and end > prev_start for prev_start, prev_end in covered_spans):
                continue
            covered_spans.append((start, end))
            required_colors.extend(colors)

    required_materials: list[str] = []
    for pattern, material in _MATERIAL_RULES:
        if pattern.search(positive_text):
            required_materials.append(material)

    excluded_type_set = set(excluded_types)
    dedup_required_types = tuple(
        item for item in dict.fromkeys(required_types) if item not in excluded_type_set
    )
    return QueryConstraints(
        price=price,
        required_types=dedup_required_types,
        required_colors=tuple(dict.fromkeys(required_colors)),
        excluded_types=tuple(dict.fromkeys(excluded_types)),
        excluded_terms=tuple(dict.fromkeys(excluded_terms)),
        no_prominent_logos=no_logos,
        required_materials=tuple(dict.fromkeys(required_materials)),
    )


def expand_color_family(colors: Sequence[str]) -> tuple[str, ...]:
    """Expand exact commercial colours to close perceptual neighbours."""

    expanded = list(colors)
    for color in colors:
        expanded.extend(_COLOR_NEIGHBORS.get(color, ()))
    return tuple(dict.fromkeys(expanded))


def _matches_color(
    product: Mapping[str, Any], allowed_colors: Sequence[str]
) -> bool:
    colour_group = str(product.get("colour_group_name") or "")
    master_colour = str(product.get("perceived_colour_master_name") or "")
    return colour_group in allowed_colors or (
        "Yellowish Brown" in allowed_colors and master_colour == "Brown"
    )


def _matches_materials(
    product: Mapping[str, Any], materials: Sequence[str]
) -> bool:
    if not materials:
        return True
    blob = " ".join(
        str(product.get(field) or "")
        for field in (
            "product_name",
            "graphical_appearance_name",
            "detail_description",
        )
    )
    return all(
        (pattern := _MATERIAL_TEXT_PATTERNS.get(mat)) is not None
        and pattern.search(blob) is not None
        for mat in materials
    )


def evaluate_product_constraints(
    product: Mapping[str, Any],
    constraints: QueryConstraints,
    *,
    check_required: bool = False,
    allow_color_family: bool = False,
) -> FilterAudit:
    """Audit one product record against parsed constraints without inventing missing fields."""

    checked = 0
    satisfied = 0
    violations: list[str] = []
    unchecked: list[str] = []

    if constraints.price is not None:
        raw_price = product.get("price_eur")
        if constraints.price.max_eur is not None:
            if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool):
                checked += 1
                if float(raw_price) <= constraints.price.max_eur:
                    satisfied += 1
                else:
                    violations.append(
                        f"price_eur={raw_price:.2f}>max_{constraints.price.max_eur:.2f}"
                    )
            else:
                unchecked.append("price_max_eur")
        if constraints.price.min_eur is not None:
            if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool):
                checked += 1
                if float(raw_price) >= constraints.price.min_eur:
                    satisfied += 1
                else:
                    violations.append(
                        f"price_eur={raw_price:.2f}<min_{constraints.price.min_eur:.2f}"
                    )
            else:
                unchecked.append("price_min_eur")

    product_type = str(product.get("product_type_name") or "")
    colour_group = str(product.get("colour_group_name") or "")
    appearance = str(product.get("graphical_appearance_name") or "")
    text_blob = " ".join(
        str(product.get(field) or "")
        for field in ("product_name", "product_type_name", "detail_description")
    ).casefold()

    if constraints.excluded_types:
        checked += 1
        if product_type in constraints.excluded_types:
            violations.append(f"excluded_type:{product_type}")
        else:
            satisfied += 1

    if constraints.excluded_terms:
        checked += 1
        hit_terms = [
            term
            for term in constraints.excluded_terms
            if re.search(rf"\b{re.escape(term)}\b", text_blob)
        ]
        if hit_terms:
            violations.append(f"excluded_term:{','.join(hit_terms)}")
        else:
            satisfied += 1

    if constraints.no_prominent_logos:
        checked += 1
        if appearance in _LOGO_APPEARANCES or _LOGO_TEXT_PATTERN.search(text_blob):
            violations.append(f"prominent_logo_or_print:{appearance or 'text'}")
        else:
            satisfied += 1

    if check_required and constraints.required_types:
        checked += 1
        if product_type in constraints.required_types:
            satisfied += 1
        else:
            violations.append(f"required_type_mismatch:{product_type}")

    if check_required and constraints.required_colors:
        checked += 1
        allowed_colors = (
            expand_color_family(constraints.required_colors)
            if allow_color_family
            else constraints.required_colors
        )
        if _matches_color(product, allowed_colors):
            satisfied += 1
        else:
            violations.append(f"required_color_mismatch:{colour_group}")

    if check_required and constraints.required_materials:
        checked += 1
        if _matches_materials(product, constraints.required_materials):
            satisfied += 1
        else:
            violations.append(
                f"required_material_mismatch:{','.join(constraints.required_materials)}"
            )

    return FilterAudit(
        checked=checked,
        satisfied=satisfied,
        violations=tuple(violations),
        unchecked=tuple(unchecked),
    )


def build_exclusion_mask(
    products: Sequence[Mapping[str, Any]],
    constraints: QueryConstraints,
    *,
    enforce_required_types: bool = False,
    enforce_required_colors: bool = False,
) -> NDArray[np.bool_]:
    """Return a boolean eligibility mask enforcing exclusions and optional positive filters."""

    mask = np.ones(len(products), dtype=bool)
    for index, product in enumerate(products):
        audit = evaluate_product_constraints(
            product,
            constraints,
            check_required=False,
        )
        if audit.violations:
            mask[index] = False
            continue
        if (
            enforce_required_types
            and constraints.required_types
            and str(product.get("product_type_name") or "")
            not in constraints.required_types
        ):
            mask[index] = False
            continue
        if (
            enforce_required_colors
            and constraints.required_colors
            and not _matches_color(product, constraints.required_colors)
        ):
            mask[index] = False
    return mask


def build_tiered_eligibility_mask(
    products: Sequence[Mapping[str, Any]],
    constraints: QueryConstraints,
    *,
    enforce_required_types: bool = False,
    enforce_required_colors: bool = False,
    enforce_required_materials: bool = False,
) -> tuple[NDArray[np.bool_], str]:
    """Preserve materials before relaxing strict colour sub-codes into colour families."""

    base_mask = build_exclusion_mask(
        products,
        constraints,
        enforce_required_types=enforce_required_types,
        enforce_required_colors=False,
    )
    use_colors = enforce_required_colors and bool(constraints.required_colors)
    use_materials = enforce_required_materials and bool(constraints.required_materials)
    if not use_colors and not use_materials:
        return base_mask, "exact"

    material_mask = (
        np.array(
            [
                _matches_materials(product, constraints.required_materials)
                for product in products
            ],
            dtype=bool,
        )
        if use_materials
        else np.ones(len(products), dtype=bool)
    )
    exact_color_mask = (
        np.array(
            [
                _matches_color(product, constraints.required_colors)
                for product in products
            ],
            dtype=bool,
        )
        if use_colors
        else np.ones(len(products), dtype=bool)
    )

    exact = base_mask & material_mask & exact_color_mask
    if bool(exact.any()):
        return exact, "exact"

    if use_colors:
        family = expand_color_family(constraints.required_colors)
        family_mask = np.array(
            [_matches_color(product, family) for product in products], dtype=bool
        )
        relaxed = base_mask & material_mask & family_mask
        if bool(relaxed.any()):
            return relaxed, "color_family_relaxed"

    if use_materials:
        material_only = base_mask & material_mask
        if bool(material_only.any()):
            return material_only, "material_preserved"

    if use_colors:
        family = expand_color_family(constraints.required_colors)
        color_only = base_mask & np.array(
            [_matches_color(product, family) for product in products], dtype=bool
        )
        if bool(color_only.any()):
            return color_only, "color_family_only"

    return base_mask, "base_only"
