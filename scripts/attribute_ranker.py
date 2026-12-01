"""Promote corroborated overshirts and wide straight-leg bottoms within type."""

import re

import numpy as np
import serve_retrieval as demo
from catalog_recall_ranker import CatalogRecallRanker

_SUBTYPE = re.compile(
    r"\b(?:overshirts?|shirt[- ]jackets?|sobrecamisas?)\b", re.IGNORECASE
)
_WIDE = re.compile(
    r"\b(?:baggy|loose[- ]fit|loose[- ]straight[- ]leg|wide[- ](?:straight[- ])?leg|holgad[oa]s?|perneras? anchas?)\b",
    re.IGNORECASE,
)
_STRAIGHT = re.compile(
    r"\b(?:straight[- ](?:legs?|cut)|perneras? rectas?)\b", re.IGNORECASE
)
_CATALOGUE_STRAIGHT = re.compile(r"\bstraight,? (?:wide|loose) legs?\b", re.IGNORECASE)
_TAPERED = re.compile(
    r"\b(?:tapered[- ]legs?|tapered[- ]fit|tapers? (?:from|towards?))\b", re.IGNORECASE
)
_RELAXED = re.compile(r"\brelaxed[- ]fit\b", re.IGNORECASE)
_TIGHT = re.compile(
    r"\b(?:skinny|slim[- ]fit|tight[- ]fit|close[- ]fitting|pitillo|entallad[oa]s?)\b",
    re.IGNORECASE,
)
_BOUNDARY = re.compile(
    r"[,.;]|\b(?:with|for|over|under|underneath|con|para|debajo)\b", re.IGNORECASE
)
_GARMENT_CLAUSE = re.compile(
    r"[.;]|\b(?:with|for|over|under|underneath|con|para|debajo)\b", re.IGNORECASE
)
_FIT_CLAUSE = re.compile(
    r"[,.;]|\b(?:for|over|under|underneath|para|debajo)\b", re.IGNORECASE
)
_AMBIGUOUS = re.compile(
    r"\b(?:not|without|no|sin|avoid|instead of|contrast(?:ing)?|two[- ]tone|colour[- ]block|color[- ]block)\b",
    re.IGNORECASE,
)
_MATERIALS = {
    "cotton": re.compile(r"\b(?:cotton|algodón)\b", re.IGNORECASE),
    "denim": re.compile(r"\b(?:denim|jeans|vaquer[oa]s?)\b", re.IGNORECASE),
    "twill": re.compile(r"\b(?:twill|sarga)\b", re.IGNORECASE),
    "wool": re.compile(r"\b(?:wool|lana)\b", re.IGNORECASE),
    "linen": re.compile(r"\b(?:linen|lino)\b", re.IGNORECASE),
}
_PALETTES = {
    "dark blue": {"Dark Blue"},
    "light blue": {"Light Blue"},
    "navy": {"Dark Blue"},
    "olive": {"Greenish Khaki", "Dark Green"},
    "khaki": {"Greenish Khaki"},
    "charcoal": {"Dark Grey"},
    "black": {"Black"},
    "blue": {"Blue", "Dark Blue", "Light Blue"},
    "off-white": {"Off White"},
    "white": {"White"},
    "beige": {"Beige", "Dark Beige", "Light Beige"},
    "red": {"Red", "Dark Red"},
    "brown": {"Dark Brown", "Yellowish Brown"},
}
_COLOR = re.compile(r"\b(?:" + "|".join(_PALETTES) + r")\b", re.IGNORECASE)
_PADDING = re.compile(r"\b(?:padded|quilted|puffer|down[- ]filled)\b", re.IGNORECASE)
_VEST = re.compile(r"\b(?:vest|gilet|waistcoat)\b", re.IGNORECASE)
_VEST_TYPES = ("Outdoor Waistcoat", "Jacket")
_USER_COLOR = re.compile(
    r"\b(?:navy|blue|black|gr[ae]y|green|red|white|beige|brown|purple|orange|pink|"
    r"yellow|khaki|gris(?:es)?|azul(?:es)?|marin[oa]s?|negr[oa]s?|verdes?|"
    r"roj[oa]s?|blanc[oa]s?|marr[oó]n(?:es)?|morad[oa]s?|naranjas?|rosas?|"
    r"amarill[oa]s?)\b",
    re.IGNORECASE,
)


def repair_padded_vests(matrices, catalog, ranker, baseline, searches, vectors, query):
    """Verify padded outerwear in the catalogue when the plan explicitly asks for it."""
    result = list(baseline)
    for index, (search, vector) in enumerate(zip(searches, vectors, strict=True)):
        description = search["description"]
        main = _GARMENT_CLAUSE.split(description, maxsplit=1)[0]
        if (
            not set(search["types"]) <= set(_VEST_TYPES)
            or not _PADDING.search(main)
            or not _VEST.search(main)
            or _AMBIGUOUS.search(main)
        ):
            continue
        rows = [catalog[item] for item in matrices.canonical_ids]
        evidence = []
        for row in rows:
            head = _GARMENT_CLAUSE.split(
                row.get("detail_description") or "", maxsplit=1
            )[0]
            evidence.append(bool(_VEST.search(head) and _PADDING.search(head)))
        verified = np.array(evidence, dtype=bool)
        colors = set().union(
            *(_PALETTES[match[0].casefold()] for match in _COLOR.finditer(main))
        )
        row_types = [row["product_type_name"] for row in rows]
        row_colors = [row["colour_group_name"] for row in rows]
        mask = verified & np.isin(row_types, _VEST_TYPES)
        if colors:
            color_mask = mask & np.isin(row_colors, sorted(colors))
            if color_mask.any() or _USER_COLOR.search(query):
                mask = color_mask
        hits = demo.search_product_types(
            identifiers=matrices.canonical_ids,
            product_types=row_types,
            allowed_types=_VEST_TYPES,
            eligibility=mask,
            query=vector,
            text=matrices.text,
            image=matrices.image,
            limit=1,
        )
        typed = demo.rank_branches(matrices, catalog, [search], [vector])
        branch = ranker.repair(typed, [search], [vector])
        covered = {
            item
            for item, keep in zip(matrices.canonical_ids, mask, strict=True)
            if keep
        }
        branch_set = set(branch)
        position = next(
            (i for i, item in enumerate(result) if item in branch_set), index
        )
        result = [item for item in result if item not in branch_set or item in covered]
        if hits and not covered.intersection(result):
            result.insert(position, hits[0].canonical_id)
    return result[: demo.LIMIT]


def request_attributes(description, kinds):
    """Conservative syntax around the primary garment, before its components."""
    if _AMBIGUOUS.search(description):
        return None
    main = _BOUNDARY.split(description, maxsplit=1)[0]
    fit = _FIT_CLAUSE.split(description, maxsplit=1)[0]
    if set(kinds) <= {"Shirt", "Jacket"} and _SUBTYPE.search(main):
        marker = "overshirt"
    elif (
        set(kinds) == {"Trousers"}
        and (_WIDE.search(fit) or _RELAXED.search(fit))
        and _STRAIGHT.search(fit)
    ):
        marker = "wide-straight"
    else:
        return None
    # Multiple textile mentions can describe alternatives or components.
    materials = frozenset(
        key for key, pattern in _MATERIALS.items() if pattern.search(main)
    )
    if materials and re.search(r"\b(?:or|o)\b", main, re.IGNORECASE):
        after_or = re.split(r"\b(?:or|o)\b", main, maxsplit=1, flags=re.IGNORECASE)[-1]
        if (
            any(pattern.search(after_or) for pattern in _MATERIALS.values())
            and len(materials) > 1
        ):
            return None
    garment = _GARMENT_CLAUSE.split(description, maxsplit=1)[0]
    colors = set().union(
        *(_PALETTES[match[0].casefold()] for match in _COLOR.finditer(garment))
    )
    return marker, materials, colors


class AttributeRanker:
    def __init__(self, matrices, catalog):
        self.matrices = matrices
        self.catalog = catalog
        self.recall = CatalogRecallRanker(matrices, catalog)
        self.evidence = {}
        self.masks = {}
        for article in matrices.canonical_ids:
            details = catalog[article].get("detail_description") or ""
            head = _BOUNDARY.split(details, maxsplit=1)[0]
            straight = bool(
                _STRAIGHT.search(details) or _CATALOGUE_STRAIGHT.search(details)
            )
            tight = bool(
                _TIGHT.search(details) or (_TAPERED.search(details) and not straight)
            )
            self.evidence[article] = (
                bool(_SUBTYPE.search(head)),
                bool(
                    (_WIDE.search(details) or _RELAXED.search(details))
                    and straight
                    and not tight
                ),
                tight,
                frozenset(
                    name
                    for name, pattern in _MATERIALS.items()
                    if pattern.search(details)
                ),
            )

    def repair(self, baseline, searches, vectors):
        result = self.recall.repair(baseline, searches, vectors)
        for search, vector in zip(searches, vectors, strict=True):
            description = search["description"]
            kinds = demo.resolve_product_types(description, search["types"])
            attrs = request_attributes(description, kinds)
            if attrs is None:
                continue
            marker, materials, colors = attrs
            typed = demo.rank_branches(self.matrices, self.catalog, [search], [vector])
            branch = self.recall.repair(typed, [search], [vector])
            lead = next((item for item in result if item in branch), None)
            if lead is None:
                continue
            overshirt, wide, tight, _ = self.evidence[lead]
            # Change a clearly wrong shape, rather than treating missing text
            # in every product as evidence of a contradiction.
            if (marker == "overshirt" and overshirt) or (
                marker == "wide-straight" and (wide or not tight)
            ):
                continue
            mask_key = (marker, materials, frozenset(colors), kinds)
            if mask_key not in self.masks:
                self.masks[mask_key] = np.array(
                    [
                        kind in kinds
                        and (not colors or color in colors)
                        and self.evidence[item][0 if marker == "overshirt" else 1]
                        and materials <= self.evidence[item][3]
                        for item, kind, color in zip(
                            self.matrices.canonical_ids,
                            self.recall.types,
                            self.recall.colors,
                            strict=True,
                        )
                    ]
                )
            mask = self.masks[mask_key]
            if not mask.any():
                continue
            (hit,) = demo.search_product_types(
                identifiers=self.matrices.canonical_ids,
                product_types=self.recall.types,
                allowed_types=kinds,
                eligibility=mask,
                query=vector,
                text=self.matrices.text,
                image=self.matrices.image,
                limit=1,
            )
            better = hit.canonical_id
            if better not in result:
                result[result.index(lead)] = better
            elif better in branch and result.index(better) > result.index(lead):
                left, right = result.index(lead), result.index(better)
                result[left], result[right] = better, lead
        return result
