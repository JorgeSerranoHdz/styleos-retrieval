"""Search catalogue evidence for requested garment construction."""

import re

import numpy as np
import serve_retrieval as demo
from catalog_recall_ranker import CatalogRecallRanker
from catalog_scope_ranker import replace_leaders

from styleos.retrieval.catalog_color import principal_color

_PATTERN = {
    "padding": r"padded|quilt(?:ed|ing)|acolchad[oa]s?",
    "sleeveless": r"sleeveless|gilets?|sin mangas|chalecos?",
    "front_zip": (
        r"(?:full(?:-length)? |full-front |front )zip(?:per)?\b|"
        r"zip(?:per)? (?:down|at|up) the front\b|"
        r"cremallera (?:frontal|delantera|completa)\b"
    ),
    "slim_leg": r"(?:slim|narrow|skinny|tapered)[- ]legs?|perneras? estrechas?",
}
_FEATURES = {
    key: re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)
    for key, pattern in _PATTERN.items()
}
_NOT_PADDING = re.compile(
    r"\b(?:no|without|sin|non-)[ -]?(?:\w+ )?(?:padding|padded|quilting|acolchad[oa])\b",
    re.IGNORECASE,
)
_PADDING_COMPONENT = re.compile(
    r"\b(?:forro|cuello|bolsillos?|lining|collar|pockets?)\b", re.IGNORECASE
)
_NEGATIVE = re.compile(r"\b(?:without|no|not|sin)\b", re.IGNORECASE)


def construction(text):
    ask = set()
    for key, pattern in _FEATURES.items():
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 23) : match.start()]
            if _NEGATIVE.search(prefix):
                continue
            if key == "padding":
                vicinity = text[max(0, match.start() - 10) : match.end() + 12]
                if _NOT_PADDING.search(text) or _PADDING_COMPONENT.search(vicinity):
                    continue
            ask.add(key)
    return frozenset(ask)


class ConstructionRanker:
    def __init__(self, matrices, catalog):
        self.recall = CatalogRecallRanker(matrices, catalog)
        self.matrices = matrices
        self.catalog = catalog
        self.features = {
            item: construction(catalog[item].get("detail_description") or "")
            for item in matrices.canonical_ids
        }

    def repair(self, baseline, searches, vectors):
        original = self.recall.repair(baseline, searches, vectors)
        replacements = []
        for search, vector in zip(searches, vectors, strict=True):
            description = search["description"]
            requested = construction(description)
            if not requested:
                continue
            branch = demo.rank_branches(self.matrices, self.catalog, [search], [vector])
            visible = [
                item
                for item in self.recall.repair(branch, [search], [vector])
                if item in original
            ]
            if not visible or any(requested <= self.features[item] for item in visible):
                continue
            kinds = set(demo.resolve_product_types(description, search["types"]))
            related = set().union(*(self.recall.extras.get(kind, ()) for kind in kinds))
            palette = principal_color(description) or demo.explicit_color_groups(
                description
            )
            mask = np.array(
                [
                    requested <= self.features[item]
                    and (kind in kinds or item in related)
                    and (not palette or color in palette)
                    for item, kind, color in zip(
                        self.matrices.canonical_ids,
                        self.recall.types,
                        self.recall.colors,
                        strict=True,
                    )
                ]
            )
            if mask.any():
                hits = demo.search_product_types(
                    identifiers=self.matrices.canonical_ids,
                    product_types=self.recall.types,
                    allowed_types=sorted(
                        kinds | {self.recall.types[i] for i in np.flatnonzero(mask)}
                    ),
                    eligibility=mask,
                    query=vector,
                    text=self.matrices.text,
                    image=self.matrices.image,
                    limit=1,
                )
                replacements.append((visible[0], hits[0].canonical_id))
        return replace_leaders(original, replacements)
