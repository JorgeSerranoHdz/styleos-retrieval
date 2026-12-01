"""Recover color matches across corroborated catalogue types."""

import re
from collections import defaultdict

import numpy as np
import serve_retrieval as demo
from catalog_scope_ranker import CatalogScopeRanker, interleave, replace_leaders

from styleos.retrieval.catalog_color import principal_color
from styleos.retrieval.catalog_scope import garment_signature

_PLAIN_REQUIRED = re.compile(
    r"\b(?:plain|solid|unbranded|logo[- ]free|no (?:visible )?(?:logos?|branding)|"
    r"without (?:visible )?(?:logos?|branding)|lisas?|lisos?|sin (?:logotipos?|logos?|marcas?))\b",
    re.IGNORECASE,
)


class CatalogRecallRanker:
    def __init__(self, matrices, catalog):
        self.matrices = matrices
        self.catalog = catalog
        self.r20 = CatalogScopeRanker(matrices, catalog)
        self.types = []
        self.colors = []
        self.appearances = []
        self.identifiers = np.asarray(matrices.canonical_ids)
        self.type_colors = defaultdict(set)
        by_signature = defaultdict(set)
        signatures = defaultdict(set)
        compound = defaultdict(set)
        for article in matrices.canonical_ids:
            row = catalog[article]
            kind, color = row["product_type_name"], row["colour_group_name"]
            self.types.append(kind)
            self.colors.append(color)
            self.appearances.append(row.get("graphical_appearance_name"))
            self.type_colors[kind].add(color)
            if sig := garment_signature(row):
                signatures[kind].add(sig)
                by_signature[sig].add(article)
            group = row.get("product_group_name")
            if group and group != "Unknown" and "/" in kind:
                for part in kind.casefold().split("/"):
                    compound[group, part.strip()].add(article)
        self.colors = np.asarray(self.colors)
        self.appearances = np.asarray(self.appearances)
        self.extras = {
            kind: set().union(
                *(by_signature[sig] | compound[sig[0], kind.casefold()] for sig in keys)
            )
            for kind, keys in signatures.items()
            if kind != "Unknown"
        }

    def recover(self, search, vector, palette):
        description = search["description"]
        kinds = demo.resolve_product_types(description, search["types"])
        if any(self.type_colors[kind].intersection(palette) for kind in kinds):
            return None
        related = set().union(*(self.extras.get(kind, ()) for kind in kinds))
        if not related:
            return None
        # A localized appliqué can preserve the main color. Prints and color
        # blocks can use the commercial color for just one part of the garment.
        appearances = (
            ("Solid",)
            if _PLAIN_REQUIRED.search(description)
            else ("Solid", "Application/3D")
        )
        mask = (
            np.isin(self.appearances, appearances)
            & np.isin(self.colors, palette)
            & np.isin(self.identifiers, list(related))
        )
        if not np.any(mask):
            return None
        hits = demo.search_product_types(
            identifiers=self.matrices.canonical_ids,
            product_types=self.types,
            allowed_types=sorted({self.types[i] for i in np.flatnonzero(mask)}),
            eligibility=mask,
            query=vector,
            text=self.matrices.text,
            image=self.matrices.image,
            limit=1,
        )
        return hits[0].canonical_id

    def repair(self, baseline, searches, vectors):
        repaired = self.r20.repair(baseline, searches, vectors)
        replacements = []
        filled = []
        for index, (search, vector) in enumerate(zip(searches, vectors, strict=True)):
            palette = principal_color(search["description"])
            if not palette:
                continue
            if (
                not (match := self.recover(search, vector, palette))
                or match in repaired
            ):
                continue
            typed = demo.rank_branches(self.matrices, self.catalog, [search], [vector])
            old_branch = self.r20.repair(typed, [search], [vector])
            if any(
                self.catalog[item]["colour_group_name"] in palette
                for item in old_branch
                if item in repaired
            ):
                continue
            if old_branch:
                leader = old_branch[0]
                replacements.append((leader, match))
            else:
                filled.append((index, match))
        if filled:
            branches = [
                demo.rank_branches(self.matrices, self.catalog, [search], [vector])
                for search, vector in zip(searches, vectors, strict=True)
            ]
            for index, match in filled:
                branches[index] = [match]
            repaired = self.r20.repair(interleave(branches), searches, vectors)
        return replace_leaders(repaired, replacements)
