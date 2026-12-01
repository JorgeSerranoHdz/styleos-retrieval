"""Repair a typed feed using candidates independently described as the same garment."""

from itertools import islice, zip_longest

import serve_retrieval as demo

from styleos.retrieval.catalog_scope import CatalogScope


class CatalogScopeRanker:
    def __init__(self, matrices, catalog):
        self.matrices = matrices
        self.catalog = catalog
        self.scope = CatalogScope.build(catalog, matrices.canonical_ids, demo.LIMIT)

    def expanded_branch(self, search, vector, kinds):
        additions = self.scope.additions.get(kinds[0]) if len(kinds) == 1 else None
        if not additions:
            return None
        catalog = self.catalog | {
            key: self.catalog[key] | {"product_type_name": kinds[0]}
            for key in additions
        }
        return demo.rank_branches(self.matrices, catalog, [search], [vector])

    def repair(self, baseline, searches, vectors, *, audit=False):
        branches = []
        broad_branches = []
        replacements = []
        global_replacements = []
        for search, vector in zip(searches, vectors, strict=True):
            kinds = demo.resolve_product_types(search["description"], search["types"])
            expanded = self.expanded_branch(search, vector, kinds)
            if not audit and not expanded:
                continue
            typed = demo.rank_branches(self.matrices, self.catalog, [search], [vector])
            if audit:
                branches.append(typed)
                broad_branches.append(typed if expanded is None else expanded)
            if not typed or not expanded:
                continue
            additions = self.scope.additions[kinds[0]]
            if expanded[0] in additions:
                replacements.append((typed[0], expanded[0]))
            if audit:
                winner = demo.rank_direct(self.matrices, vector)[0]
                palette = demo.explicit_color_groups(search["description"])
                if winner in additions and (
                    not palette or self.catalog[winner]["colour_group_name"] in palette
                ):
                    global_replacements.append((typed[0], winner))
        candidate = replace_leaders(baseline, replacements)
        if audit:
            return (
                interleave(branches),
                interleave(broad_branches),
                replace_leaders(baseline, global_replacements),
                candidate,
            )
        return candidate


def interleave(branches):
    merged = (
        item for level in zip_longest(*branches) for item in level if item is not None
    )
    return list(islice(dict.fromkeys(merged), demo.LIMIT))


def replace_leaders(baseline, replacements):
    result = list(baseline)
    for original, candidate in replacements:
        if original in result and candidate not in baseline and candidate not in result:
            result[result.index(original)] = candidate
    return result
