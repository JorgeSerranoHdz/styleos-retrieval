"""Recover alternative commercial labels from the admitted H&M catalogue."""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_BOUNDARY = re.compile(r"\s+(?:in|with)\s+", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def garment_signature(product: Mapping[str, str]) -> tuple[str, str, str] | None:
    """Use the subject before 'in/with', never a lining, pocket or trim."""
    group = product.get("product_group_name")
    subject = _BOUNDARY.split(product.get("detail_description") or "", maxsplit=1)
    if not group or group == "Unknown" or len(subject) != 2 or "." in subject[0]:
        return None
    head = _WORD.findall(subject[0].casefold())
    name = _WORD.findall((product.get("product_name") or "").casefold())
    if not 1 <= len(head) <= 8 or not name:
        return None
    return group, head[-1], name[-1]


@dataclass
class CatalogScope:
    """Extra catalogue rows by sparse type. Built once per catalogue revision."""

    additions: dict[str, frozenset[str]]

    @classmethod
    def build(
        cls,
        products: Mapping[str, Mapping[str, str]],
        ids: Sequence[str],
        feed_size: int,
    ) -> "CatalogScope":
        by_kind: dict[str, set[str]] = defaultdict(set)
        by_signature: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        signatures: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        for key in ids:
            row = products[key]
            kind = row["product_type_name"]
            by_kind[kind].add(key)
            signature = garment_signature(row)
            if signature:
                by_signature[signature].add(key)
                signatures[kind].add(signature)
        additions = {}
        for kind, members in by_kind.items():
            if len(members) < feed_size and kind != "Unknown":
                expanded = set().union(*(by_signature[s] for s in signatures[kind]))
                if extra := expanded - members:
                    additions[kind] = frozenset(extra)
        return cls(additions)
