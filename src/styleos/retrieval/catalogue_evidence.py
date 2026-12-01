"""Find inventory descriptions quoted in a local style definition."""

import itertools
import re
from collections import defaultdict

from styleos.retrieval.product_search import resolve_product_types

WORD = re.compile(r"[^\W_]+", re.UNICODE)
PREFIX = re.compile(
    r"^(?:(?:quiero |dame |busco )?(?:vestir con |ropa de |ropa con |un )?"
    r"(?:estilo |estética |look )|(?:i'd like |i want |give me |show me )"
    r"(?:an? |the )?)",
    re.IGNORECASE,
)
SUFFIX = re.compile(r"\s+(?:look|style|aesthetic)$", re.IGNORECASE)
BREAK = {
    "a",
    "an",
    "with",
    "de",
    "the",
    "in",
    "of",
    "and",
    "at",
    "for",
    "to",
    "on",
    "from",
    "as",
    "plain",
    "front",
    "back",
}
END = re.compile(r"[.!?;\n•]")
NOUN_FORMS = {
    "jeans",
    "chinos",
    "parka",
    "loafer",
    "trainer",
    "tee",
    "sneaker",
    "sweatshirt",
    "jumper",
    "pullover",
    "jogger",
    "shoe",
    "boot",
    "hat",
    "beanie",
    "waistcoat",
}
NON_GARMENT = {
    "other",
    "unknown",
    "bottom",
    "set",
    "flat",
    "outdoor",
    "tailored",
    "top",
}


def style_entry(query, lookup):
    phrase = query.strip().strip(".!? ").replace("’", "'")
    reduced = SUFFIX.sub("", PREFIX.sub("", phrase, count=1)).strip()
    for term in dict.fromkeys((phrase, reduced)):
        if term:
            result = lookup(term)
            if result["matches"]:
                if len(result["matches"]) == 1:
                    return result["matches"][0], result["source"]
                break
    return None


def singular(token):
    token = token.casefold()
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")):
        return token[:-1]
    return token


def spans(text):
    words = list(WORD.finditer(text))
    for end in range(1, len(words)):
        for start in range(max(0, end - 3), end):
            group = words[start : end + 1]
            if any(
                not re.fullmatch(r"[ -]+", text[a.end() : b.start()])
                for a, b in itertools.pairwise(group)
            ):
                continue
            tokens = tuple(singular(w.group()) for w in group)
            if not any(t in BREAK or len(t) < 2 or t.isdigit() for t in tokens):
                yield tokens, group[0].start(), group[-1].end()


def inventory_index(products):
    heads = {singular(v) for v in NOUN_FORMS}
    for p in products:
        heads.update(singular(w) for w in WORD.findall(p["product_type_name"]))
    heads -= NON_GARMENT
    index = defaultdict(dict)
    for p in products:
        kind = p["product_type_name"]
        # The opening describes the article itself. Later clauses often describe
        # its lining, packaging or a separate item styled with it.
        intro = re.split(
            r"\b(?:with|in|made|featuring|from)\b|[.,;:]",
            p.get("detail_description") or "",
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0][:100]
        for field, value in (
            ("product_name", p["product_name"]),
            ("detail_description", intro),
        ):
            for tokens, start, end in spans(value):
                if tokens[-1] not in heads:
                    continue
                if kind not in resolve_product_types(" ".join(tokens), [kind]):
                    continue
                index[tokens].setdefault(
                    p["canonical_id"], (kind, field, value[start:end])
                )
    return index


def proposals(mode, query, lookup, index):
    if mode != "ideas":
        return []
    match = style_entry(query, lookup)
    if not match:
        return []
    entry, source = match
    body = entry["description"] or ""
    options = []
    offset = 0
    for boundary in END.finditer(body + "\n"):
        sentence = body[offset : boundary.start()]
        origin = offset
        offset = boundary.end()
        if len(sentence.strip()) < 4 or re.search(
            r"\b(?:not|never|unlike|without)\b", sentence, re.IGNORECASE
        ):
            continue
        for tokens, start, end in spans(sentence):
            hits = index.get(tokens)
            if not hits:
                continue
            for identifier, (kind, field, product_phrase) in hits.items():
                evidence = {
                    "id": identifier,
                    "type": kind,
                    "title": entry["title"],
                    "source": source,
                    "start": origin + start,
                    "end": origin + end,
                    "quote": sentence[start:end],
                    "sentence": sentence.strip(),
                    "product_field": field,
                    "product_phrase": product_phrase,
                }
                options.append(
                    (
                        (
                            -len(tokens),
                            origin + start,
                            field != "product_name",
                            identifier,
                        ),
                        evidence,
                    )
                )
    chosen = []
    types = set()
    for _, evidence in sorted(options, key=lambda item: item[0]):
        if evidence["type"] not in types:
            types.add(evidence["type"])
            chosen.append(evidence)
            if len(chosen) == 4:
                break
    return chosen if len(chosen) >= 2 else []


def combine(baseline, evidence):
    if not evidence:
        return list(baseline)
    return list(dict.fromkeys([p["id"] for p in evidence] + list(baseline)))[
        : len(baseline)
    ]
