"""Prepare a bounded article snapshot from ordered public search results."""

import argparse
import hashlib
import json
import re
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from probe_cultural_sources import (
    MAX_BYTES,
    ROOT,
    Paragraphs,
    clothing_vocabulary,
    tokens,
)

SPEC = ROOT / "configs/evaluation/studies/cultural-transfer-r2.json"
OUT = ROOT / "data/derived/evaluation/cultural-transfer-r2"
SEARCH = " everyday menswear personal style characteristic clothing"


def topic_for(query):
    for prefix in ("I want to dress like ", "Clothes inspired by "):
        if query.casefold().startswith(prefix.casefold()):
            return query[len(prefix) :].removesuffix(" style").strip()
    return ""


def search_text(query):
    topic = topic_for(query)
    return f'"{topic}"{SEARCH}' if topic else ""


def select_paragraphs(title, paragraphs, topic, kinds):
    subject = set(tokens(topic))
    title_match = subject <= set(tokens(title))
    vocabulary = re.compile(
        r"\b(?:" + "|".join(re.escape(k) + "s?" for k in kinds) + r")\b", re.IGNORECASE
    )
    scores = {}
    for paragraph in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        for index, sentence in enumerate(sentences):
            segment = " ".join(sentences[max(0, index - 1) : index + 1])
            if len(segment) > 640:
                segment = sentence
            local_match = subject <= set(tokens(segment))
            types = set(vocabulary.findall(segment.lower()))
            if (title_match or local_match) and types and 40 <= len(segment) <= 640:
                scores[segment] = (local_match, len(types))
    selected = []
    for segment in sorted(scores, key=scores.get, reverse=True):
        if any(
            len(set(tokens(segment)) & set(tokens(other))) / len(set(tokens(segment)))
            > 0.65
            for other in selected
        ):
            continue
        selected.append(segment)
        if len(selected) == 3:
            break
    return selected


def read_page(hit, topic, kinds):
    url = hit["url"]
    if urlsplit(url).scheme != "https":
        raise ValueError("HTTPS page required")
    request = Request(
        url, headers={"User-Agent": "StyleOS/0.2 (public menswear research)"}
    )
    with urlopen(request, timeout=8) as response:
        if response.headers.get_content_type() != "text/html":
            raise ValueError("non-HTML result")
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("article exceeds budget")
        parser = Paragraphs()
        parser.feed(
            data.decode(
                response.headers.get_content_charset() or "utf-8", errors="replace"
            )
        )
        final_url = response.geturl()
    return {
        **hit,
        "final_url": final_url,
        "sha256": hashlib.sha256(data).hexdigest(),
        "passages": select_paragraphs(hit["title"], parser.paragraphs, topic, kinds),
    }


def collect():
    spec = json.loads(SPEC.read_text())
    search = json.loads((OUT / "search.json").read_text())
    kinds = clothing_vocabulary()
    dest = OUT / "pages.jsonl"
    with dest.open("x") as out:
        for q in spec["queries"]:
            start = time.monotonic()
            query = q["text"]
            entry = search[q["id"]]
            if entry["search"] != search_text(query):
                raise ValueError("unexpected search expression")
            pages = []
            for hit in entry["hits"][:3]:
                try:
                    pages.append(read_page(hit, topic_for(query), kinds))
                except (OSError, ValueError, LookupError) as error:
                    pages.append({**hit, "error": str(error), "passages": []})
            row = {
                **q,
                "pages": pages,
                "search_seconds": entry["seconds"],
                "read_seconds": round(time.monotonic() - start, 3),
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(
                q["id"],
                "pages with passages:",
                sum(bool(p["passages"]) for p in pages),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("queries", "collect"))
    if parser.parse_args().action == "queries":
        print(
            json.dumps(
                {
                    q["id"]: search_text(q["text"])
                    for q in json.loads(SPEC.read_text())["queries"]
                }
            )
        )
    else:
        collect()
