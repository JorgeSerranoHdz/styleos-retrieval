"""Discover clothing passages for public research queries from searchable public texts."""

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

WIKI = "https://en.wikipedia.org/w/api.php"
EDITORIAL = "https://putthison.com/wp-json/wp/v2/posts"
ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/derived/hm-menswear/catalog-r1/catalog.jsonl"
# Generic request framing only. Preserve the remaining words in their original order.
FILLER = {
    "a",
    "an",
    "the",
    "i",
    "me",
    "my",
    "would",
    "like",
    "want",
    "for",
    "to",
    "of",
    "as",
    "in",
    "at",
    "from",
    "with",
    "and",
    "that",
    "what",
    "some",
    "looking",
    "dress",
    "dressed",
    "dressing",
    "clothes",
    "clothing",
    "menswear",
    "fashion",
    "style",
    "styled",
    "look",
    "inspired",
    "by",
    "please",
    "give",
    "show",
    "something",
    "similar",
}
MAX_BYTES = 4_000_000


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold(), re.UNICODE)


def terms(query):
    return [word for word in tokens(query) if word not in FILLER]


def clothing_vocabulary():
    with CATALOG.open() as source:
        kinds = {json.loads(line)["product_type_name"].lower() for line in source}
    return sorted(kinds - {"unknown", "other accessories", "other shoe", "top"})


class Paragraphs(HTMLParser):
    """Read article paragraphs, dropping citations and navigation markup."""

    def __init__(self):
        super().__init__()
        self.current = None
        self.ignored = 0
        self.paragraphs = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.current = []
            self.ignored = 0
        elif tag in {"sup", "style", "script"}:
            self.ignored += 1

    def handle_endtag(self, tag):
        if tag == "p" and self.current is not None:
            self.paragraphs.append(" ".join("".join(self.current).split()))
            self.current = None
        elif tag in {"sup", "style", "script"}:
            self.ignored = max(0, self.ignored - 1)

    def handle_data(self, data):
        if self.current is not None and not self.ignored:
            self.current.append(data)


class PublicReader:
    def __init__(self):
        self.next_request = {}
        self.cooldown = set()

    def __call__(self, endpoint, params):
        if endpoint in self.cooldown:
            raise ValueError("provider rate-limited this run")
        time.sleep(max(0, self.next_request.get(endpoint, 0) - time.monotonic()))
        self.next_request[endpoint] = time.monotonic() + (
            5 if endpoint == WIKI else 1.5
        )
        url = endpoint + "?" + urlencode(params)
        request = Request(
            url,
            headers={
                "User-Agent": "StyleOS-research/0.1 (local menswear retrieval study)"
            },
        )
        try:
            with urlopen(request, timeout=8) as response:
                body = response.read(MAX_BYTES + 1)
        except HTTPError as error:
            if error.code == 429:
                self.cooldown.add(endpoint)
                delay = error.headers.get("Retry-After", "unspecified")
                raise ValueError(
                    f"provider rate-limited this run (HTTP 429, Retry-After {delay})"
                ) from error
            raise
        if len(body) > MAX_BYTES:
            raise ValueError("page exceeds byte budget")
        value = json.loads(body)
        if isinstance(value, dict) and "error" in value:
            raise ValueError(value["error"].get("code", "MediaWiki error"))
        return value


def choose_passage(title, paragraphs, topic, garments):
    # Require the topic in the paragraph itself, or in the title of the article.
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(x) + "s?" for x in garments) + r")\b",
        re.IGNORECASE,
    )
    wanted = set(topic)
    best, best_score = "", (0, 0)
    for paragraph in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        for i, sentence in enumerate(sentences):
            if not pattern.search(sentence):
                continue
            for passage in (sentence, " ".join(sentences[max(0, i - 1) : i + 1])):
                if len(passage) > 650 or len(passage) < 35:
                    continue
                words = set(tokens(passage))
                if not (wanted <= words or wanted <= set(tokens(title))):
                    continue
                score = (
                    int(wanted <= words),
                    len(set(pattern.findall(passage.lower()))),
                )
                if score > best_score:
                    best, best_score = passage, score
    return best


def wiki_pages(expression, fetch):
    def wiki(params):
        return fetch(WIKI, {"format": "json", "formatversion": 2, **params})

    listing = wiki(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": expression,
            "gsrlimit": 3,
            "gsrnamespace": 0,
            "prop": "info",
        }
    )
    for page in sorted(
        listing.get("query", {}).get("pages", []), key=lambda row: row["index"]
    ):
        revision = page["lastrevid"]
        row = {
            "title": page["title"],
            "url": f"https://en.wikipedia.org/w/index.php?oldid={revision}",
            "revision": revision,
            "rank": page["index"],
        }
        body = wiki({"action": "parse", "oldid": revision, "prop": "text"})["parse"][
            "text"
        ]
        yield row, body


def editorial_pages(expression, fetch):
    posts = fetch(
        EDITORIAL,
        {
            "search": expression,
            "per_page": 3,
            "orderby": "relevance",
            "_fields": "id,title,link,modified_gmt,content",
        },
    )
    for rank, post in enumerate(posts, 1):
        yield (
            {
                "title": unescape(post["title"]["rendered"]),
                "url": post["link"],
                "revision": post["modified_gmt"],
                "rank": rank,
            },
            post["content"]["rendered"],
        )


def discover(query, garments, fetch, provider):
    topic = terms(query)
    if not topic or len(query) > 500:
        raise ValueError(
            "supply a public research query with a searchable topic (up to 500 characters)"
        )
    expression = " ".join(topic)
    if provider == "wiki":
        expression += " fashion"
        pages = wiki_pages(expression, fetch)
    else:
        pages = editorial_pages(expression, fetch)
    started = time.monotonic()
    result = {
        "query": query,
        "expression": expression,
        "provider": provider,
        "retrieved": datetime.now(UTC).isoformat(),
        "pages": [],
        "errors": [],
    }
    try:
        for row, body in pages:
            parser = Paragraphs()
            parser.feed(body)
            row["passage"] = choose_passage(
                row["title"], parser.paragraphs, topic, garments
            )
            row["html_sha256"] = hashlib.sha256(body.encode()).hexdigest()
            result["pages"].append(row)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["errors"].append(str(exc))
    if result["errors"]:
        status = "incomplete"
    elif any(p["passage"] for p in result["pages"]):
        status = "passages_found"
    else:
        status = "no_passages"
    result["status"] = status
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def combine_sources(wiki, editorial, garments):
    """Reproduce a reference from two automatically acquired source logs."""
    if (wiki["provider"], editorial["provider"]) != ("wiki", "editorial") or wiki[
        "query"
    ] != editorial["query"]:
        raise ValueError("Expected matching queries from the two configured providers")
    logs = [wiki, editorial]
    matches = []
    # Both selected passages must contain each proposed cue. Page titles alone
    # establish neither a garment nor the correct cultural sense.
    for first in logs[0]["pages"]:
        for second in logs[1]["pages"]:
            cues = []
            for kind in garments:
                pattern = r"\b" + re.escape(kind) + r"s?\b"
                if all(
                    re.search(pattern, page["passage"], re.IGNORECASE)
                    for page in (first, second)
                ):
                    cues.append(kind)
            if cues:
                matches.append((cues, [first, second]))
    reference = None
    if matches:
        cues, pages = max(matches, key=lambda match: len(match[0]))
        reference = {
            "shared_catalog_terms": cues,
            "sources": [
                {"url": p["url"], "title": p["title"], "passage": p["passage"]}
                for p in pages
            ],
        }
    incomplete = any(log["errors"] for log in logs)
    return {
        "query": wiki["query"],
        "status": "incomplete"
        if incomplete
        else ("candidate" if reference else "insufficient"),
        "reference": None if incomplete else reference,
        "providers": logs,
        "seconds": round(sum(log["seconds"] for log in logs), 3),
    }


def propose_reference(query, garments, reader):
    wiki = discover(query, garments, reader, "wiki")
    editorial = discover(query, garments, reader, "editorial")
    return combine_sources(wiki, editorial, garments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "query", nargs="+", help="one or more complete public English test requests"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="new JSONL acquisition log"
    )
    parser.add_argument(
        "--provider", required=True, choices=("wiki", "editorial", "paired")
    )
    args = parser.parse_args()
    kinds = clothing_vocabulary()
    reader = PublicReader()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        for query in args.query:
            result = (
                propose_reference(query, kinds, reader)
                if args.provider == "paired"
                else discover(query, kinds, reader, args.provider)
            )
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{result['status']} | {result['seconds']} s | {query}", flush=True)


if __name__ == "__main__":
    main()
