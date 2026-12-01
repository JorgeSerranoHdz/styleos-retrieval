"""Text acquisition with replay isolation and a per-request network budget."""

import hashlib
import ipaddress
import json
import os
import re
import socket
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BYTES = 1_000_000


def public_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("public HTTPS URL required")
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443)
    if any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ValueError("nonpublic address")
    return parsed


class PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class ArticleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "nav", "footer"}:
            self.ignored += 1
        if tag in {"p", "h1", "h2", "h3", "li"} and not self.ignored:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "nav", "footer"}:
            self.ignored = max(0, self.ignored - 1)
        if tag in {"p", "h1", "h2", "h3", "li"} and not self.ignored:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


def fetch(url, deadline, headers=None):
    public_url(url)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("acquisition budget exhausted")
    request = Request(url, headers=headers or {"User-Agent": "StyleOS/0.3 research"})
    with build_opener(PublicRedirect()).open(
        request, timeout=min(8, remaining)
    ) as response:
        parts = []
        size = 0
        while time.monotonic() < deadline:
            part = response.read(16384)
            if not part:
                return b"".join(parts), response.headers
            size += len(part)
            if size > MAX_BYTES:
                raise ValueError("source exceeds size budget")
            parts.append(part)
        raise TimeoutError("acquisition budget exhausted")


def search_expression(route):
    return " ".join(
        [route["reference"], *route["context"], "menswear personal style clothing"]
    )


def excerpts(text):
    normalized = " ".join(text.split())
    clothing = re.compile(
        r"\b(?:shirt|trouser|jacket|coat|sweater|knitwear|vest|shoe|boot|jean|"
        r"chino|blazer|suit|sneaker|cardigan|hoodie|skirt|dress|scarf|hat)s?\b",
        re.IGNORECASE,
    )
    # Retain contiguous context on both sides of each clothing mention, even
    # when the scraped article is one very long paragraph.
    windows = []
    for match in clothing.finditer(normalized):
        start = max(0, match.start() - 400)
        end = min(len(normalized), match.end() + 700)
        windows.append((start, end))
    windows.sort(
        key=lambda span: (
            -len(clothing.findall(normalized[span[0] : span[1]])),
            span[0],
        )
    )
    selected = [(0, min(600, len(normalized)))] if normalized else []
    for start, end in windows:
        if any(
            max(0, min(end, b) - max(start, a)) / (end - start) > 0.5
            for a, b in selected
        ):
            continue
        selected.append((start, end))
        if len(selected) == 3:
            break
    return [normalized[a:b] for a, b in selected]


class TextSources:
    def __init__(self, lookup, capture=None, live=False):
        self.lookup = lookup
        self.capture = capture
        self.live = live
        self.trace = []

    def dictionary(self, route):
        result = self.lookup(route["reference"])
        matches = result["matches"]
        if len(matches) != 1:
            self.trace.append({"dictionary_matches": len(matches)})
            return []
        entry = matches[0]
        # Store original paragraphs. The generated overview is never consulted.
        text = entry["description"] or ""
        passages = excerpts(text)
        stamp = datetime.now(UTC).isoformat()
        return [
            {
                "id": f"dictionary-{i}",
                "title": entry["title"],
                "url": result["source"],
                "retrieved": stamp,
                "published": None,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": p,
            }
            for i, p in enumerate(passages)
        ]

    def web(self, route):
        expression = search_expression(route)
        if not self.live:
            if self.capture is None:
                raise ValueError("no replay capture supplied; network disabled")
            if self.capture["search"] != expression:
                raise ValueError("capture search differs from routed expression")
            passages = self.capture["passages"]
            if not isinstance(passages, list) or len(passages) > 6:
                raise ValueError("capture exceeds passage budget")
            if len({p["id"] for p in passages}) != len(passages):
                raise ValueError("duplicate passage IDs")
            if any(
                not isinstance(p["text"], str) or len(p["text"]) > 1800
                for p in passages
            ):
                raise ValueError("capture text exceeds passage budget")
            return passages
        token = os.environ.get("BRAVE_SEARCH_API_KEY")
        if not token:
            raise ValueError("BRAVE_SEARCH_API_KEY is absent")
        deadline = time.monotonic() + 20
        url = "https://api.search.brave.com/res/v1/web/search?" + urlencode(
            {"q": expression, "count": 5}
        )
        data, _ = fetch(
            url, deadline, {"X-Subscription-Token": token, "Accept": "application/json"}
        )
        hits = json.loads(data).get("web", {}).get("results", [])
        passages, hosts = [], set()
        for attempts, hit in enumerate(hits, 1):
            if attempts > 2 or time.monotonic() >= deadline:
                break
            event = {"url": hit["url"]}
            try:
                host = urlsplit(hit["url"]).hostname
                if host in hosts:
                    raise ValueError("duplicate source host")
                hosts.add(host)
                body, headers = fetch(hit["url"], deadline)
                if headers.get_content_type() != "text/html":
                    raise ValueError("non-HTML source")
                parser = ArticleText()
                parser.feed(
                    body.decode(
                        headers.get_content_charset() or "utf-8", errors="replace"
                    )
                )
                selected = excerpts("".join(parser.parts))
                for i, text in enumerate(selected):
                    passages.append(
                        {
                            "id": f"web-{attempts}-{i}",
                            "title": hit["title"],
                            "url": hit["url"],
                            "retrieved": datetime.now(UTC).isoformat(),
                            "published": None,
                            "sha256": hashlib.sha256(body).hexdigest(),
                            "text": text,
                        }
                    )
                event["passage_count"] = len(selected)
            except (ValueError, OSError, TimeoutError) as error:
                event["error"] = str(error)
            self.trace.append(event)
        self.capture = {"search": expression, "passages": passages}
        return passages
