"""Import an editor's event directory and wardrobe lists for offline inspection."""

import argparse
import hashlib
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

from run_query_expansion import ROOT, write_json

from styleos.retrieval.cultural_sources import fetch

BASE = ROOT / "data/derived/evaluation/publisher-wardrobe-r12"
MENU = "https://bamfstyle.com/menu/"
HEADING = {"h1", "h2", "h3", "h4"}


class Blocks(HTMLParser):
    """Collect text owned by headings, anchors, paragraphs and list items."""

    def __init__(self):
        super().__init__()
        self.open_blocks = []
        self.items = []

    def handle_starttag(self, tag, attrs):
        if tag in HEADING | {"li", "p", "a", "strong", "ul", "ol"}:
            self.open_blocks.append((tag, dict(attrs), [], len(self.items)))
            self.items.append(None)

    def handle_data(self, data):
        for _, _, parts, _ in self.open_blocks:
            parts.append(data)

    def handle_endtag(self, tag):
        for i in range(len(self.open_blocks) - 1, -1, -1):
            if self.open_blocks[i][0] == tag:
                for name, attrs, parts, index in self.open_blocks[i:]:
                    self.items[index] = (name, attrs, " ".join("".join(parts).split()))
                del self.open_blocks[i:]
                break


def blocks(body):
    parser = Blocks()
    parser.feed(body.decode("utf-8"))
    return [item for item in parser.items if item]


def local_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme in {"https", "http"}
        and parsed.netloc == "bamfstyle.com"
        and re.fullmatch(r"/\d{4}/\d{2}/\d{2}/[\w-]+/", parsed.path)
    ):
        return "https://bamfstyle.com" + parsed.path
    return None


def directory(body):
    items = blocks(body)
    found = []
    previous = set()
    active = False
    for i, (tag, attrs, text) in enumerate(items):
        if tag in HEADING:
            if active:
                break
            active = text.casefold() == "examples from real life"
        if tag == "a" and (url := local_url(attrs.get("href", ""))):
            if active:
                subject = (
                    items[i + 1][2].strip("’' ")
                    if i + 1 < len(items) and items[i + 1][0] == "strong"
                    else None
                )
                found.append(
                    {
                        "event": text,
                        "url": url,
                        "subject": subject,
                        "cross_listed": url in previous,
                    }
                )
            else:
                previous.add(url)
    if not 1 <= len(found) <= 20:
        raise ValueError("unexpected editorial directory structure or budget")
    return found


def wardrobe(body):
    items = blocks(body)
    vitals = []
    groups = []
    section = ""
    for tag, _, text in items:
        if tag in HEADING:
            section = text.casefold().rstrip(":").strip()
        elif section == "vitals" and tag == "p" and len(vitals) < 3:
            vitals.append(text)
        elif section == "how to get the look":
            if tag in ("ul", "ol"):
                groups.append([])
            elif tag == "li" and groups:
                groups[-1].append(text)
    if len(groups) != 1:
        return vitals, []
    return vitals, list(
        dict.fromkeys(line for line in groups[0] if 5 <= len(line) <= 400)
    )


def acquire(path):
    path.mkdir(parents=True, exist_ok=True)
    menu = path / "menu.html"
    if not menu.exists():
        menu.write_bytes(fetch(MENU, time.monotonic() + 20)[0])
    cases = directory(menu.read_bytes())
    for c in cases:
        if not c["subject"] or c["cross_listed"]:
            c["status"] = "unmarked_or_mixed"
            continue
        source = path / (hashlib.sha256(c["url"].encode()).hexdigest()[:16] + ".html")
        try:
            if not source.exists():
                body, headers = fetch(c["url"], time.monotonic() + 20)
                if headers.get_content_type() != "text/html":
                    raise ValueError("unsupported response type")
                source.write_bytes(body)
                time.sleep(1)
            body = source.read_bytes()
            c.update(artifact=source.name, sha256=hashlib.sha256(body).hexdigest())
            c["vitals"], c["lines"] = wardrobe(body)
            c["status"] = "available" if c["lines"] else "no_single_list"
        except (OSError, ValueError) as exc:
            c.update(status="failed", error=str(exc))
        print(c["event"], c["status"], len(c.get("lines", [])), flush=True)
    write_json(
        path / "events.json",
        {
            "directory": MENU,
            "menu_sha256": hashlib.sha256(menu.read_bytes()).hexdigest(),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("acquire", "list"))
    cli.add_argument("--data", type=Path, default=BASE)
    cli.add_argument("--person", default="")
    args = cli.parse_args()
    if args.action == "acquire":
        acquire(args.data)
    else:
        rows = json.loads((args.data / "events.json").read_text())["cases"]
        print(
            json.dumps(
                [
                    r
                    for r in rows
                    if r["status"] == "available"
                    and (
                        not args.person
                        or args.person.casefold() == r["subject"].casefold()
                    )
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
