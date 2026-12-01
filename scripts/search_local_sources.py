"""Search pinned style definitions and captured editorial text without a service."""

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from lookup_aesthetic import DATABASE, ROOT, SHA256, SOURCE, key

DATA = ROOT / "data/derived/evaluation"
INDEX = DATA / "local-style-sources-r11/sources.sqlite"


def editorial():
    # Read only source records from completed acquisition studies. Never import
    # generated garment plans, questions, relevance labels or trace judgments.
    for batch, revision in (("r1", "337a8cd"), ("r2", "ca5a329")):
        directory = DATA / f"cultural-routing-{batch}" / f"transfer-{revision}"
        for path in sorted(directory.glob("*/assisted-capture.json")):
            for p in json.loads(path.read_text())["passages"]:
                yield p["title"], p["url"], p["text"], path
    for batch in ("cultural-oracle-r6", "evidence-document-context-r3"):
        directory = DATA / batch / "sources"
        for path in sorted(directory.glob("*-raw.json")):
            data = json.loads(path.read_text())["data"]
            yield data["title"], data["url"], data["content"], path
    pages_files = list((DATA / "cultural-sources-r1").glob("*.jsonl"))
    for batch in (
        "cultural-transfer-r2",
        "cultural-extractive-r3",
        "cultural-context-r4",
    ):
        pages_files.append(DATA / batch / "pages.jsonl")
    for path in sorted(pages_files):
        for record in map(json.loads, path.read_text().splitlines()):
            for provider in [record, *record.get("providers", [])]:
                for page in provider.get("pages", []):
                    for body in page.get("passages", []) or [page.get("passage")]:
                        if isinstance(body, str) and body.strip():
                            yield page["title"], page["url"], body, path


def chunks(body: str) -> Iterator[str]:
    # Remove linked menus and wiki navigation lists. Keep the original artifact
    # address so the surrounding unmodified document can always be inspected.
    for line in body.splitlines():
        if " • " in line or line.count("](") >= 4:
            continue
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        words = line.split()
        for start in range(0, len(words), 140):
            section = words[start : start + 175]
            if len(section) >= 6:
                yield " ".join(section)


def build(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "index.sqlite"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE VIRTUAL TABLE passages USING fts5(title, body, url UNINDEXED, artifact UNINDEXED, kind UNINDEXED)"
            )
            db.execute(
                "CREATE TABLE aliases(name TEXT, title TEXT, PRIMARY KEY(name,title))"
            )
            db.execute(
                "CREATE TABLE artifacts(path TEXT PRIMARY KEY, sha256 TEXT NOT NULL)"
            )
            paths = {DATABASE}
            seen = set()

            def add(kind, title, url, body, artifact):
                paths.add(artifact)
                for snippet in chunks(body):
                    identity = (title, url, snippet)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    db.execute(
                        "INSERT INTO passages VALUES (?,?,?,?,?)",
                        (title, snippet, url, str(artifact.relative_to(ROOT)), kind),
                    )

            with closing(
                sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
            ) as original:
                if original.execute(
                    "SELECT source, checksum FROM metadata"
                ).fetchone() != (SOURCE, SHA256):
                    raise ValueError("unexpected dictionary snapshot")
                db.executemany(
                    "INSERT INTO aliases VALUES (?,?)",
                    original.execute("SELECT name,title FROM names"),
                )
                for title, body in original.execute(
                    "SELECT title,description FROM entries ORDER BY title"
                ):
                    add("dictionary", title, SOURCE, body or "", DATABASE)
            for title, url, body, origin in editorial():
                if title and url and body:
                    add("editorial", title, url, body, origin)
            db.executemany(
                "INSERT INTO artifacts VALUES (?,?)",
                [
                    (
                        str(p.relative_to(ROOT)),
                        hashlib.sha256(p.read_bytes()).hexdigest(),
                    )
                    for p in sorted(paths)
                ],
            )
            stats = list(
                db.execute(
                    "SELECT kind, count(*),count(DISTINCT title),count(DISTINCT url) FROM passages GROUP BY kind"
                )
            )
        path.replace(dest)
    return stats


def search(term, database, limit=5):
    expression = key(term)
    if not expression or len(expression) > 200:
        raise ValueError("expected a nonempty reference up to 200 characters")
    phrase = '"' + expression + '"'
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        aliases = [
            row[0]
            for row in db.execute(
                "SELECT title FROM aliases WHERE name=? ORDER BY title", (expression,)
            )
        ]
        # Score exact text mentions inside the body. A match in the title alone
        # cannot make every paragraph on that page relevant.
        hits = db.execute(
            """
            SELECT title,url,artifact,kind,snippet(passages,1,'[',']',' … ',52) AS excerpt,
                   bm25(passages,4,1) AS score FROM passages WHERE passages MATCH ?
            ORDER BY score,title,url,rowid
        """,
            ("body : " + phrase,),
        )
        unique = {}
        for row in hits:
            identity = (row["title"], row["url"])
            unique.setdefault(identity, dict(row))
            if len(unique) >= limit:
                break
        return {
            "reference": term,
            "dictionary_titles": aliases,
            "mentions": list(unique.values()),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=INDEX)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true")
    action.add_argument("--term")
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.database) if args.build else search(args.term, args.database),
            ensure_ascii=False,
            indent=2,
        )
    )
