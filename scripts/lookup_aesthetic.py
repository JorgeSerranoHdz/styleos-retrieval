"""Look up an exact title or published alias in the offline Aesthetics Wiki snapshot."""

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "data/derived/evaluation/aesthetic-dictionary-r1/aesthetics.sqlite"
REVISION = "844114cd31a4436c3c10fab501f4f10cb1385a3b"
SHA256 = "e2d8584f13e3005a30df155dbabbbdc50ab292c5d540f6f6040a9c0297d1d518"
SOURCE = f"https://huggingface.co/datasets/ninar12/aesthetics-wiki/tree/{REVISION}"


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def build(parquet):
    import pyarrow.parquet as pq  # One-time importer; lookup uses the standard library.

    if hashlib.sha256(parquet.read_bytes()).hexdigest() != SHA256:
        raise ValueError("unexpected source snapshot")
    rows = pq.read_table(
        parquet, columns=["title", "alt_titles", "description", "fashion_sentences"]
    ).to_pylist()
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATABASE.parent) as temp:
        path = Path(temp) / "snapshot.sqlite"
        db = sqlite3.connect(path)
        try:
            with db:
                db.execute("CREATE TABLE metadata (source TEXT, checksum TEXT)")
                db.execute("INSERT INTO metadata VALUES (?, ?)", (SOURCE, SHA256))
                db.execute(
                    "CREATE TABLE entries (title TEXT PRIMARY KEY, description TEXT, fashion_sentences TEXT)"
                )
                db.execute(
                    "CREATE TABLE names (name TEXT, title TEXT, PRIMARY KEY (name, title))"
                )
                for row in rows:
                    title = row["title"]
                    db.execute(
                        "INSERT INTO entries VALUES (?,?,?)",
                        (title, row["description"], row["fashion_sentences"]),
                    )
                    names = {
                        key(n) for n in [title, *(row["alt_titles"] or [])] if key(n)
                    }
                    db.executemany(
                        "INSERT INTO names VALUES (?,?)", [(n, title) for n in names]
                    )
        finally:
            db.close()
        path.replace(DATABASE)
    print(f"{len(rows)} entries indexed")


def lookup(term, database=DATABASE):
    try:
        with closing(
            sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            source, checksum = db.execute(
                "SELECT source, checksum FROM metadata"
            ).fetchone()
            if checksum != SHA256:
                raise ValueError("index revision differs")
            hits = db.execute(
                "SELECT entries.* FROM names JOIN entries USING(title) WHERE name=? ORDER BY title",
                (key(term),),
            )
            return {
                "query": term,
                "source": source,
                "matches": [dict(row) for row in hits],
            }
    except sqlite3.Error as error:
        raise OSError("aesthetic dictionary unavailable") from error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path, metavar="SNAPSHOT.parquet")
    group.add_argument("--term")
    args = parser.parse_args()
    if args.build:
        build(args.build)
    else:
        print(json.dumps(lookup(args.term), indent=2, ensure_ascii=False))
