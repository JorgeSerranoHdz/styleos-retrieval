"""Reacquire document metadata without changing the frozen clothing excerpts."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from compare_cultural_readers import cases
from run_query_expansion import write_json

from styleos.retrieval.source_context import readable_document


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fake", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = cases()
    urls = list(
        dict.fromkeys(p["url"] for row in rows for p in row["passages"] if p.get("url"))
    )
    documents = {}
    for url in urls:
        key = hashlib.sha256(url.encode()).hexdigest()[:16]
        path = args.output / (key + ".json")
        if path.exists():
            doc = json.loads(path.read_text())
            if doc.get("fake") != args.fake:
                raise ValueError("source cache mode differs")
        else:
            doc = {"url": url, "fake": args.fake}
            try:
                if args.fake:
                    doc.update(published=None, ending="", method="fake")
                else:
                    context, raw = readable_document(url)
                    doc.update(context)
                    write_json(args.output / (key + "-raw.json"), raw)
            except (ValueError, OSError, TimeoutError) as exc:
                doc["error"] = str(exc)
            write_json(path, doc)
        documents[url] = doc
        write_json(
            args.output / "progress.json",
            {"completed": len(documents), "total": len(urls)},
        )
        print(
            len(documents), url, doc.get("published"), doc.get("error", ""), flush=True
        )
    metadata = copy.deepcopy(rows)
    for row in metadata:
        for p in row["passages"]:
            doc = documents.get(p.get("url"), {})
            if doc.get("published"):
                p["published"] = doc["published"]
    contextual = copy.deepcopy(metadata)
    for row in contextual:
        row["documents"] = [
            {
                k: documents[url].get(k)
                for k in ("url", "published", "date_evidence", "ending")
            }
            for url in dict.fromkeys(p.get("url") for p in row["passages"])
            if url in documents and not documents[url].get("error")
        ]
    write_json(
        args.output / "cases-metadata.json", {"fake": args.fake, "cases": metadata}
    )
    write_json(
        args.output / "cases-context.json", {"fake": args.fake, "cases": contextual}
    )
    write_json(args.output / "documents.json", documents)


if __name__ == "__main__":
    main()
