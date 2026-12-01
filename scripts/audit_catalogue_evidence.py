"""Run the offline source/inventory overlap study, preserving exact phrase pairs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from lookup_aesthetic import DATABASE, lookup
from run_query_expansion import ROOT, write_json

from styleos.retrieval.catalogue_evidence import inventory_index, proposals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    cases = ROOT / "configs/evaluation/studies/local-catalogue-evidence-r8-queries.json"
    base = ROOT / "data/derived/hm-menswear/catalog-r1"
    catalog = base / "catalog.jsonl"
    admission = base / "retrieval-product-set.json"
    admitted = set(json.loads(admission.read_text())["canonical_ids"])
    products = [
        p
        for p in map(json.loads, catalog.read_text().splitlines())
        if p["canonical_id"] in admitted
    ]
    if len(products) != len(admitted):
        raise ValueError("incomplete admitted inventory")
    start = time.monotonic()
    index = inventory_index(products)
    build_seconds = time.monotonic() - start
    rows = []
    for row in json.loads(cases.read_text()):
        start = time.monotonic()
        evidence = proposals(row["mode"], row["query"], lookup, index)
        rows.append(row | {"evidence": evidence, "seconds": time.monotonic() - start})
    paths = [
        DATABASE,
        catalog,
        admission,
        cases,
        Path(__file__).resolve(),
        ROOT / "src/styleos/retrieval/catalogue_evidence.py",
        ROOT / "scripts/lookup_aesthetic.py",
        ROOT / "src/styleos/retrieval/product_search.py",
    ]
    write_json(
        args.output,
        {
            "sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths
            },
            "articles": len(products),
            "phrases": len(index),
            "build_seconds": build_seconds,
            "cases": rows,
        },
    )
    print(
        "articles",
        len(products),
        "phrases",
        len(index),
        "expanded",
        sum(bool(r["evidence"]) for r in rows),
    )


if __name__ == "__main__":
    main()
