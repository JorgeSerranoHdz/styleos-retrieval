"""Publish the approved metadata variant for the complete admitted retrieval set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.catalog.contracts import CanonicalProduct
    from styleos.catalog.metadata import render_metadata_variant

    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--retrieval-set", type=Path, required=True)
    parser.add_argument("--variant", choices=("compact_core",), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    retrieval = json.loads(args.retrieval_set.read_text(encoding="utf-8"))
    canonical_ids = retrieval.get("canonical_ids")
    if retrieval.get("set_kind") != "retrieval_admitted_products" or not isinstance(
        canonical_ids, list
    ) or not all(isinstance(item, str) for item in canonical_ids):
        raise ValueError("retrieval set is malformed")
    if len(canonical_ids) != len(set(canonical_ids)):
        raise ValueError("retrieval set contains duplicate IDs")
    by_id = {}
    for line in args.catalog.read_text(encoding="utf-8").splitlines():
        product = CanonicalProduct(**json.loads(line))
        if product.canonical_id in by_id:
            raise ValueError("catalog contains duplicate IDs")
        by_id[product.canonical_id] = product
    if any(canonical_id not in by_id for canonical_id in canonical_ids):
        raise ValueError("retrieval set ID is missing from catalog")

    rows = []
    for canonical_id in canonical_ids:
        document = render_metadata_variant(by_id[canonical_id], args.variant)
        rows.append(asdict(document) | {"metadata_variant": args.variant})
    content = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    documents_path = output / "documents.jsonl"
    _atomic_write(documents_path, content)
    manifest = {
        "schema_version": "1",
        "artifact_kind": "retrieval_metadata_documents",
        "metadata_variant": args.variant,
        "row_count": len(rows),
        "retrieval_set_checksum": _checksum_file(args.retrieval_set),
        "documents_checksum": _checksum(content.encode("utf-8")),
    }
    _atomic_write(
        output / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    with temporary.open("w", encoding="utf-8") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def _checksum(content: bytes) -> str:
    return f"sha256:{hashlib.sha256(content).hexdigest()}"


def _checksum_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


if __name__ == "__main__":
    raise SystemExit(_main())
