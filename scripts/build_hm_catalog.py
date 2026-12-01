"""Build a local, revision-pinned canonical H&M Menswear catalogue."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.catalog.hm import HmCatalogConfig, build_hm_catalog_from_csv

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Existing local H&M articles.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--image-url-template",
        required=True,
        help="Must include {article_id_prefix} and {article_id}",
    )
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_records is not None and args.max_records <= 0:
        parser.error("--max-records must be positive")

    config = HmCatalogConfig(args.revision, args.image_url_template)
    catalog = build_hm_catalog_from_csv(args.input, config)
    if args.max_records is not None:
        source_limit = args.max_records
        catalog = type(catalog)(
            tuple(product for product in catalog.products if product.source_order < source_limit),
            tuple(item for item in catalog.exclusions if item.source_order < source_limit),
        )
    result = {
        "products": len(catalog.products),
        "exclusions": len(catalog.exclusions),
        "source_revision": args.revision,
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        print(json.dumps(result, sort_keys=True))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl = "".join(
        json.dumps(dict(product.as_json()), ensure_ascii=False, separators=(",", ":")) + "\n"
        for product in catalog.products
    )
    exclusions = json.dumps(
        [asdict(item) for item in catalog.exclusions], ensure_ascii=False, indent=2
    ) + "\n"
    schema = json.dumps(
        {"schema_version": "1", "canonical_id": "hm:{article_id}", "scope": "Menswear"},
        indent=2,
    ) + "\n"
    manifest = json.dumps(
        {
            "schema_version": "1",
            "source_revision": args.revision,
            "counts": {"products": len(catalog.products), "exclusions": len(catalog.exclusions)},
            "artifacts": {
                "catalog.jsonl": _checksum(jsonl.encode()),
                "exclusions.json": _checksum(exclusions.encode()),
                "schema.json": _checksum(schema.encode()),
            },
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    _atomic_write(args.output_dir / "catalog.jsonl", jsonl)
    _atomic_write(args.output_dir / "exclusions.json", exclusions)
    _atomic_write(args.output_dir / "schema.json", schema)
    _atomic_write(args.output_dir / "manifest.json", manifest)
    print(json.dumps(result | {"output_dir": str(args.output_dir)}, sort_keys=True))
    return 0


def _checksum(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


if __name__ == "__main__":
    raise SystemExit(_main())
