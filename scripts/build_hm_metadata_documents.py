"""Render metadata documents and freeze the image/text admitted product set."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.catalog.contracts import CanonicalProduct
    from styleos.catalog.metadata import (
        InvalidMetadataDocument,
        render_metadata_document,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("image_outcomes", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    products = tuple(
        CanonicalProduct(**json.loads(line))
        for line in args.catalog.read_text(encoding="utf-8").splitlines()
    )
    image_report = json.loads(args.image_outcomes.read_text(encoding="utf-8"))
    valid_images = {
        item["canonical_id"]
        for item in image_report["outcomes"]
        if item["status"] == "success"
    }
    documents = []
    exclusions = []
    for product in products:
        try:
            document = render_metadata_document(product)
        except InvalidMetadataDocument as error:
            exclusions.append({"canonical_id": product.canonical_id, "reason": str(error)})
        else:
            documents.append(document)
    document_by_id = {item.canonical_id: item for item in documents}
    eligible_ids = [
        product.canonical_id
        for product in products
        if product.canonical_id in valid_images and product.canonical_id in document_by_id
    ]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    document_content = "".join(
        json.dumps(asdict(item), ensure_ascii=False, separators=(",", ":")) + "\n"
        for item in documents
    )
    exclusions_content = json.dumps(exclusions, ensure_ascii=False, indent=2) + "\n"
    eligible_content = json.dumps(
        {
            "schema_version": "1",
            "set_kind": "image_and_metadata_eligible_products",
            "canonical_ids": eligible_ids,
        },
        ensure_ascii=False,
        indent=2,
    ) + "\n"
    manifest_content = json.dumps(
        {
            "schema_version": "1",
            "counts": {
                "documents": len(documents),
                "metadata_exclusions": len(exclusions),
                "valid_images": len(valid_images),
                "image_and_metadata_eligible_products": len(eligible_ids),
            },
            "artifacts": {
                "metadata-documents.jsonl": _checksum(document_content),
                "metadata-exclusions.json": _checksum(exclusions_content),
                "eligible-product-set.json": _checksum(eligible_content),
            },
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    for name, content in (
        ("metadata-documents.jsonl", document_content),
        ("metadata-exclusions.json", exclusions_content),
        ("eligible-product-set.json", eligible_content),
        ("metadata-manifest.json", manifest_content),
    ):
        _atomic_write(output / name, content)
    print(json.dumps(json.loads(manifest_content)["counts"], sort_keys=True))
    return 0


def _checksum(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(_main())
