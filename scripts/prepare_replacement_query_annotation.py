"""Publish a blinded supplemental page for one revised Development query."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _checksum(value: object) -> str:
    from styleos.canonical import canonical_content_bytes

    return "sha256:" + hashlib.sha256(canonical_content_bytes(value)).hexdigest()


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.retrieval.fusion_evaluation import write_blinded_annotation_html

    parser = argparse.ArgumentParser()
    parser.add_argument("--full-pool", type=Path, required=True)
    parser.add_argument("--query-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.full_pool.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("rows"), list):
        raise TypeError("full pool is malformed")
    rows = [row for row in raw["rows"] if isinstance(row, dict) and row.get("query_id") == args.query_id]
    if not rows or any(set(row) != {"query_id", "query_text", "canonical_id", "image_path"} for row in rows):
        raise ValueError("replacement query pool is malformed")
    pool = {
        "schema_version": "1",
        "artifact_kind": "full_catalog_development_replacement_query_pool",
        "parent_pool_checksum": raw.get("pool_checksum"),
        "query_id": args.query_id,
        "pair_count": len(rows),
        "pool_checksum": _checksum(rows),
        "rows": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "judgment-pool.json").write_text(
        json.dumps(pool, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_blinded_annotation_html(
        args.output_dir / "annotation.html",
        pool,
        storage_namespace="styleos-full-catalog-development-r2-replacement",
        export_filename="full-catalog-development-r2-replacement-judgments.jsonl",
    )
    print(json.dumps({"status": "awaiting_human_judgments", "qwen_loaded": False, "pair_count": len(rows), "annotation": str(args.output_dir / "annotation.html")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
