"""Prepare the fixed full-catalog Development human-review bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.development_queries import load_development_query_config
    from styleos.retrieval.full_catalog_fusion import (
        prepare_development_annotation_bundle,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--presentation-seed", default="hm-menswear-full-catalog-development-r1"
    )
    args = parser.parse_args()
    rankings = json.loads(args.rankings.read_text(encoding="utf-8"))
    if not isinstance(rankings, dict):
        raise TypeError("rankings must contain a JSON object")
    query_config = load_development_query_config(args.query_config)
    manifest = prepare_development_annotation_bundle(
        rankings=rankings,
        rankings_path=args.rankings,
        query_text_by_id={query.query_id: query.text for query in query_config.queries},
        query_config_checksum=query_config.content_checksum,
        catalog_path=args.catalog,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        presentation_seed=args.presentation_seed,
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "qwen_loaded": False,
                "pair_count": manifest["pair_count"],
                "annotation": str(args.output_dir / "annotation.html"),
                "manifest": str(args.output_dir / "manifest.json"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
