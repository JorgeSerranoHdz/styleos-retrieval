"""Produce the full-catalog Development fusion inventory without loading Qwen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.embeddings.development_queries import (
        load_completed_development_queries,
        load_development_query_config,
    )
    from styleos.retrieval.full_catalog_fusion import (
        evaluate_development_fusion,
        load_completed_product_matrices,
        write_development_ranking_bundle,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--job-config", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    job = load_embedding_job_config(args.job_config)
    query_config = load_development_query_config(args.query_config)
    if job.encoder_config_id != query_config.encoder_config_id:
        raise ValueError("product and query contracts use different encoders")
    if job.encoder_config_checksum != query_config.encoder_config_checksum:
        raise ValueError("product and query contracts use different encoder checksums")
    product_output = job.resolve_paths(root)["output_dir"]
    query_output = query_config.resolve_paths(root)["output_dir"]
    products = load_completed_product_matrices(product_output, job_config=job)
    queries = load_completed_development_queries(
        config=query_config, output_dir=query_output
    )
    rankings = evaluate_development_fusion(
        matrices=products,
        query_ids=queries.query_ids,
        query_vectors=queries.vectors,
    )
    rankings_path, manifest_path = write_development_ranking_bundle(
        output_dir=args.output_dir,
        rankings=rankings,
        product_job_config_checksum=job.content_checksum,
        query_config_checksum=query_config.content_checksum,
        query_generation_signature=queries.generation_signature,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "qwen_loaded": False,
                "rankings": str(rankings_path),
                "manifest": str(manifest_path),
                "development_query_count": rankings["development_query_count"],
                "condition_count": rankings["condition_count"],
                "product_count": rankings["product_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
