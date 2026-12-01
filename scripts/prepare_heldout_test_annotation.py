"""Rank the three frozen Test systems and publish their blind human pool."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.canonical import canonical_content_bytes
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices
    from styleos.retrieval.fusion_evaluation import write_blinded_annotation_html

    parser = argparse.ArgumentParser()
    parser.add_argument("--job-config", type=Path, required=True)
    parser.add_argument("--test-config", type=Path, required=True)
    parser.add_argument("--query-dir", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    contract = json.loads(args.test_config.read_text(encoding="utf-8"))
    if contract.get("selected_systems") != ["text_only", "image_only", "weighted_rrf_alpha_0_80"]:
        raise ValueError("Test systems are not frozen")
    job = load_embedding_job_config(args.job_config)
    products = load_completed_product_matrices(job.resolve_paths(root)["output_dir"], job_config=job)
    vectors = np.load(args.query_dir / "test-queries.f32.npy")
    query_ids = json.loads((args.query_dir / "query-ids.json").read_text())["query_ids"]
    queries = {row["query_id"]: row["text"] for row in contract["queries"]}
    if vectors.shape != (12, 2048) or query_ids != list(queries):
        raise ValueError("Test query artifacts differ from the frozen contract")
    ids = np.asarray(products.canonical_ids, dtype=str)
    rankings: list[dict[str, object]] = []
    pool: dict[str, set[str]] = {query_id: set() for query_id in query_ids}
    for query_id, query in zip(query_ids, vectors, strict=True):
        image_scores, text_scores = products.image @ query, products.text @ query
        image_order = np.lexsort((ids, -image_scores))
        text_order = np.lexsort((ids, -text_scores))
        image_ranks, text_ranks = np.empty(len(ids), int), np.empty(len(ids), int)
        image_ranks[image_order], text_ranks[text_order] = np.arange(1, len(ids) + 1), np.arange(1, len(ids) + 1)
        rrf = 0.8 / (60 + image_ranks) + 0.2 / (60 + text_ranks)
        conditions = {"image_only": image_order, "text_only": text_order, "weighted_rrf_alpha_0_80": np.lexsort((ids, -rrf))}
        for system, order in conditions.items():
            selected = [products.canonical_ids[int(position)] for position in order[:10]]
            rankings.append({"query_id": query_id, "system": system, "canonical_ids": selected})
            pool[query_id].update(selected)
    article = {}
    for line in args.catalog.read_text(encoding="utf-8").splitlines():
        row = json.loads(line); article[row["canonical_id"]] = row["article_id"]
    visible = []
    for query_id in query_ids:
        for canonical_id in sorted(pool[query_id], key=lambda item: hashlib.sha256(f"heldout-test-r1\0{query_id}\0{item}".encode()).hexdigest()):
            image = args.image_dir / f"{article[canonical_id]}.jpg"
            if not image.is_file(): raise ValueError("pooled Test image is missing")
            visible.append({"query_id":query_id,"query_text":queries[query_id],"canonical_id":canonical_id,"image_path":os.path.relpath(image,args.output_dir)})
    if len(visible) > 360: raise ValueError("Test pool exceeds its frozen ceiling")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checksum = "sha256:" + hashlib.sha256(canonical_content_bytes(visible)).hexdigest()
    pool_artifact = {"artifact_kind":"heldout_test_blinded_pool","pool_checksum":checksum,"pair_count":len(visible),"rows":visible}
    (args.output_dir / "hidden-rankings.json").write_text(json.dumps({"systems":contract["selected_systems"],"rankings":rankings},indent=2,ensure_ascii=False)+"\n")
    (args.output_dir / "judgment-pool.json").write_text(json.dumps(pool_artifact,indent=2,ensure_ascii=False)+"\n")
    write_blinded_annotation_html(args.output_dir / "annotation.html", pool_artifact, storage_namespace="styleos-heldout-test-r1", export_filename="heldout-test-judgments.jsonl")
    print(json.dumps({"status":"awaiting_human_judgments","qwen_loaded":False,"pair_count":len(visible),"annotation":str(args.output_dir / "annotation.html")},sort_keys=True))

if __name__ == "__main__": main()
