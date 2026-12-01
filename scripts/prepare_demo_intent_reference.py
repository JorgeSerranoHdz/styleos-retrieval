"""Publish human intent/positive-example review without importing an encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from styleos.configuration import load_frozen_config
from styleos.embeddings.config import load_embedding_job_config
from styleos.embeddings.generation import load_embedding_inputs
from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices


def sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    frozen = load_frozen_config(args.config)
    c = frozen.payload
    if frozen.state != "frozen" or len(c["queries"]) != 3:
        raise ValueError("expected frozen three-request reference-review design")
    source = load_frozen_config(ROOT / c["source_config_path"])
    if source.content_checksum != c["source_config_checksum"]:
        raise ValueError("source config differs")
    for name in ("candidates", "judgments"):
        if sha(ROOT / c[f"source_{name}_path"]) != c[f"source_{name}_checksum"]:
            raise ValueError(f"source {name} differs")
    pool = json.loads((ROOT / c["source_candidates_path"]).read_text())
    if pool["fake"] or pool["config_checksum"] != source.content_checksum:
        raise ValueError("source pool is synthetic or belongs to another config")
    previous = {q["query_id"]: q for q in pool["queries"]}
    reviews = [json.loads(line) for line in
               (ROOT / c["source_judgments_path"]).read_text().splitlines() if line.strip()]
    reviewed = {r["query_id"]: r for r in reviews if r["record_type"] == "query_review"}
    if len({q["query_id"] for q in c["queries"]}) != 3:
        raise ValueError("duplicate query IDs")
    for q in c["queries"]:
        if q["original"] != previous[q["query_id"]]["text"]:
            raise ValueError("original wording changed")
        if reviewed[q["query_id"]]["assessment"] not in {"partial", "no"}:
            raise ValueError("reference review must target weak requests")
    job = load_embedding_job_config(ROOT / source.payload["product_job_config_path"])
    if job.content_checksum != source.payload["product_job_config_checksum"]:
        raise ValueError("source product job differs")
    matrices = load_completed_product_matrices(job.resolve_paths(ROOT)["output_dir"], job_config=job)
    if matrices.generation_signature != pool["product_generation_signature"]:
        raise ValueError("product generation differs")
    paths = job.resolve_paths(ROOT)
    inputs = load_embedding_inputs(
        eligible_set_path=paths["eligible_set_path"],
        metadata_documents_path=paths["metadata_documents_path"],
        image_outcomes_path=paths["image_outcomes_path"], image_dir=paths["image_dir"],
    )
    if tuple(r.canonical_id for r in inputs.records) != matrices.canonical_ids:
        raise ValueError("catalogue/image identity differs")
    if inputs.content_checksum != job.expected_input_checksum:
        raise ValueError("input checksum differs")
    catalog_path = ROOT / source.payload["catalog_path"]
    if sha(catalog_path) != pool["catalog_checksum"]:
        raise ValueError("catalogue checksum differs")
    catalog = {p["canonical_id"]: p for p in
               map(json.loads, catalog_path.read_text().splitlines())}
    output = ROOT / c["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    products = []
    for record in inputs.records:
        p = catalog[record.canonical_id]
        products.append({"canonical_id": record.canonical_id, "name": p["product_name"],
                         "type": p["product_type_name"], "color": p["colour_group_name"],
                         "description": p["detail_description"] or "",
                         "image": os.path.relpath(record.image_path, output)})
    queries = [{**q, "owner_comment": reviewed[q["query_id"]]["comment"],
                "prior_candidate_ids": [p["canonical_id"] for p in previous[q["query_id"]]["candidates"]]}
               for q in c["queries"]]
    payload = {"artifact_kind": "demo_intent_reference_review", "config_checksum": frozen.content_checksum,
               "source_candidates_checksum": c["source_candidates_checksum"],
               "source_judgments_checksum": c["source_judgments_checksum"],
               "catalog_checksum": sha(catalog_path),
               "product_generation_signature": matrices.generation_signature,
               "queries": queries, "products": products}
    manifest = output / "review-data.json"
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError("review evidence exists with different content")
    temp = manifest.with_suffix(".incomplete")
    temp.write_text(encoded)
    temp.replace(manifest)
    payload["review_data_checksum"] = sha(manifest)
    template = (ROOT / "scripts/templates/demo-intent-reference.html").read_text()
    raw = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    page = output / "inspection.html"
    temp = page.with_suffix(".incomplete")
    temp.write_text(template.replace("__DATA__", raw))
    temp.replace(page)
    print(json.dumps({"status": "ready_for_human_review", "model_loaded": False,
                      "product_count": len(products), "query_count": len(queries), "page": str(page)}))


if __name__ == "__main__":
    main()
