"""Run the owner-directed cultural heldout test with frozen retrieval systems."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np


class CulturalHeldoutError(ValueError):
    """Raised when the owner-directed heldout contract is not reproducible."""


def _required_string(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise CulturalHeldoutError(f"{key} is required")
    return value


def _contract(path: Path, root: Path) -> tuple[Mapping[str, object], dict[str, Path]]:
    from styleos.configuration import load_frozen_config
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.reranking.config import load_reranker_config

    frozen = load_frozen_config(path)
    payload = frozen.payload
    if frozen.config_id != "hm-menswear-reranker-cultural-heldout-r1" or frozen.state != "frozen":
        raise CulturalHeldoutError("cultural Test contract is not frozen r1")
    if payload.get("purpose") != "owner-directed exploratory heldout evaluation of frozen retrieval systems":
        raise CulturalHeldoutError("cultural Test purpose differs")
    if payload.get("candidate_count") != 100 or payload.get("top_k") != 10 or payload.get("human_ceiling") != 150:
        raise CulturalHeldoutError("cultural Test retrieval limits differ")
    if payload.get("selected_systems") != ["text_only", "image_only", "reranker_image_100"]:
        raise CulturalHeldoutError("cultural Test systems differ")
    queries = payload.get("queries")
    if not isinstance(queries, list) or len(queries) != 5:
        raise CulturalHeldoutError("cultural Test requires five frozen queries")
    identifiers = [_required_string(cast(Mapping[str, object], item), "query_id") for item in queries if isinstance(item, Mapping)]
    if len(identifiers) != 5 or len(set(identifiers)) != 5:
        raise CulturalHeldoutError("cultural query identities differ")
    if any(not _required_string(cast(Mapping[str, object], item), "text") for item in queries if isinstance(item, Mapping)):
        raise CulturalHeldoutError("cultural query text differs")
    job_path = root / _required_string(payload, "product_job_config_path")
    job = load_embedding_job_config(job_path)
    if payload.get("product_job_config_checksum") != job.content_checksum:
        raise CulturalHeldoutError("product job lineage differs")
    reranker = load_reranker_config(root / "configs/model-setup/qwen3-vl-reranker-2b-r1.json")
    if payload.get("reranker_config_id") != reranker.config_id or payload.get("reranker_config_checksum") != reranker.content_checksum:
        raise CulturalHeldoutError("reranker lineage differs")
    output = root / _required_string(payload, "output_dir")
    return payload, {"output": output, "job": job_path}


def _queries(contract: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    raw = cast(list[Mapping[str, object]], contract["queries"])
    return tuple((_required_string(item, "query_id"), _required_string(item, "text")) for item in raw)


def _query_artifacts(output: Path) -> tuple[np.ndarray, tuple[str, ...]]:
    manifest_path = output / "query-manifest.json"
    vectors_path = output / "query-vectors.f32.npy"
    identifiers_path = output / "query-ids.json"
    if not all(path.is_file() for path in (manifest_path, vectors_path, identifiers_path)):
        raise CulturalHeldoutError("query vectors are not complete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping) or manifest.get("status") != "complete" or manifest.get("query_count") != 5:
        raise CulturalHeldoutError("query vector manifest differs")
    identifiers = json.loads(identifiers_path.read_text(encoding="utf-8")).get("query_ids")
    if not isinstance(identifiers, list) or len(identifiers) != 5 or not all(isinstance(item, str) for item in identifiers):
        raise CulturalHeldoutError("query IDs differ")
    vectors = np.load(vectors_path)
    if vectors.shape != (5, 2048) or vectors.dtype != np.dtype("float32") or not bool(np.isfinite(vectors).all()):
        raise CulturalHeldoutError("query vector matrix differs")
    return vectors, tuple(identifiers)


def _stable_order(scores: np.ndarray, identifiers: np.ndarray) -> np.ndarray:
    return np.lexsort((identifiers, -scores))


def _preflight(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices

    job = load_embedding_job_config(paths["job"])
    products = load_completed_product_matrices(job.resolve_paths(root)["output_dir"], job_config=job)
    return {
        "status": "ready",
        "qwen_loaded": False,
        "query_count": 5,
        "product_count": len(products.canonical_ids),
        "systems": contract["selected_systems"],
        "reranker_pair_count": 500,
        "human_ceiling": contract["human_ceiling"],
        "output_dir": str(paths["output"]),
    }


def _generate_queries(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.config import load_encoder_config
    from styleos.embeddings.contracts import validate_embedding_batch

    encoder_config = load_encoder_config(root / "configs/model-setup/qwen3-vl-embedding-2b-r3.json")
    if contract.get("encoder_config_id") != encoder_config.config_id or contract.get("encoder_config_checksum") != encoder_config.content_checksum:
        raise CulturalHeldoutError("encoder lineage differs")
    query_rows = _queries(contract)
    output = paths["output"]
    adapter = Qwen3VLEmbeddingAdapter(encoder_config, batch_size=1, project_root=root, visual_token_budget=256)
    vectors = np.asarray(validate_embedding_batch(adapter.encode_queries(tuple(text for _, text in query_rows)), 5), dtype=np.float32)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "query-vectors.f32.npy", vectors)
    (output / "query-ids.json").write_text(json.dumps({"query_ids": [query_id for query_id, _ in query_rows]}, indent=2) + "\n", encoding="utf-8")
    (output / "query-manifest.json").write_text(json.dumps({"status":"complete","query_count":5,"dimension":2048,"test_config_checksum":contract.get("content_checksum"),"encoder_config_checksum":encoder_config.content_checksum}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"status":"complete","qwen_loaded":True,"query_count":5,"output_dir":str(output)}


def _rank(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.embeddings.generation import load_embedding_inputs
    from styleos.reranking.adapters import Qwen3VLRerankerAdapter
    from styleos.reranking.config import load_reranker_config
    from styleos.reranking.contracts import RerankerProduct
    from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices

    job = load_embedding_job_config(paths["job"])
    products = load_completed_product_matrices(job.resolve_paths(root)["output_dir"], job_config=job)
    vectors, query_ids = _query_artifacts(paths["output"])
    query_texts = dict(_queries(contract))
    if tuple(query_texts) != query_ids:
        raise CulturalHeldoutError("query text and vector order differs")
    inputs = load_embedding_inputs(
        eligible_set_path=job.resolve_paths(root)["eligible_set_path"],
        metadata_documents_path=job.resolve_paths(root)["metadata_documents_path"],
        image_outcomes_path=job.resolve_paths(root)["image_outcomes_path"],
        image_dir=job.resolve_paths(root)["image_dir"],
    )
    if tuple(record.canonical_id for record in inputs.records) != products.canonical_ids:
        raise CulturalHeldoutError("catalog records and matrices differ")
    by_id = {record.canonical_id: RerankerProduct(record.canonical_id, record.document, record.image_path) for record in inputs.records}
    reranker = load_reranker_config(root / "configs/model-setup/qwen3-vl-reranker-2b-r1.json")
    adapter = Qwen3VLRerankerAdapter(reranker, project_root=root)
    identifiers = np.asarray(products.canonical_ids, dtype=str)
    rows: list[dict[str, object]] = []
    for query_id, vector in zip(query_ids, vectors, strict=True):
        text_order = _stable_order(np.asarray(products.text @ vector, dtype=np.float64), identifiers)
        image_order = _stable_order(np.asarray(products.image @ vector, dtype=np.float64), identifiers)
        candidates = [by_id[products.canonical_ids[int(index)]] for index in image_order[:100]]
        scores = adapter.score_pairs(query_texts[query_id], candidates)
        candidate_ids = np.asarray([product.canonical_id for product in candidates], dtype=str)
        reranked = _stable_order(np.asarray(scores, dtype=np.float64), candidate_ids)
        for system, order in (("text_only", text_order), ("image_only", image_order)):
            rows.append({"query_id":query_id,"system":system,"canonical_ids":[products.canonical_ids[int(index)] for index in order[:10]]})
        rows.append({"query_id":query_id,"system":"reranker_image_100","canonical_ids":[str(candidate_ids[int(index)]) for index in reranked[:10]]})
    artifact = {"artifact_kind":"reranker_cultural_heldout_rankings","artifact_mode":"official","test_config_checksum":contract.get("content_checksum"),"query_count":5,"systems":contract["selected_systems"],"rankings":rows,"runtime":adapter.describe_runtime()}
    destination = paths["output"] / "rankings.json"
    destination.write_text(json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"status":"complete","qwen_loaded":True,"ranking_path":str(destination),"ranking_count":len(rows)}


def _prepare_annotation(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.embeddings.generation import load_embedding_inputs
    from styleos.retrieval.fusion_evaluation import write_blinded_annotation_html

    rankings = json.loads((paths["output"] / "rankings.json").read_text(encoding="utf-8"))
    if not isinstance(rankings, Mapping) or rankings.get("artifact_mode") != "official" or rankings.get("systems") != contract["selected_systems"]:
        raise CulturalHeldoutError("official ranking artifact differs")
    rows = rankings.get("rankings")
    if not isinstance(rows, list) or len(rows) != 15:
        raise CulturalHeldoutError("ranking rows differ")
    job = load_embedding_job_config(paths["job"])
    inputs = load_embedding_inputs(eligible_set_path=job.resolve_paths(root)["eligible_set_path"], metadata_documents_path=job.resolve_paths(root)["metadata_documents_path"], image_outcomes_path=job.resolve_paths(root)["image_outcomes_path"], image_dir=job.resolve_paths(root)["image_dir"])
    image_by_id = {record.canonical_id: record.image_path for record in inputs.records}
    query_texts = dict(_queries(contract))
    pool: dict[str, set[str]] = {query_id: set() for query_id in query_texts}
    for row in rows:
        if not isinstance(row, Mapping):
            raise CulturalHeldoutError("ranking row is malformed")
        query_id, canonical_ids = row.get("query_id"), row.get("canonical_ids")
        if not isinstance(query_id, str) or query_id not in pool or not isinstance(canonical_ids, list):
            raise CulturalHeldoutError("ranking row differs")
        pool[query_id].update(cast(list[str], canonical_ids))
    visible: list[dict[str, str]] = []
    for query_id, values in pool.items():
        for canonical_id in sorted(values, key=lambda item: hashlib.sha256(f"reranker-cultural-r1\0{query_id}\0{item}".encode()).hexdigest()):
            image = image_by_id.get(canonical_id)
            if image is None:
                raise CulturalHeldoutError("pooled image is missing")
            visible.append({"query_id":query_id,"query_text":query_texts[query_id],"canonical_id":canonical_id,"image_path":os.path.relpath(image, paths["output"])})
    if len(visible) > 150:
        raise CulturalHeldoutError("human review pool exceeds ceiling")
    pool_artifact = {"artifact_kind":"reranker_cultural_heldout_blinded_pool","pair_count":len(visible),"rows":visible}
    (paths["output"] / "judgment-pool.json").write_text(json.dumps(pool_artifact,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    write_blinded_annotation_html(paths["output"] / "annotation.html", pool_artifact, storage_namespace="styleos-reranker-cultural-heldout-r1", export_filename="reranker-cultural-heldout-judgments.jsonl")
    return {"status":"awaiting_human_judgments","qwen_loaded":False,"pair_count":len(visible),"annotation":str(paths["output"] / "annotation.html")}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "generate-queries", "rank", "prepare-annotation"))
    parser.add_argument("--test-config", type=Path, required=True)
    args = parser.parse_args()
    contract, paths = _contract(args.test_config, root)
    if args.command == "preflight": result = _preflight(contract, paths, root)
    elif args.command == "generate-queries": result = _generate_queries(contract, paths, root)
    elif args.command == "rank": result = _rank(contract, paths, root)
    else: result = _prepare_annotation(contract, paths, root)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
