"""Prepare, fake-test and run the owner's five-query candidate coverage study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from styleos.configuration import load_frozen_config
from styleos.embeddings.config import load_embedding_job_config, load_encoder_config
from styleos.embeddings.contracts import validate_embedding_batch
from styleos.retrieval.candidate_coverage import rank_candidates
from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices


def checksum(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".incomplete")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def contract(path):
    config = load_frozen_config(path)
    c = config.payload
    if config.state != "frozen" or c.get("split") != "development":
        raise ValueError("expected frozen Development contract")
    rows = c["queries"]
    if len(rows) != 5 or len({r["query_id"] for r in rows}) != 5:
        raise ValueError("expected five unique demo queries")
    if any(not r["text"].strip() for r in rows):
        raise ValueError("empty query")
    encoder = load_encoder_config(ROOT / c["encoder_config_path"])
    job = load_embedding_job_config(ROOT / c["product_job_config_path"])
    if encoder.content_checksum != c["encoder_config_checksum"]:
        raise ValueError("encoder checksum differs")
    if job.content_checksum != c["product_job_config_checksum"]:
        raise ValueError("product config checksum differs")
    if job.encoder_config_checksum != encoder.content_checksum:
        raise ValueError("query and product encoders differ")
    if c["candidates_per_modality"] != 100 or c["timeout_seconds"] > 540:
        raise ValueError("experiment bounds differ")
    return config, encoder, job


def official_products(job):
    return load_completed_product_matrices(job.resolve_paths(ROOT)["output_dir"], job_config=job)


def encode(config, encoder_config, output, fake):
    rows = config.payload["queries"]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "query-manifest.json").exists():
        return load_vectors(config, output, fake)
    adapter = None
    vectors = []
    start = time.monotonic()
    for index, row in enumerate(rows):
        chunk = output / f"query-{index}.json"
        if chunk.exists():
            saved = json.loads(chunk.read_text())
            if (saved["config_checksum"] != config.content_checksum
                    or saved["query"] != row or saved["fake"] != fake):
                raise ValueError("existing chunk lineage differs")
            vector = validate_embedding_batch((saved["vector"],), 1)[0]
        else:
            if fake:
                vector = tuple(1.0 if n == index else 0.0 for n in range(2048))
            else:
                if adapter is None:
                    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
                    adapter = Qwen3VLEmbeddingAdapter(
                        encoder_config, batch_size=1, project_root=ROOT, visual_token_budget=256
                    )
                vector = validate_embedding_batch(adapter.encode_queries((row["text"],)), 1)[0]
            write_json(chunk, {"config_checksum": config.content_checksum,
                               "query": row, "fake": fake, "vector": vector})
        vectors.append(vector)
        write_json(output / "progress.json", {"status": "running", "completed": index + 1,
                   "total": len(rows), "elapsed_seconds": time.monotonic() - start})
    matrix = np.asarray(vectors, dtype=np.float32)
    path = output / "query-vectors.f32.npy"
    with path.with_suffix(".incomplete").open("wb") as stream:
        np.save(stream, matrix)
    path.with_suffix(".incomplete").replace(path)
    write_json(output / "query-manifest.json", {
        "status": "complete", "fake": fake, "config_checksum": config.content_checksum,
        "encoder_config_checksum": encoder_config.content_checksum,
        "queries": rows, "vector_checksum": checksum(path),
        "elapsed_seconds": time.monotonic() - start,
        "runtime": adapter.describe_runtime() if adapter else {"mode": "fake_or_resumed"},
    })
    return matrix


def load_vectors(config, output, fake):
    manifest = json.loads((output / "query-manifest.json").read_text())
    path = output / "query-vectors.f32.npy"
    if (manifest["status"] != "complete" or manifest["fake"] != fake
            or manifest["config_checksum"] != config.content_checksum
            or manifest["encoder_config_checksum"] != config.payload["encoder_config_checksum"]
            or manifest["queries"] != config.payload["queries"]
            or manifest["vector_checksum"] != checksum(path)):
        raise ValueError("query vector lineage differs")
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (5, 2048) or matrix.dtype != np.float32:
        raise ValueError("query shape or dtype differs")
    validate_embedding_batch(tuple(tuple(row) for row in matrix), 5)
    return matrix


def publish(config, job, output, fake):
    vectors = load_vectors(config, output, fake)
    if fake:
        ids = tuple(f"fake:{n:03}" for n in range(24))
        rng = np.random.default_rng(13)
        text = rng.normal(size=(24, 2048)).astype(np.float32)
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        image = text[::-1].copy()
        catalog = {i: {"product_type_name": "Synthetic", "product_name": i} for i in ids}
        image_paths = {}
        generation = "fake"
    else:
        from styleos.embeddings.generation import load_embedding_inputs
        matrices = official_products(job)
        ids, text, image = matrices.canonical_ids, matrices.text, matrices.image
        paths = job.resolve_paths(ROOT)
        inputs = load_embedding_inputs(
            eligible_set_path=paths["eligible_set_path"],
            metadata_documents_path=paths["metadata_documents_path"],
            image_outcomes_path=paths["image_outcomes_path"], image_dir=paths["image_dir"],
        )
        if tuple(r.canonical_id for r in inputs.records) != ids:
            raise ValueError("image input order differs")
        if inputs.content_checksum != job.expected_input_checksum:
            raise ValueError("catalogue input checksum differs")
        image_paths = {r.canonical_id: os.path.relpath(r.image_path, output) for r in inputs.records}
        catalog = {r["canonical_id"]: r for r in map(json.loads,
                   (ROOT / config.payload["catalog_path"]).read_text().splitlines())}
        generation = matrices.generation_signature
    result = []
    for row, vector in zip(config.payload["queries"], vectors, strict=True):
        candidates = rank_candidates(identifiers=ids, query=vector, text=text,
                    image=image, limit=config.payload["candidates_per_modality"])
        for item in candidates:
            source = catalog[item["canonical_id"]]
            item.update({"type": source["product_type_name"], "name": source["product_name"],
                         "image": image_paths.get(item["canonical_id"], ""),
                         "color": source.get("colour_group_name", ""),
                         "description": source.get("detail_description") or ""})
        result.append({**row, "candidates": candidates})
    payload = {"artifact_kind": "demo_candidate_coverage", "fake": fake,
               "config_checksum": config.content_checksum,
               "query_manifest_checksum": checksum(output / "query-manifest.json"),
               "product_generation_signature": generation,
               "catalog_checksum": None if fake else checksum(ROOT / config.payload["catalog_path"]),
               "product_count": len(ids), "candidate_limit": 100, "queries": result}
    write_json(output / "candidates.json", payload)
    payload["candidates_checksum"] = checksum(output / "candidates.json")
    raw = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    template = (ROOT / "scripts/templates/demo-candidate-coverage.html").read_text()
    temp = output / "inspection.html.incomplete"
    temp.write_text(template.replace("__DATA__", raw))
    temp.replace(output / "inspection.html")
    write_json(output / "progress.json", {"status": "complete", "completed": 5, "total": 5,
                                         "page": str(output / "inspection.html")})
    return {"status": "complete", "fake": fake, "product_count": len(ids),
            "query_count": 5, "page": str(output / "inspection.html")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "fake", "run", "publish", "worker"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config, encoder, job = contract(args.config)
    base = ROOT / config.payload["output_dir"]
    if args.command == "preflight":
        products = official_products(job)
        print(json.dumps({"status": "ready", "model_loaded": False,
              "product_count": len(products.canonical_ids), "queries": config.payload["queries"]}))
    elif args.command == "fake":
        encode(config, encoder, base / "fake", True)
        print(json.dumps(publish(config, job, base / "fake", True)))
    elif args.command == "publish":
        print(json.dumps(publish(config, job, base / "official", False)))
    elif args.command == "worker":
        import psutil
        available = psutil.virtual_memory().available / 2**30
        if available < config.payload["minimum_available_memory_gib"]:
            raise RuntimeError(f"memory gate: {available:.2f} GiB available; model not loaded")
        write_json(base / "official/progress.json", {"status": "starting", "completed": 0,
                                                    "total": 5, "pid": os.getpid()})
        encode(config, encoder, base / "official", False)
        print(json.dumps(publish(config, job, base / "official", False)))
    else:
        # Prove the identical pipeline works without a model before launching it.
        load_vectors(config, base / "fake", True)
        official_products(job)
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker",
                                   "--config", str(args.config.resolve())], start_new_session=True)
        try:
            code = process.wait(timeout=config.payload["timeout_seconds"])
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            write_json(base / "official/progress.json", {"status": "interrupted", "total": 5})
            raise
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
