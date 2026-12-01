"""Compare approved planning, untyped ranking and a labelled source oracle."""

import argparse
import hashlib
import json
import time
from itertools import islice, zip_longest
from pathlib import Path

import numpy as np
import serve_retrieval as demo
from run_query_expansion import write_json

from styleos.retrieval.evidence_queries import validate_queries

QUERIES = demo.ROOT / "configs/evaluation/studies/cultural-oracle-queries-r6.json"


def interleave(branches):
    items = (i for level in zip_longest(*branches) for i in level if i is not None)
    return list(islice(dict.fromkeys(items), demo.LIMIT))


def inputs(directory, fake, oracle):
    frozen = {
        "fake": fake,
        "queries_sha256": hashlib.sha256(QUERIES.read_bytes()).hexdigest(),
        "oracle_sha256": hashlib.sha256(oracle.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "demo": demo.protocol(),
    }
    path = directory / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError("different oracle study inputs already saved")
    write_json(path, frozen)
    rows = json.loads(QUERIES.read_text())
    source = json.loads(oracle.read_text())
    if source["queries_sha256"] != frozen["queries_sha256"]:
        raise ValueError("oracle belongs to different requests")
    if set(source["cases"]) != {r["id"] for r in rows}:
        raise ValueError("incomplete source oracle")
    for case in source["cases"].values():
        validate_queries(json.dumps({"queries": case["queries"]}), case["passages"])
    return rows, source["cases"]


def plan(directory, fake, rows):
    products = demo.catalog()
    vocabulary = {p["product_type_name"] for p in products.values()}
    path = directory / "baseline.json"
    results = json.loads(path.read_text()) if path.exists() else []
    if [r["id"] for r in results] != [r["id"] for r in rows[: len(results)]]:
        raise ValueError("baseline prefix differs")
    if len(results) == len(rows):
        return
    runtime = {}
    try:
        with demo.planner(directory, fake, runtime, parallel_slots=1) as generate:
            for row in rows[len(results) :]:
                start = time.monotonic()
                result = {"id": row["id"]}
                if row["mode"] == "item":
                    result["plan"] = None
                else:
                    result["raw"] = generate(row["query"])
                    result["plan"] = demo.validate_plan(result["raw"], vocabulary)
                result["seconds"] = time.monotonic() - start
                results.append(result)
                write_json(path, results)
                print("planned", row["id"], flush=True)
    finally:
        write_json(directory / "planner-runtime.json", runtime)


def rankings(rows, baseline, oracle, matrices, products, vectors):
    results = {}
    for row, base in zip(rows, baseline, strict=True):
        if row["id"] != base["id"]:
            raise ValueError("baseline order differs")
        plan = base["plan"]
        if plan:
            searches = plan["searches"]
            a = demo.rank_branches(
                matrices,
                products,
                searches,
                [vectors[s["description"]] for s in searches],
            )
        else:
            a = demo.rank_direct(matrices, vectors[row["query"]])
        b = c = a
        if row["search"]:
            b = interleave(
                [
                    demo.rank_direct(matrices, vectors[s["description"]])
                    for s in plan["searches"]
                ]
            )
            source_queries = oracle[row["id"]]["queries"]
            c = (
                interleave(
                    [
                        demo.rank_direct(matrices, vectors[q["text"]])
                        for q in source_queries
                    ]
                )
                if source_queries
                else b
            )
        results[row["id"]] = {"A": a, "B": b, "C": c}
        if not row["search"] and not a == b == c:
            raise AssertionError("control changed")
    return results


def rank(directory, fake, rows, oracle, replay=False):
    baseline = json.loads((directory / "baseline.json").read_text())
    if len(baseline) != len(rows):
        raise ValueError("incomplete baseline")
    texts = []
    for row, base in zip(rows, baseline, strict=True):
        texts.extend(s["description"] for s in base["plan"]["searches"]) if base[
            "plan"
        ] else texts.append(row["query"])
        texts.extend(q["text"] for q in oracle[row["id"]]["queries"])
    texts = list(dict.fromkeys(texts))
    if len(texts) > 100:
        raise ValueError("preregistered vector budget exceeded")
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    products = demo.catalog()
    runtime = {"texts": len(texts)}
    if replay:
        if json.loads((directory / "vector-texts.json").read_text()) != texts:
            raise ValueError("saved vector text order differs")
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    else:
        start = time.monotonic()
        if fake:
            adapter = demo.DeterministicFakeEncoder()
        else:
            from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

            runtime["available_gib_before_load"] = demo.require_memory_headroom(8)
            adapter = Qwen3VLEmbeddingAdapter(
                demo.load_encoder_config(demo.ENCODER),
                batch_size=1,
                project_root=demo.ROOT,
                visual_token_budget=256,
            )
        vectors = np.asarray(
            demo.validate_embedding_batch(adapter.encode_queries(texts), len(texts)),
            dtype=np.float32,
        )
        runtime["seconds"] = time.monotonic() - start
        np.save(directory / "vectors.npy", vectors, allow_pickle=False)
        write_json(directory / "vector-texts.json", texts)
        write_json(directory / "embedding-runtime.json", runtime)
    result = rankings(
        rows,
        baseline,
        oracle,
        matrices,
        products,
        dict(zip(texts, vectors, strict=True)),
    )
    path = directory / "rankings.json"
    if replay:
        if json.loads(path.read_text()) != result:
            raise ValueError("saved rankings do not reproduce")
        print("replayed", len(result) * 3, "top tens; four exact controls")
    else:
        write_json(path, result)
        print("ranked", len(result), "requests;", len(texts), "vectors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("plan", "rank", "replay"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--oracle", type=Path, required=True)
    cli.add_argument("--fake", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, oracle = inputs(args.output, args.fake, args.oracle)
    with demo.model_lock():
        if args.stage == "plan":
            plan(args.output, args.fake, rows)
        else:
            rank(args.output, args.fake, rows, oracle, args.stage == "replay")


if __name__ == "__main__":
    main()
