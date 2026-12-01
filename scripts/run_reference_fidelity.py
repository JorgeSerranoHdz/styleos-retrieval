"""Run the local, source-assisted reference fidelity comparison from frozen inputs."""

import argparse
import time
from pathlib import Path

import numpy as np
import serve_retrieval as demo
from review_oracle_ceiling import build
from run_hosted_stylist import digest, freeze, model_lock, read
from run_oracle_ceiling import interleave, plan
from run_query_expansion import write_json

AUDIT = demo.ROOT / "docs/audit"
QUERIES = demo.ROOT / "configs/evaluation/studies/reference-fidelity-r16-queries.json"
EVIDENCE = AUDIT / "reference-fidelity-r16-evidence.json"


def rank(directory, rows, evidence, fake, replay):
    baseline = read(directory / "baseline.json")
    if [r["id"] for r in baseline] != [r["id"] for r in rows]:
        raise ValueError("incomplete baseline")
    descriptions = {}
    for row in baseline:
        descriptions[row["id"]] = [s["description"] for s in row["plan"]["searches"]]
    texts = list(
        dict.fromkeys(
            t
            for row in rows
            for t in descriptions[row["id"]] + evidence[row["id"]]["texts"]
        )
    )
    if not 0 < len(texts) <= 60:
        raise ValueError("embedding budget exceeded")
    path = directory / "vectors.npy"
    metadata = directory / "encoding.json"
    if replay or metadata.exists():
        saved = read(metadata)
        if texts != saved["texts"] or digest(path) != saved["sha256"]:
            raise ValueError("stored encoding differs")
        vectors = np.load(path, allow_pickle=False)
    else:
        start = time.monotonic()
        if fake:
            adapter = demo.DeterministicFakeEncoder()
        else:
            from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

            demo.require_memory_headroom(8)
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
        np.save(path, vectors, allow_pickle=False)
        write_json(
            metadata,
            {
                "texts": texts,
                "sha256": digest(path),
                "seconds": time.monotonic() - start,
            },
        )
    by_text = dict(zip(texts, vectors, strict=True))
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    catalog = demo.catalog()
    branches = {t: demo.rank_direct(matrices, vector) for t, vector in by_text.items()}
    feeds = {}
    for row, base in zip(rows, baseline, strict=True):
        case = row["id"]
        items = descriptions[case]
        typed = demo.rank_branches(
            matrices, catalog, base["plan"]["searches"], [by_text[t] for t in items]
        )
        common = interleave([branches[t] for t in items])
        source = interleave([branches[t] for t in evidence[case]["texts"]])
        if row["family"] == "occasion":
            common = source = typed
        # The shared photo renderer expects three slots. A/B are both Bonsai here.
        feeds[case] = {"A": typed, "B": common, "C": source}
    output = directory / "rankings.json"
    if replay or output.exists():
        if read(output) != feeds:
            raise ValueError("rankings do not replay")
    else:
        write_json(output, feeds)
    print(len(texts), "vectors and", len(feeds), "cases verified")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("plan", "rank", "replay", "panels"))
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    rows, evidence = read(QUERIES), read(EVIDENCE)
    if list(evidence) != [r["id"] for r in rows] or len(rows) != 6:
        raise ValueError("unregistered input set")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with model_lock():
        paths = [
            QUERIES,
            EVIDENCE,
            Path(__file__),
            AUDIT / "reference-fidelity-r16.md",
            demo.ROOT / "scripts/serve_retrieval.py",
            demo.ROOT / "scripts/run_oracle_ceiling.py",
        ]
        freeze(
            output,
            {
                "fake": args.fake,
                "inputs": {p.name: digest(p) for p in paths},
                "demo": demo.protocol(),
            },
        )
        if args.stage == "plan":
            plan(output, args.fake, rows)
        elif args.stage == "panels":
            build(output, rows=rows)
        else:
            rank(output, rows, evidence, args.fake, args.stage == "replay")


if __name__ == "__main__":
    main()
