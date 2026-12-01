"""Compare catalogue-supported scopes with the unchanged local discovery policy."""

import argparse
import fcntl
import time
from collections import Counter
from itertools import islice, zip_longest
from pathlib import Path

import numpy as np
import run_transfer_comparison as frozen
from run_query_expansion import write_json
from serve_retrieval import catalog, rank_branches

SPEC = frozen.ROOT / "configs/evaluation/studies/catalog-scope-r1.json"
OUT = frozen.ROOT / "data/derived/evaluation/catalog-scope-r1"
DEV = (
    frozen.ROOT
    / "data/derived/evaluation/cultural-context-r4/official/cc-05-plans.json"
)


def supported_scope(original, order, types, designs):
    counts = Counter()
    seen = set()
    for index in order:
        design = designs[index]
        if design in seen:
            continue
        seen.add(design)
        counts[types[index]] += 1
        if len(seen) == 12:
            break
    if len(seen) == 12 and not any(counts[k] for k in original):
        common = counts.most_common(2)
        if common[0][1] >= 8:
            return (common[0][0],), counts
        if len(common) == 2 and common[1][1] >= 3 and sum(n for _, n in common) >= 10:
            return tuple(k for k, _ in common), counts
    return original, counts


def compare(plan, vectors, matrices, products, ids, types, colors, designs):
    branches = []
    alternatives = []

    def ranked(scope, vector, mask):
        hits = frozen.search_product_types(
            identifiers=ids,
            product_types=types,
            allowed_types=scope,
            query=vector,
            text=matrices.text,
            image=matrices.image,
            eligibility=mask,
        )
        return [h.canonical_id for h in hits]

    for search, vector in zip(plan, vectors, strict=True):
        description = search["description"]
        original = frozen.resolve_product_types(description, search["types"])
        palette = frozen.explicit_color_groups(description)
        mask = np.isin(colors, palette) if palette else None
        start = time.perf_counter()
        scores = matrices.text @ vector
        eligible = np.flatnonzero(mask) if mask is not None else np.arange(len(ids))
        order = eligible[np.lexsort((ids[eligible], -scores[eligible]))]
        chosen, counts = supported_scope(original, order, types, designs)
        seconds = time.perf_counter() - start

        base = ranked(original, vector, mask)
        candidate = ranked(chosen, vector, mask) if chosen != original else base
        alternatives.append(candidate)
        branches.append(
            {
                "description": description,
                "original": original,
                "chosen": chosen,
                "counts": counts,
                "local": base,
                "candidate": candidate,
                "seconds": seconds,
            }
        )

    def interleave(lists):
        return list(
            islice(
                dict.fromkeys(
                    i for row in zip_longest(*lists) for i in row if i is not None
                ),
                5,
            )
        )

    local = interleave([b["local"] for b in branches])
    if local != rank_branches(matrices, products, plan, vectors)[:5]:
        raise ValueError("baseline differs from the serving path")
    return {"local": local, "candidate": interleave(alternatives), "branches": branches}


def run(directory, fake):
    protocol = frozen.read(SPEC)
    queries = protocol["queries"]
    inputs = {
        **frozen.protocol(),
        **{
            str(p.relative_to(frozen.ROOT)): frozen.checksum(p)
            for p in (
                SPEC,
                DEV,
                Path(__file__).resolve(),
                frozen.ROOT / "scripts/serve_retrieval.py",
            )
        },
    }
    mode = "fake" if fake else "official"
    if not fake:
        frozen.verified(OUT / "fake", "fake", inputs)
    if (directory / "manifest.json").exists():
        frozen.verified(directory, mode, inputs)
        return
    if (directory / "inputs.json").exists() and frozen.read(
        directory / "inputs.json"
    ) != inputs:
        raise ValueError("prior attempt has different inputs")
    write_json(directory / "inputs.json", inputs)
    if not (directory / "plan-runtime.json").exists():
        frozen.isolated("plan", directory, fake, queries)
    plans = frozen.read(directory / "plans.json")
    if [r["id"] for r in plans] != [q["id"] for q in queries]:
        raise ValueError("incomplete planner output")
    plans = [{"id": "dev-acid", "plan": frozen.read(DEV)["web"]["plan"]}, *plans]
    matrices = frozen.official_products(frozen.load_embedding_job_config(frozen.JOB))
    products = catalog()
    ids = np.asarray(matrices.canonical_ids)
    types = np.asarray([products[i]["product_type_name"] for i in ids])
    designs = [products[i]["product_code"] for i in ids]
    colors = np.asarray([products[i]["colour_group_name"] for i in ids])
    if fake:
        encoder = frozen.DeterministicFakeEncoder()
    else:
        from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

        frozen.require_memory_headroom(8)
        encoder = Qwen3VLEmbeddingAdapter(
            frozen.load_encoder_config(frozen.ENCODER),
            batch_size=1,
            project_root=frozen.ROOT,
            visual_token_budget=256,
        )
    result = {}
    for row in plans:
        if not row.get("plan"):
            result[row["id"]] = {"error": row.get("error", "missing plan")}
            continue
        searches = row["plan"]["searches"]
        vectors = np.asarray(
            frozen.validate_embedding_batch(
                encoder.encode_queries([s["description"] for s in searches]),
                len(searches),
            ),
            dtype=np.float32,
        )
        result[row["id"]] = compare(
            searches, vectors, matrices, products, ids, types, colors, designs
        )
    write_json(directory / "results.json", result)
    artifacts = {
        p: frozen.checksum(directory / p)
        for p in ("plans.json", "results.json", "plan-runtime.json")
    }
    write_json(
        directory / "manifest.json",
        {
            "mode": mode,
            "inputs": inputs,
            "artifacts": artifacts,
            "matrix": matrices.generation_signature,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fake", "official"))
    mode = parser.parse_args().mode
    folder = OUT / mode
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(folder, mode == "fake")
