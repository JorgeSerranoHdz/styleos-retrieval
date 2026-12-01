"""Run the fixed preference sensitivity pilot on saved Development data only."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import run_transfer_comparison as frozen
from evaluate_full_catalog_development import _dcg, _latest
from run_query_expansion import write_json
from serve_retrieval import catalog

from styleos.embeddings.development_queries import (
    load_completed_development_queries,
    load_development_query_config,
)
from styleos.retrieval.full_catalog_fusion import _z_score
from styleos.retrieval.preferences import (
    PreferenceEvidence,
    build_preferences,
    order_checksum,
)

PROTOCOL = frozen.ROOT / "configs/evaluation/studies/preference-pilot-r1.json"
OUTPUT = frozen.ROOT / "data/derived/evaluation/preference-pilot-r1/report.json"
DEV_CONFIG = (
    frozen.ROOT
    / "configs/evaluation/hm-menswear-full-catalog-development-queries-r2.json"
)


def pick_profiles(
    protocol, products, ids, judged_ids, matrix_revision, catalog_revision
):
    used_designs = {products[i]["product_code"] for i in judged_ids}
    order = order_checksum(ids)
    profiles = []
    for draw in protocol["draws"]:
        seeds = {}
        for name, colors in protocol["profiles"].items():
            likes = []
            for kind in protocol["types"]:
                candidates = (
                    i
                    for i in ids
                    if products[i]["product_type_name"] == kind
                    and products[i]["colour_group_name"] in colors
                )

                def key(item, salt=f"{draw}-{name}-{kind}"):
                    return hashlib.sha256(f"{salt}/{item}".encode()).digest()

                selected = []
                for i in sorted(candidates, key=key):
                    code = products[i]["product_code"]
                    if code not in used_designs:
                        used_designs.add(code)
                        selected.append(i)
                    if len(selected) == 2:
                        break
                if len(selected) != 2:
                    raise ValueError(f"insufficient distinct {kind} designs for {name}")
                likes.extend(selected)
            seeds[name] = likes
        for name, likes in seeds.items():
            (opposite,) = (k for k in seeds if k != name)
            evidence = PreferenceEvidence(
                profile_id=f"{name}-{draw}",
                display_name=name,
                liked=tuple(likes),
                disliked=tuple(seeds[opposite][::2]),
                provenance="constructed palette probe r1",
                catalogue_revision=catalog_revision,
                embedding_revision=matrix_revision,
                order_checksum=order,
            )
            profiles.append((draw, name, evidence))
    return profiles


def main():
    protocol = frozen.read(PROTOCOL)
    job = frozen.load_embedding_job_config(frozen.JOB)
    paths = job.resolve_paths(frozen.ROOT)
    root = paths["output_dir"].parent
    query_dir = root / "development-queries-r2"
    products = catalog()
    matrices = frozen.official_products(job)
    queries = load_completed_development_queries(
        config=load_development_query_config(DEV_CONFIG), output_dir=query_dir
    )
    pool_path = root / "development-annotation-r2/judgment-pool.json"
    histories = root / "development-evaluation-r2"
    old = histories / "r1-judgments-history.jsonl"
    replacement = histories / "r2-replacement-judgments-history.jsonl"
    latest = _latest(old, excluded_query_id="dev-night-concert")
    revised = _latest(replacement)
    if {q for q, _ in revised} != {"dev-night-concert"}:
        raise ValueError("unexpected replacement judgments")
    latest.update(revised)
    pool = frozen.read(pool_path)["rows"]
    if set(latest) != {(r["query_id"], r["canonical_id"]) for r in pool}:
        raise ValueError("query judgments do not match the frozen Development pool")
    grades = defaultdict(dict)
    for (q, i), row in latest.items():
        grades[q][i] = int(row["query_fit"])
    if set(grades) != set(queries.query_ids):
        raise ValueError("query vector and annotation IDs differ")

    catalog_revision = frozen.checksum(paths["eligible_set_path"])
    if (
        tuple(frozen.read(paths["eligible_set_path"])["canonical_ids"])
        != matrices.canonical_ids
    ):
        raise ValueError("admitted catalogue order differs from published matrices")
    profiles = pick_profiles(
        protocol,
        products,
        matrices.canonical_ids,
        {i for _, i in latest},
        matrices.generation_signature,
        catalog_revision,
    )
    seed_designs = {
        products[i]["product_code"]
        for _, _, p in profiles
        for i in p.liked + p.disliked
    }
    positions = [
        n
        for n, i in enumerate(matrices.canonical_ids)
        if products[i]["product_code"] not in seed_designs
    ]
    ids = np.asarray(matrices.canonical_ids)[positions]
    index = {i: n for n, i in enumerate(ids)}
    colors = np.asarray([products[i]["colour_group_name"] for i in ids])
    text, image = matrices.text[positions], matrices.image[positions]

    def signal(text_vector, image_vector):
        return 0.5 * (
            _z_score((text @ text_vector).astype(np.float64), "text")
            + _z_score((image @ image_vector).astype(np.float64), "image")
        )

    query_signals = {
        q: signal(v, v)
        for q, v in zip(
            queries.query_ids,
            np.asarray(queries.vectors, dtype=np.float32),
            strict=True,
        )
    }
    evidence_rows, rows = [], []
    for draw, name, evidence in profiles:
        vectors = build_preferences(
            evidence, matrices, catalogue_revision=catalog_revision
        )
        evidence_rows.append(
            {
                "evidence": evidence.model_dump(mode="json"),
                "evidence_checksum": evidence.checksum,
                "vector_revision": vectors.revision,
            }
        )
        preference = signal(vectors.text, vectors.image)
        target = np.isin(colors, protocol["profiles"][name])
        for q, query_signal in query_signals.items():
            relevance = grades[q]
            judged = np.array([index[i] for i in relevance])
            ideal = _dcg(sorted(relevance.values(), reverse=True)[:10])
            if len(judged) < 10 or ideal <= 0:
                raise ValueError("insufficient judged candidates")
            for beta in (0.0, 0.25, 1.0):
                score = (1 - beta) * query_signal + beta * preference
                top = np.lexsort((ids, -score))[:10]
                subset = judged[np.lexsort((ids[judged], -score[judged]))[:10]]
                rows.append(
                    {
                        "draw": draw,
                        "profile": name,
                        "query": q,
                        "beta": beta,
                        "full_top10": ids[top].tolist(),
                        "pool_top10": ids[subset].tolist(),
                        "full_palette_fraction": float(target[top].mean()),
                        "pool_palette_fraction": float(target[subset].mean()),
                        "full_judged_fraction": sum(i in relevance for i in ids[top])
                        / 10,
                        "pool_query_ndcg": float(
                            _dcg([relevance[i] for i in ids[subset]]) / ideal
                        ),
                    }
                )
    summary = []
    for draw, name, _ in profiles:
        for beta in (0.0, 0.25, 1.0):
            group = [
                r
                for r in rows
                if (r["draw"], r["profile"], r["beta"]) == (draw, name, beta)
            ]
            summary.append(
                {
                    "draw": draw,
                    "profile": name,
                    "beta": beta,
                    **{
                        k: mean(r[k] for r in group)
                        for k in (
                            "pool_query_ndcg",
                            "full_palette_fraction",
                            "pool_palette_fraction",
                            "full_judged_fraction",
                        )
                    },
                }
            )
    files = [
        PROTOCOL,
        Path(__file__).resolve(),
        frozen.ROOT / "src/styleos/retrieval/preferences.py",
        DEV_CONFIG,
        frozen.JOB,
        frozen.CATALOG,
        pool_path,
        old,
        replacement,
        paths["eligible_set_path"],
        paths["output_dir"] / "embedding-manifest.json",
        query_dir / "development-query-manifest.json",
    ]
    report = {
        "inputs": {str(p.relative_to(frozen.ROOT)): frozen.checksum(p) for p in files},
        "eligible": len(ids),
        "seed_designs": len(seed_designs),
        "judged_pairs": len(latest),
        "profiles": evidence_rows,
        "summary": summary,
        "scenarios": rows,
    }
    if OUTPUT.exists() and frozen.read(OUTPUT) != report:
        raise ValueError(
            "archived output differs; preserve this revision before running another"
        )
    write_json(OUTPUT, report)
    print(
        f"{len(rows)} rankings, {len(latest)} judged pairs, {len(ids)} eligible articles"
    )


if __name__ == "__main__":
    main()
