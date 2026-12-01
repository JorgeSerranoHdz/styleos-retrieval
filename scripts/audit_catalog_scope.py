"""Replay the R19, owner and R15 feeds with a catalogue-derived sparse type scope."""

import json
from collections import Counter
from html import escape
from statistics import median
from time import perf_counter

import numpy as np
import serve_retrieval as demo
from catalog_scope_ranker import CatalogScopeRanker
from run_owner_query_gallery import QUERIES, thumbnail
from run_query_expansion import write_json

BASE = demo.ROOT / "data/derived/evaluation"
OUTPUT = BASE / "catalog-scope-r20"


def read(path):
    return json.loads(path.read_text())


def cases():
    owner = BASE / "owner-queries-r19/official-terra"
    saved = read(owner / "results.json")
    for i, query in enumerate(QUERIES, 1):
        outcome = saved[query]
        ids = ["hm:" + p["id"] for p in outcome.get("products", [])]
        yield "owner", str(i), owner / str(i), query, outcome.get("plan"), ids
    for study, folder in (
        ("r19", "cultural-demo-r19/official"),
        ("r15", "generalist-api-r15/official-v2"),
    ):
        root = BASE / folder
        manifest = read(root / "manifest.json")
        queries = {row["id"]: row["query"] for row in manifest["rows"]}
        for job in manifest["jobs"]:
            target = root / job["id"]
            result = read(target / "result.json")
            yield (
                study,
                job["id"],
                target,
                queries[job["case"]],
                result.get("plan"),
                result.get("ids", []),
            )


def vector_cases():
    for study, case, target, query, plan, ids in cases():
        vectors = []
        if ids:
            vectors = np.load(target / "vectors.npy", allow_pickle=False)
            texts = [s["description"] for s in plan["searches"]] if plan else [query]
            if read(target / "texts.json") != texts:
                raise ValueError(f"Vector descriptions differ for {target}")
        yield study, case, query, plan, ids, vectors
    # Earlier independent cohorts use a shared matrix keyed by description.
    for study in ("r16", "transfer"):
        if study == "r16":
            root = BASE / "reference-fidelity-r16/official"
            queries = {
                r["id"]: r["query"]
                for r in read(
                    demo.ROOT / "configs/evaluation/studies/reference-fidelity-r16-queries.json"
                )
            }
            feeds = {
                case: result["A"]
                for case, result in read(root / "rankings.json").items()
            }
            plans = read(root / "baseline.json")
            texts = read(root / "encoding.json")["texts"]
        else:
            root = BASE / "general-retrieval-transfer-r1/official"
            queries = {
                r["id"]: r["text"]
                for r in read(demo.ROOT / "configs/evaluation/studies/transfer-queries-r1.json")[
                    "queries"
                ]
            }
            feeds = {
                r["id"]: [p["id"] for p in r["planned"]]
                for r in read(root / "rankings.json")
            }
            plans = read(root / "plans.json")
            texts = read(root / "vector-texts.json")
        by_text = dict(
            zip(texts, np.load(root / "vectors.npy", allow_pickle=False), strict=True)
        )
        for row in plans:
            plan = row.get("plan")
            vectors = (
                [by_text[s["description"]] for s in plan["searches"]] if plan else []
            )
            case = row["id"]
            yield study, case, queries[case], plan, feeds[case], vectors


def render_changes(rows, products):
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    html = [
        """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cambios de prendas · StyleOS R20</title>
<style>body{max-width:760px;margin:auto;padding:1rem;font:16px/1.45 system-ui;color:#202922}
section{padding:1rem 0;border-top:1px solid #ccc}h1,h2{font-family:Georgia,serif}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}figure{margin:0}
img{width:100%;height:190px;object-fit:contain}small{color:#47544f}</style>
<main><h1>Qué prendas cambian con R20</h1>
<p>Cada pareja ocupa el mismo puesto en la misma consulta. A la izquierda está el resultado original y a la derecha el obtenido al revisar las etiquetas del catálogo.</p>"""
    ]
    for row in rows:
        for rank, (old, new) in enumerate(
            zip(row["baseline"], row.get("candidate", []), strict=True), 1
        ):
            if old == new:
                continue
            html.append(
                f'<section><small>{escape(row["study"])} · {escape(row["case"])} · Puesto {rank}</small><h2>{escape(row["query"])}</h2><div class="pair">'
            )
            for label, key in (("Original", old), ("R20", new)):
                p = products[key]
                name = escape(p["product_name"])
                image = thumbnail(photos / (p["article_id"] + ".jpg"))
                html.append(
                    f'<figure><img alt="{name}" src="data:image/jpeg;base64,{image}"><figcaption><b>{label}</b> · {name}<br><small>{escape(p["product_type_name"])} · {escape(p["colour_group_name"])}</small></figcaption></figure>'
                )
            html.append("</div></section>")
    (OUTPUT / "review.html").write_text("\n".join([*html, "</main></html>"]))


def main():
    products = demo.catalog()
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    start = perf_counter()
    repairer = CatalogScopeRanker(matrices, products)
    build_ms = 1000 * (perf_counter() - start)
    repair_ms = []
    rows = []
    for study, case, query, plan, ids, vectors in vector_cases():
        row = {"study": study, "case": case, "query": query, "baseline": ids}
        if ids:
            searches = plan["searches"] if plan else []
            if plan:
                baseline = demo.rank_branches(matrices, products, searches, vectors)
                typed, broad, global_best, candidate = repairer.repair(
                    baseline, searches, vectors, audit=True
                )
                start = perf_counter()
                actual = repairer.repair(baseline, searches, vectors)
                repair_ms.append(1000 * (perf_counter() - start))
                if actual != candidate:
                    raise ValueError("Live repair differs from audit")
                if typed != baseline:
                    raise ValueError(f"Branch assembly differs at {study}/{case}")
            else:
                baseline = broad = global_best = candidate = demo.rank_direct(
                    matrices, vectors[0]
                )
            if study == "transfer":
                baseline, broad, global_best, candidate = (
                    feed[:5] for feed in (baseline, broad, global_best, candidate)
                )
            if baseline != ids:
                raise ValueError(f"Baseline replay differs for {study}/{case}")
            row["global"] = global_best
            row["broad"] = broad
            row["candidate"] = candidate
        rows.append(row)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "comparison.json", rows)
    render_changes(rows, products)
    print(
        f"Index build {build_ms:.1f} ms; median additional warm repair {median(repair_ms):.1f} ms; max {max(repair_ms):.1f} ms ({len(repair_ms)} planned feeds)"
    )
    for study, n in Counter(row["study"] for row in rows).items():
        feeds = [row for row in rows if row["study"] == study and "candidate" in row]
        changed = sum(row["baseline"] != row["candidate"] for row in feeds)
        print(
            f"{study}: {n} outcomes, {len(feeds)} feeds reproduced, {changed} feeds changed"
        )
    print(OUTPUT / "comparison.json")


if __name__ == "__main__":
    main()
