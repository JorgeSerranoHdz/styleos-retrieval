"""Replay R22 catalogue recall against R20, with a fresh fixed branch sample."""

import argparse
from html import escape
from itertools import chain

import numpy as np
from audit_catalog_scope import read, vector_cases
from catalog_recall_ranker import CatalogRecallRanker
from replay_compound_types_r21 import BASE as R21
from replay_compound_types_r21 import r21_cases
from run_cultural_demo_r19 import experiment
from run_owner_query_gallery import demo, thumbnail
from run_query_expansion import write_json

SPEC = demo.ROOT / "configs/evaluation/studies/catalog-recall-r22.json"
BASE = R21.parent / "catalog-recall-r22"


def render_comparison(
    root,
    rows,
    catalog,
    *,
    before_label="R20",
    after_label="R22",
    title="Prendas recuperadas por tipo y color",
):
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    parts = [
        """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recuperación por tipo y color | StyleOS</title>
<style>body{font:16px/1.5 system-ui;max-width:780px;margin:2rem auto;padding:0 1rem}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}figure{margin:0;background:#f5f5f5;padding:1rem}
img{display:block;width:100%;height:215px;object-fit:contain}figcaption{margin-top:.5rem}
section{border-top:1px solid #ccc;margin:1.5rem 0;padding-top:1rem}h2{font-size:1.1rem}</style>
<main><h1>Prendas recuperadas por tipo y color</h1>"""
    ]
    parts[0] = parts[0].replace("Prendas recuperadas por tipo y color", escape(title))
    for row in rows:
        parts.append(
            f"<section><h2>{escape(row['description'])}</h2><div class='pair'>"
        )
        for label, ids in ((before_label, row["r20"]), (after_label, row["candidate"])):
            if not ids:
                parts.append(f"<figure>{label} · Sin resultado en la rama</figure>")
                continue
            item = catalog[ids[0]]
            name = escape(item["product_name"])
            image = thumbnail(photos / (item["article_id"] + ".jpg"))
            parts.append(
                f"<figure><img alt='{name}' src='data:image/jpeg;base64,{image}'>"
                f"<figcaption>{label} · {name}<br>"
                f"{escape(item['product_type_name'])} · {item['article_id']}</figcaption></figure>"
            )
        parts.append("</div></section>")
    parts.append("</main></html>")
    (root / "review.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--transfer", action="store_true")
    args = cli.parse_args()
    root = BASE / ("fake" if args.fake else "official")
    if args.transfer:
        root = root / "transfer"
    root.mkdir(parents=True, exist_ok=True)
    sample = read(
        SPEC.with_name("catalog-recall-r22-transfer.json") if args.transfer else SPEC
    )
    searches = [{"types": r["types"], "description": r["description"]} for r in sample]
    texts = [s["description"] for s in searches]
    if not args.replay and not (root / "vectors.npy").exists():
        with experiment.model_lock():
            experiment.rank_isolated(
                root,
                {"mode": "ideas", "query": "R22 catalogue audit"},
                {"searches": searches},
                args.fake,
            )
    if read(root / "texts.json") != texts:
        raise ValueError("The saved vectors belong to different descriptions")
    vectors = np.load(root / "vectors.npy", allow_pickle=False)
    catalog = demo.catalog()
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    ranker = CatalogRecallRanker(matrices, catalog)
    rows = []
    for row, search, vector in zip(sample, searches, vectors, strict=True):
        typed = demo.rank_branches(matrices, catalog, [search], [vector])
        before = ranker.r20.repair(typed, [search], [vector])
        after = ranker.repair(typed, [search], [vector])
        if row.get("control") and before != after:
            raise ValueError(f"Control changed: {row['id']}")
        rows.append(row | {"r20": before, "candidate": after})
    write_json(root / "fresh.json", rows)
    historical = []
    for study, case, query, plan, ids, vectors in chain(
        vector_cases(), r21_cases(R21 / "official")
    ):
        if not ids:
            continue
        if plan:
            searches = plan["searches"]
            typed = demo.rank_branches(matrices, catalog, searches, vectors)
            before = ranker.r20.repair(typed, searches, vectors)
            after = ranker.repair(typed, searches, vectors)
        else:
            typed = before = after = demo.rank_direct(matrices, vectors[0])
        if typed[: len(ids)] != ids:
            raise ValueError(f"Baseline mismatch for {study}/{case}")
        historical.append(
            {
                "study": study,
                "case": case,
                "query": query,
                "r20": before[: len(ids)],
                "expanded": after[: len(ids)],
            }
        )
    write_json(root / "historical.json", historical)
    changed = [r for r in rows if r["r20"][:1] != r["candidate"][:1]]
    if not args.transfer:
        changed[:0] = [
            {"description": r["query"], "r20": r["r20"], "candidate": r["expanded"]}
            for r in historical
            if r["r20"][:1] != r["expanded"][:1]
        ]
    render_comparison(root, changed, catalog)
    for r in rows:
        print(r["id"], r["r20"][:1], r["candidate"][:1])
    changed = [
        f"{r['study']}/{r['case']}" for r in historical if r["r20"] != r["expanded"]
    ]
    print(f"Historical changes: {len(changed)}/{len(historical)}", changed)


if __name__ == "__main__":
    main()
