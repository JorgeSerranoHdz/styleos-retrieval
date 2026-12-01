"""Post-hoc sensitivity of R20 to matching components of compound H&M labels."""

from collections import defaultdict
from itertools import chain

import numpy as np
from audit_catalog_scope import read, vector_cases
from catalog_scope_ranker import CatalogScopeRanker
from PIL import Image, ImageDraw, ImageOps
from run_cue_survival import BASE, SPEC, demo
from run_query_expansion import write_json

from styleos.retrieval.catalog_scope import CatalogScope


def r21_cases(root):
    saved = read(root / "results.json")
    for index, row in enumerate(read(SPEC), 1):
        result = saved[row["query"]]
        ids = ["hm:" + p["id"] for p in result.get("products", [])]
        vectors = (
            np.load(root / str(index) / "vectors.npy", allow_pickle=False)
            if ids
            else []
        )
        yield "r21", row["id"], row["query"], result.get("plan"), ids, vectors


def compound_additions(catalog, ids):
    members = defaultdict(set)
    for article in ids:
        product = catalog[article]
        key = (product["product_group_name"], product["product_type_name"])
        members[key].add(article)
    extras = defaultdict(set)
    for (group, label), articles in members.items():
        if "/" in label:
            parts = {s.strip().casefold() for s in label.split("/")}
            for other_group, kind in members:
                if other_group == group and kind.casefold() in parts:
                    extras[kind].update(articles)
    return extras


def render_differences(root, rows):
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    differences = [
        (row["study"], row["case"], rank, old, new)
        for row in sorted(rows, key=lambda row: row["study"] != "r21")
        for rank, (old, new) in enumerate(
            zip(row["r20"], row["expanded"], strict=True), 1
        )
        if old != new
    ]
    if not differences:
        return
    width, height = 278, 190
    sheet = Image.new(
        "RGB", (4 * width, ((len(differences) + 3) // 4) * height), "white"
    )
    draw = ImageDraw.Draw(sheet)
    for i, (study, case, rank, old, new) in enumerate(differences):
        x, y = (i % 4) * width, (i // 4) * height
        draw.text((x + 4, y + 4), f"{study} {case} / puesto {rank}", fill="black")
        for side, article in enumerate((old, new)):
            with Image.open(photos / (article.removeprefix("hm:") + ".jpg")) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (133, 140))
            sheet.paste(thumb, (x + side * 139 + (137 - thumb.width) // 2, y + 22))
            draw.text(
                (x + side * 139 + 5, y + 165),
                ["Original R20", "Ampliado"][side],
                fill="black",
            )
    sheet.save(root / "compound-changes.jpg", quality=94)


def main():
    root = BASE / "official"
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    catalog = demo.catalog()
    r20 = CatalogScopeRanker(matrices, catalog)
    candidate = CatalogScopeRanker(matrices, catalog)
    extras = compound_additions(catalog, matrices.canonical_ids)
    merged = dict(r20.scope.additions)
    for kind, articles in extras.items():
        merged[kind] = merged.get(kind, frozenset()) | frozenset(articles)
    candidate.scope = CatalogScope(merged)
    rows = []
    for study, case, query, plan, ids, vectors in chain(
        vector_cases(), r21_cases(root)
    ):
        if not ids:
            continue
        if plan:
            searches = plan["searches"]
            typed = demo.rank_branches(matrices, catalog, searches, vectors)
            old = r20.repair(typed, searches, vectors)
            new = candidate.repair(typed, searches, vectors)
        else:
            typed = old = new = demo.rank_direct(matrices, vectors[0])
        n = len(ids)
        if typed[:n] != ids:
            raise ValueError(f"Baseline mismatch for {study}/{case}")
        rows.append(
            {
                "study": study,
                "case": case,
                "query": query,
                "r20": old[:n],
                "expanded": new[:n],
            }
        )
    write_json(root / "compound-replay.json", rows)
    render_differences(root, rows)
    print({k: len(v) for k, v in extras.items()})
    for row in rows:
        if row["r20"] != row["expanded"]:
            print(
                row["study"],
                row["case"],
                [
                    (i, x, y)
                    for i, (x, y) in enumerate(
                        zip(row["r20"], row["expanded"], strict=True), 1
                    )
                    if x != y
                ],
            )


if __name__ == "__main__":
    main()
