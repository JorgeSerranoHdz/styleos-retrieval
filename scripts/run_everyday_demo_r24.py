"""Run and reproduce the fixed everyday StyleOS audit on the demo configuration."""

import argparse
import fcntl
import os
from collections import Counter

import numpy as np
from catalog_recall_ranker import CatalogRecallRanker
from PIL import Image, ImageDraw, ImageOps
from run_cultural_demo_r19 import read
from run_owner_query_gallery import demo, render, run
from run_query_expansion import write_json
from serve_styleos import STYLE_PROMPT

from styleos.retrieval.catalog_color import principal_color

BASE = demo.ROOT / "data/derived/evaluation/everyday-demo-r24"
SPEC = demo.ROOT / "configs/evaluation/studies/everyday-demo-r24.json"


def photo_sheet(root, rows, results):
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    for offset in range(0, len(rows), 3):
        page = rows[offset : offset + 3]
        picture = Image.new("RGB", (1300, 212 * len(page)), "white")
        draw = ImageDraw.Draw(picture)
        for index, row in enumerate(page):
            y = index * 212
            draw.text((6, y + 5), row["id"], fill="black")
            for rank, product in enumerate(results[row["query"]].get("products", [])):
                x = 130 * rank
                with Image.open(photos / (product["id"] + ".jpg")) as origin:
                    item = ImageOps.contain(origin.convert("RGB"), (125, 168))
                picture.paste(item, (x + (130 - item.width) // 2, y + 24))
                draw.text((x + 5, y + 193), str(rank + 1), fill="black")
        picture.save(root / f"photos-{offset // 3 + 1}.jpg", quality=92)


def diagnostics(root, rows, results):
    products = demo.catalog()
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    ranker = CatalogRecallRanker(matrices, products)
    type_supply = Counter(
        products[key]["product_type_name"] for key in matrices.canonical_ids
    )
    report = {}
    for index, row in enumerate(rows):
        result = results[row["query"]]
        if "plan" not in result:
            continue
        directory = root / f"batch-{index // 6 + 1}" / str(index % 6 + 1)
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
        plan = result["plan"]["searches"]
        if read(directory / "texts.json") != [part["description"] for part in plan]:
            raise ValueError(f"Rank input differs for {row['id']}")
        report[row["id"]] = []
        for search, vector in zip(plan, vectors, strict=True):
            text = search["description"]
            kinds = demo.resolve_product_types(text, search["types"])
            typed = demo.rank_branches(matrices, products, [search], [vector])
            report[row["id"]].append(
                {
                    "description": text,
                    "proposed_types": search["types"],
                    "effective_types": {kind: type_supply[kind] for kind in kinds},
                    "legacy_colors": demo.explicit_color_groups(text),
                    "principal_colors": principal_color(text),
                    "typed": typed,
                    "r22": ranker.repair(typed, [search], [vector]),
                    "direct": demo.rank_direct(matrices, vector),
                }
            )
    write_json(root / "branch-diagnostics.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--diagnostics", action="store_true")
    args = cli.parse_args()
    rows = read(SPEC)
    root = BASE / ("fake" if args.fake else "official")
    results = {}
    queries = tuple(row["query"] for row in rows)
    if len(queries) != 12 or len(set(queries)) != 12:
        raise ValueError("Expected twelve distinct frozen queries")
    api_key = os.environ.pop("OPENAI_API_KEY", None)
    for offset in range(0, len(rows), 6):
        directory = root / f"batch-{offset // 6 + 1}"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "gallery.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (args.fake or args.replay) and api_key:
                os.environ["OPENAI_API_KEY"] = api_key
            try:
                run(
                    directory,
                    queries[offset : offset + 6],
                    argparse.Namespace(
                        fake=args.fake,
                        render_only=args.replay,
                        terra=True,
                        catalog_scope=False,
                        catalog_recall=True,
                    ),
                    prompt=STYLE_PROMPT,
                )
            finally:
                os.environ.pop("OPENAI_API_KEY", None)
        results.update(read(directory / "catalog-recall-r22/results.json"))
    write_json(root / "results.json", results)
    if args.diagnostics:
        diagnostics(root, rows, results)
    photo_sheet(root, rows, results)
    render(
        root,
        results,
        args.fake,
        True,
        queries,
        ranking="Demo actual · R22",
        title="12 consultas cotidianas en StyleOS",
    )
    print(root / "review.html")


if __name__ == "__main__":
    main()
