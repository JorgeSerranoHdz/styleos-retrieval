"""Paired construction/language replay and free-form Terra demo evaluation."""

import argparse
import fcntl
from itertools import chain
from random import Random

import numpy as np
from audit_catalog_scope import read, vector_cases
from construction_ranker import ConstructionRanker, construction
from PIL import Image, ImageDraw, ImageOps
from replay_compound_types_r21 import BASE as R21
from replay_compound_types_r21 import r21_cases
from run_cultural_demo_r19 import experiment
from run_owner_query_gallery import demo, run
from run_query_expansion import write_json
from serve_styleos import STYLE_PROMPT

SPEC = demo.ROOT / "configs/evaluation/studies/styleos-local-r23.json"
BASE = R21.parent / "styleos-local-r23"


def sheet(path, rows, columns):
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    count = 3
    tile = 128
    image = Image.new("RGB", (len(columns) * count * tile, 164 * len(rows)), "white")
    draw = ImageDraw.Draw(image)
    for r, row in enumerate(rows):
        for c, label in enumerate(columns):
            x, y = c * count * tile, r * 164
            draw.text((x + 4, y + 5), f"{row['id']} · {label}", fill="black")
            for rank, article in enumerate(row[label][:count], 1):
                with Image.open(
                    photos / (article.removeprefix("hm:") + ".jpg")
                ) as original:
                    photo = ImageOps.contain(original.convert("RGB"), (124, 137))
                image.paste(
                    photo, (x + (rank - 1) * tile + (tile - photo.width) // 2, y + 20)
                )
    image.save(path, quality=93)


def branches(root, cases, args):
    searches = [
        {"types": row["types"], "description": row[lang]}
        for row in cases
        for lang in ("es", "en")
    ]
    if not args.replay and not (root / "vectors.npy").exists():
        with experiment.model_lock():
            experiment.rank_isolated(
                root,
                {"mode": "ideas", "query": "R23 branch evaluation"},
                {"searches": searches},
                args.fake,
            )
    if read(root / "texts.json") != [s["description"] for s in searches]:
        raise ValueError("Branch inputs differ from the saved vectors")
    vectors = np.load(root / "vectors.npy", allow_pickle=False)
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    products = demo.catalog()
    ranker = ConstructionRanker(matrices, products)
    rows = {r["id"]: {"id": r["id"], "cue": r["cue"]} for r in cases}
    for i, (search, vector) in enumerate(zip(searches, vectors, strict=True)):
        row = rows[cases[i // 2]["id"]]
        lang = ("es", "en")[i % 2]
        typed = demo.rank_branches(matrices, products, [search], [vector])
        row[lang] = ranker.recall.repair(typed, [search], [vector])
        row[lang + "+"] = ranker.repair(typed, [search], [vector])
        row[lang + "_features"] = sorted(construction(search["description"]))
    write_json(root / "branches.json", list(rows.values()))
    rng = Random(23)
    key = {}
    blind = []
    for case in rows.values():
        langs = ["es", "en"]
        rng.shuffle(langs)
        key[case["id"]] = langs
        blind.append({"id": case["id"], "A": case[langs[0]], "B": case[langs[1]]})
    sheet(root / "language.jpg", blind, ("A", "B"))
    write_json(root / "language-key.json", key)
    sheet(root / "construction.jpg", list(rows.values()), ("es", "es+", "en", "en+"))
    history = []
    for study, case, query, plan, ids, vectors in chain(
        vector_cases(), r21_cases(R21 / "official")
    ):
        if not ids:
            continue
        if plan:
            searches = plan["searches"]
            base = demo.rank_branches(matrices, products, searches, vectors)
            before = ranker.recall.repair(base, searches, vectors)
            after = ranker.repair(base, searches, vectors)
        else:
            base = before = after = demo.rank_direct(matrices, vectors[0])
        stop = len(ids)
        if base[:stop] != ids:
            raise ValueError(f"Baseline differs for {study}/{case}")
        history.append(
            {
                "id": f"{study}/{case}",
                "query": query,
                "r22": before[:stop],
                "construction": after[:stop],
            }
        )
    write_json(root / "historical.json", history)
    changed = []
    for row in history:
        for rank, (old, new) in enumerate(
            zip(row["r22"], row["construction"], strict=True), 1
        ):
            if new != old:
                changed.append(
                    {
                        "id": f"{row['id']} · #{rank}",
                        "R22": [old],
                        "Construcción": [new],
                    }
                )
    if changed:
        sheet(root / "historical-changes.jpg", changed, ("R22", "Construcción"))
    print(
        f"{len(rows)} paired branches; {len(history)} historical feeds; {len(changed)} historical slots changed"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("branches", "general"))
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--english", action="store_true")
    args = parser.parse_args()
    spec = read(SPEC)
    if args.english and args.stage != "general":
        parser.error("--english applies to general queries")
    stage = "general-english" if args.english else args.stage
    root = BASE / ("fake" if args.fake else "official") / stage
    root.mkdir(exist_ok=True, parents=True)
    if args.stage == "branches":
        branches(root, spec["branches"], args)
        return
    queries = tuple(r["query"] for r in spec["queries"])
    with (root / "gallery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        options = {"prompt": STYLE_PROMPT} if args.english else {}
        run(
            root,
            queries,
            argparse.Namespace(
                fake=args.fake,
                render_only=args.replay,
                terra=True,
                catalog_scope=False,
                catalog_recall=True,
            ),
            **options,
        )


if __name__ == "__main__":
    main()
