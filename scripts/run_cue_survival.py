"""Run and replay the fixed R21 queries through the existing Terra/R20 gallery."""

import argparse
import fcntl
import json

from PIL import Image, ImageDraw, ImageOps
from run_owner_query_gallery import demo, run

SPEC = demo.ROOT / "configs/evaluation/studies/cue-survival-r21.json"
BASE = demo.ROOT / "data/derived/evaluation/cue-survival-r21"


def photo_sheet(directory, queries):
    results = json.loads((directory / "catalog-scope-r20/results.json").read_text())
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    sheet = Image.new("RGB", (10 * 135, len(queries) * 180), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for row, query in enumerate(queries, 1):
        y = (row - 1) * 180
        draw.text((2, y), f"c{row}  {query}", fill="black")
        for rank, item in enumerate(results[query].get("products", []), 1):
            x = (rank - 1) * 135
            with Image.open(photos / (item["id"] + ".jpg")) as photo:
                image = ImageOps.contain(photo.convert("RGB"), (131, 142))
            sheet.paste(image, (x + (135 - image.width) // 2, y + 20))
            draw.text((x + 4, y + 163), str(rank), fill="black")
    sheet.save(directory / "photo-review.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    queries = tuple(case["query"] for case in json.loads(SPEC.read_text()))
    if len(queries) != 5 or len(set(queries)) != 5:
        raise ValueError("R21 requires five distinct requests")
    directory = BASE / ("fake" if args.fake else "official")
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "gallery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(
            directory,
            queries,
            argparse.Namespace(
                fake=args.fake, render_only=args.replay, terra=True, catalog_scope=True
            ),
        )
        photo_sheet(directory, queries)


if __name__ == "__main__":
    main()
