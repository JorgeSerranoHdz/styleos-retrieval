"""Render the first predeclared profile draw as a portable offline comparison."""

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageOps
from run_preference_pilot import DEV_CONFIG, OUTPUT, catalog, frozen

TEMPLATE = Path(__file__).parent / "templates/preference-pilot.html"


def main():
    report = frozen.read(OUTPUT)
    queries = {q["query_id"]: q["text"] for q in frozen.read(DEV_CONFIG)["queries"]}
    feeds = {q: {} for q in queries}
    for row in report["scenarios"]:
        if row["draw"] != 1:
            continue
        if row["beta"] == 0 and row["profile"] == "black":
            feeds[row["query"]]["baseline"] = row["full_top10"]
        elif row["beta"] == 0.25:
            feeds[row["query"]][row["profile"]] = row["full_top10"]
    seeds = {
        p["evidence"]["display_name"]: p["evidence"]
        for p in report["profiles"]
        if p["evidence"]["profile_id"].endswith("-1")
    }
    ids = {i for group in feeds.values() for items in group.values() for i in items}
    for p in seeds.values():
        ids.update(p["liked"] + p["disliked"])
    image_dir = frozen.load_embedding_job_config(frozen.JOB).resolve_paths(frozen.ROOT)[
        "image_dir"
    ]
    products = catalog()
    items = {}
    for i in sorted(ids):
        product = products[i]
        with Image.open(image_dir / (product["article_id"] + ".jpg")) as pic:
            buf = io.BytesIO()
            ImageOps.contain(pic.convert("RGB"), (210, 255)).save(
                buf, "JPEG", quality=80
            )
        items[i] = [
            product["product_name"],
            product["colour_group_name"],
            base64.b64encode(buf.getvalue()).decode("ascii"),
        ]
    data = json.dumps(
        {"queries": queries, "feeds": feeds, "seeds": seeds, "items": items},
        ensure_ascii=False,
    ).replace("<", r"\u003c")
    dest = OUTPUT.with_name("comparison.html")
    dest.write_text(TEMPLATE.read_text().replace("__PAYLOAD__", data))
    print(f"{len(queries)} queries, {len(items)} embedded photographs: {dest}")


if __name__ == "__main__":
    main()
