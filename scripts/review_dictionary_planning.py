"""Build blind local photo pairs and decode sealed preferences."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import serve_retrieval as demo
from PIL import Image, ImageDraw, ImageFont, ImageOps
from run_query_expansion import write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory):
    key_path = directory / "pair-key.json"
    if key_path.exists():
        raise ValueError("pair assignment already exists")
    rows = json.loads((directory / "inputs.json").read_text())["rows"]
    cases = [row for row in rows if row["background"]]
    sides = (["A", "B"] * ((len(cases) + 1) // 2))[: len(cases)]
    random.SystemRandom().shuffle(sides)
    ranks = json.loads((directory / "rankings.json").read_text())
    catalog = demo.catalog()
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    sheets = directory / "sheets"
    sheets.mkdir(exist_ok=True)
    entries = {}
    key = {}
    for row, left in zip(cases, sides, strict=True):
        identifier = row["id"]
        key[identifier] = left
        canvas = Image.new("RGB", (1000, 875), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 4), row["query"], font=font, fill="black")
        for offset, label in enumerate((left, "B" if left == "A" else "A")):
            y = 30 + offset * 420
            draw.text((12, y), "X" if not offset else "Y", font=font, fill="black")
            for i, pid in enumerate(ranks[identifier][label]):
                p = catalog[pid]
                x = (i % 5) * 200
                top = y + 20 + (i // 5) * 193
                with Image.open(photos / (p["article_id"] + ".jpg")) as original:
                    photo = ImageOps.contain(original.convert("RGB"), (195, 154))
                canvas.paste(photo, (x + (200 - photo.width) // 2, top))
                draw.text(
                    (x + 3, top + 155),
                    p["product_type_name"] + " · " + p["colour_group_name"],
                    font=font,
                    fill="black",
                )
        path = sheets / (identifier + ".jpg")
        canvas.save(path, quality=90)
        entries[identifier] = sha(path)
    write_json(key_path, key)
    write_json(
        directory / "panels.json",
        {
            "photos": entries,
            "key_sha256": sha(key_path),
            "rankings_sha256": sha(directory / "rankings.json"),
        },
    )


def evaluate(directory):
    panels = json.loads((directory / "panels.json").read_text())
    votes_path = directory / "votes.json"
    votes = json.loads(votes_path.read_text())
    if votes["panels_sha256"] != sha(directory / "panels.json") or set(
        votes["cases"]
    ) != set(panels["photos"]):
        raise ValueError("incomplete votes or mismatched assignment")
    for identifier, digest in panels["photos"].items():
        if sha(directory / "sheets" / (identifier + ".jpg")) != digest:
            raise ValueError("panel changed")
        v = votes["cases"][identifier]
        if (
            v["vote"] not in {"X", "Y", "tie"}
            or v["strength"] not in {"clear", "slight", "tie"}
            or (v["vote"] == "tie") != (v["strength"] == "tie")
            or not v["reason"].strip()
        ):
            raise ValueError("invalid judgment")
    sealed = {
        "votes_sha256": sha(votes_path),
        "panels_sha256": sha(directory / "panels.json"),
    }
    seal = directory / "votes-seal.json"
    if seal.exists() and json.loads(seal.read_text()) != sealed:
        raise ValueError("votes were already sealed")
    write_json(seal, sealed)
    key_path = directory / "pair-key.json"
    if (
        sha(key_path) != panels["key_sha256"]
        or sha(directory / "rankings.json") != panels["rankings_sha256"]
    ):
        raise ValueError("sealed input changed")
    key = json.loads(key_path.read_text())
    counts = Counter()
    decoded = {}
    for identifier, v in votes["cases"].items():
        arm = v["vote"]
        if arm != "tie":
            arm = (
                key[identifier]
                if arm == "X"
                else ("B" if key[identifier] == "A" else "A")
            )
        decoded[identifier] = v | {"winner": arm}
        counts[(arm + "_" + v["strength"]) if arm != "tie" else "tie"] += 1
    write_json(
        directory / "evaluation.json",
        {"counts": dict(counts), "cases": decoded, "seal": sealed},
    )
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "evaluate"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (build if args.action == "build" else evaluate)(args.directory)
