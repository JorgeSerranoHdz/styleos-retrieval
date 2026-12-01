"""Mask full top-ten feeds and seal delegated photo judgments before unblinding."""

import argparse
import hashlib
import itertools
import json
import random
import textwrap
from collections import Counter
from pathlib import Path

import serve_retrieval as demo
from PIL import Image, ImageDraw, ImageFont, ImageOps
from run_query_expansion import write_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory, refresh=False, *, rows=None):
    if (directory / "review-key.json").exists() and not refresh:
        raise ValueError("review already assigned; do not remask")
    if refresh and (directory / "votes-seal.json").exists():
        raise ValueError("cannot refresh a sealed review")
    existing_key = (
        json.loads((directory / "review-key.json").read_text()) if refresh else {}
    )
    if rows is None:
        rows = json.loads(
            (demo.ROOT / "configs/evaluation/studies/cultural-oracle-queries-r6.json").read_text()
        )
    ranks = json.loads((directory / "rankings.json").read_text())
    catalog = demo.catalog()
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(demo.ROOT)[
        "image_dir"
    ]
    orders = list(itertools.permutations("ABC")) * ((len(rows) + 5) // 6)
    random.SystemRandom().shuffle(orders)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    header = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    output = directory / "sheets"
    output.mkdir(exist_ok=True)
    key, public = (
        {},
        {"rankings_sha256": digest(directory / "rankings.json"), "cases": {}},
    )
    for row, order in zip(rows, orders[: len(rows)], strict=True):
        assignment = existing_key.get(row["id"]) or dict(zip("XYZ", order, strict=True))
        key[row["id"]] = assignment
        feeds = {label: ranks[row["id"]][arm] for label, arm in assignment.items()}
        groups = {}
        for label, ids in feeds.items():
            groups.setdefault(tuple(ids), []).append(label)
        canvas = Image.new("RGB", (520 * len(groups), 1410), "white")
        draw = ImageDraw.Draw(canvas)
        draw.multiline_text(
            (15, 10),
            textwrap.fill(row["query"], 40 * len(groups)),
            font=header,
            fill="black",
        )
        decoded = 0
        for column, (ids, labels) in enumerate(groups.items()):
            draw.text(
                (column * 520 + 15, 92), " / ".join(labels), font=header, fill="black"
            )
            for slot, identifier in enumerate(ids):
                product = catalog[identifier]
                with Image.open(photos / (product["article_id"] + ".jpg")) as photo:
                    photo.load()
                    photo = ImageOps.contain(photo.convert("RGB"), (245, 200))
                    x, y = column * 520 + (slot % 2) * 260, 130 + (slot // 2) * 250
                    canvas.paste(photo, (x + (250 - photo.width) // 2, y))
                draw.multiline_text(
                    (x + 5, y + 202),
                    textwrap.fill(
                        f"{slot + 1}. {product['product_name']} · {product['colour_group_name']}",
                        29,
                    )[:145],
                    font=font,
                    fill="black",
                )
                decoded += 1
        path = output / (row["id"] + ".jpg")
        canvas.save(path, quality=92)
        public["cases"][row["id"]] = {
            "query": row["query"],
            "family": row["family"],
            "feeds": feeds,
            "sheet": str(path.relative_to(directory)),
            "sha256": digest(path),
            "decoded_slots": decoded,
        }
    write_json(directory / "review-key.json", key)
    public["assignment_sha256"] = digest(directory / "review-key.json")
    write_json(directory / "review.json", public)
    print("built", len(rows), "masked top-ten panels; identical feeds shown together")


def evaluate(directory):
    votes_path = directory / "assistant-votes.json"
    votes = json.loads(votes_path.read_text())
    public = json.loads((directory / "review.json").read_text())
    if votes["review_sha256"] != digest(directory / "review.json"):
        raise ValueError("votes belong to another review")
    if set(votes["cases"]) != set(public["cases"]):
        raise ValueError("incomplete judgments")
    for identifier, row in votes["cases"].items():
        panel = public["cases"][identifier]
        if digest(directory / panel["sheet"]) != panel["sha256"]:
            raise ValueError("review image changed")
        if set(row["useful"]) != set("XYZ") or any(
            type(v) is not bool for v in row["useful"].values()
        ):
            raise ValueError("invalid utility judgment")
        if set(row["pairs"]) != {"XY", "XZ", "YZ"}:
            raise ValueError("all comparisons required")
        for pair, vote in row["pairs"].items():
            if vote["winner"] not in {*pair, "tie"} or vote["strength"] not in {
                "clear",
                "slight",
                "tie",
            }:
                raise ValueError("invalid preference")
            if (vote["winner"] == "tie") != (vote["strength"] == "tie"):
                raise ValueError("inconsistent strength")
            a, b = pair
            if (
                public["cases"][identifier]["feeds"][a]
                == public["cases"][identifier]["feeds"][b]
            ) and (vote["winner"] != "tie" or row["useful"][a] != row["useful"][b]):
                raise ValueError("identical feeds judged inconsistently")
    seal = {
        "votes_sha256": digest(votes_path),
        "review_sha256": digest(directory / "review.json"),
        "rankings_sha256": digest(directory / "rankings.json"),
    }
    if seal["rankings_sha256"] != public["rankings_sha256"]:
        raise ValueError("rankings changed after review")
    path = directory / "votes-seal.json"
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError("sealed judgments changed")
    write_json(path, seal)
    # Condition identities are first consulted only after complete judgments seal.
    key_path = directory / "review-key.json"
    if public.get("assignment_sha256", digest(key_path)) != digest(key_path):
        raise ValueError("assignment changed")
    key = json.loads(key_path.read_text())
    counts, results = Counter(), {}
    for identifier, row in votes["cases"].items():
        assignment = key[identifier]
        result = {
            "family": public["cases"][identifier]["family"],
            "useful": {assignment[k]: v for k, v in row["useful"].items()},
            "comparisons": [],
        }
        for arm, useful in result["useful"].items():
            counts[arm + "_useful"] += useful
        for pair, vote in row["pairs"].items():
            arms = sorted(assignment[label] for label in pair)
            winner = assignment.get(vote["winner"], "tie")
            comparison = "".join(arms)
            counts[f"{comparison}_{winner}"] += 1
            if vote["strength"] == "clear":
                counts[f"{comparison}_{winner}_clear"] += 1
            result["comparisons"].append(
                {
                    "arms": arms,
                    "winner": winner,
                    "strength": vote["strength"],
                    "reason": vote["reason"],
                }
            )
        results[identifier] = result
    write_json(
        directory / "assistant-evaluation.json",
        {"seal": seal, "counts": dict(counts), "cases": results},
    )
    print(json.dumps(dict(counts), indent=2))


def reveal(directory, *, labels=None):
    seal = json.loads((directory / "votes-seal.json").read_text())
    if seal["votes_sha256"] != digest(directory / "assistant-votes.json"):
        raise ValueError("sealed judgments changed")
    if seal["review_sha256"] != digest(directory / "review.json"):
        raise ValueError("sealed panels changed")
    public = json.loads((directory / "review.json").read_text())
    key = json.loads((directory / "review-key.json").read_text())
    if labels is None:
        labels = {
            "A": "A · Demo actual",
            "B": "B · Mismo plan sin categorías",
            "C": "C · Interpretación asistida",
        }
    output = directory / "revealed"
    output.mkdir(exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
    for identifier, row in public["cases"].items():
        groups = {}
        for label, ids in row["feeds"].items():
            groups.setdefault(tuple(ids), []).append(key[identifier][label])
        with Image.open(directory / row["sheet"]) as original:
            canvas = original.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 87, canvas.width, 128), fill="white")
        for column, arms in enumerate(groups.values()):
            title = " / ".join(labels[arm] for arm in sorted(arms))
            draw.multiline_text(
                (column * 520 + 15, 90),
                textwrap.fill(title, 46),
                font=font,
                fill="black",
            )
        canvas.save(output / (identifier + ".jpg"), quality=92)
    print("published labelled panels after sealed judgments")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "evaluate", "reveal"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("--refresh-images", action="store_true")
    args = cli.parse_args()
    if args.action == "build":
        build(args.directory, args.refresh_images)
    elif args.action == "evaluate":
        evaluate(args.directory)
    else:
        reveal(args.directory)


if __name__ == "__main__":
    main()
