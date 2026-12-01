"""Build blinded contact sheets and summarize sealed assistant judgments."""

import argparse
import base64
import hashlib
import io
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from run_query_expansion import write_json


def load_panel(directory):
    html = (directory / "review.html").read_text()
    return json.loads(html.split("const data = ", 1)[1].split(";\nconst el", 1)[0])


def build(directory):
    data = load_panel(directory)
    groups = {}
    for row in data["rows"]:
        left = tuple(p["id"] for p in row["feed"]["left"])
        right = tuple(p["id"] for p in row["feed"]["right"])
        ordered = sorted((left, right))
        signature = (row["text"], tuple(ordered))
        if signature not in groups:
            groups[signature] = {"row": row, "members": []}
        first = groups[signature]["row"]
        first_ids = tuple(p["id"] for p in first["feed"]["left"])
        groups[signature]["members"].append(
            {"id": row["id"], "flip": left != first_ids}
        )
    dest = directory / "sheets"
    dest.mkdir(exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    images = {}
    for identifier, encoded in data["images"].items():
        with Image.open(
            io.BytesIO(base64.b64decode(encoded.split(",", 1)[1]))
        ) as image:
            image.load()
            images[identifier] = image.convert("RGB")
    cases = []
    for index, group in enumerate(groups.values()):
        row = group["row"]
        canvas = Image.new("RGB", (1500, 850), "white")
        draw = ImageDraw.Draw(canvas)
        draw.multiline_text(
            (20, 12), textwrap.fill(row["text"], 105), font=font, fill="black"
        )
        for side, y in [("left", 115), ("right", 480)]:
            draw.text(
                (20, y - 28),
                "Izquierda" if side == "left" else "Derecha",
                font=font,
                fill="black",
            )
            for column, card in enumerate(row["feed"][side]):
                photo = ImageOps.contain(images[card["id"]], (275, 275))
                canvas.paste(photo, (column * 300 + (300 - photo.width) // 2, y))
                draw.multiline_text(
                    (column * 300 + 8, y + 278),
                    textwrap.fill(
                        card["name"] + " · " + card["type"] + " · " + card["color"], 26
                    ),
                    font=font,
                    fill="black",
                )
        canvas.save(dest / f"{index:02}.jpg", quality=90)
        cases.append(
            {
                "index": index,
                "query": row["text"],
                "members": group["members"],
                "left_ids": [p["id"] for p in row["feed"]["left"]],
                "right_ids": [p["id"] for p in row["feed"]["right"]],
            }
        )
    write_json(directory / "sheets.json", {"batch": data["batch"], "cases": cases})
    print(len(cases), "unique blinded comparisons;", len(images), "JPEGs decoded")


def evaluate(directory):
    votes_path = directory / "assistant-votes.json"
    votes = json.loads(votes_path.read_text())
    sheets = json.loads((directory / "sheets.json").read_text())
    if votes["batch"] != sheets["batch"]:
        raise ValueError("votes from different batch")
    cases = {c["index"]: c for c in sheets["cases"]}
    if set(cases) != {r["index"] for r in votes["ratings"]} or len(
        votes["ratings"]
    ) != len(cases):
        raise ValueError("incomplete or duplicate votes")
    for vote in votes["ratings"]:
        if vote["preference"] not in {"left", "right", "tie", "neither"}:
            raise ValueError("invalid preference")
        if type(vote["left"]) is not bool or type(vote["right"]) is not bool:
            raise ValueError("invalid utility")
        if vote["preference"] in {"left", "right"} and vote.get("strength") not in {
            "slight",
            "clear",
        }:
            raise ValueError("preference requires strength")
    known_utility = {}
    for vote in votes["ratings"]:
        case = cases[vote["index"]]
        for side in ("left", "right"):
            signature = (case["query"], tuple(case[side + "_ids"]))
            if signature in known_utility and known_utility[signature] != vote[side]:
                raise ValueError("inconsistent utility for identical feed")
            known_utility[signature] = vote[side]
    # Seal before opening the method key.
    commitment = {"sha256": hashlib.sha256(votes_path.read_bytes()).hexdigest()}
    lock_path = directory / "votes-lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text()) != commitment:
        raise ValueError("sealed votes changed")
    write_json(lock_path, commitment)
    key = json.loads((directory / "key.json").read_text())
    totals = {
        p: {"first": 0, "second": 0, "tie": 0, "neither": 0, "uncomparable": 0}
        for p in ("AB", "AC", "BC")
    }
    utility = {}
    expanded = []
    for vote in votes["ratings"]:
        if vote["preference"] not in {"left", "right", "tie", "neither"}:
            raise ValueError("invalid preference")
        if type(vote["left"]) is not bool or type(vote["right"]) is not bool:
            raise ValueError("invalid utility")
        for member in cases[vote["index"]]["members"]:
            assignment = key[member["id"]]
            side = vote["preference"]
            if member["flip"] and side in {"left", "right"}:
                side = "right" if side == "left" else "left"
            winner = assignment[side] if side in {"left", "right"} else side
            pair = member["id"][-2:]
            no_list = (
                not cases[vote["index"]]["left_ids"]
                or not cases[vote["index"]]["right_ids"]
            )
            category = (
                "uncomparable"
                if no_list
                else (
                    "first"
                    if winner == pair[0]
                    else "second"
                    if winner == pair[1]
                    else winner
                )
            )
            totals[pair][category] += 1
            for side in ("left", "right"):
                original = (
                    ("right" if side == "left" else "left") if member["flip"] else side
                )
                utility[(assignment["query"], assignment[side])] = vote[original]
            expanded.append(
                {
                    "id": member["id"],
                    "winner": winner,
                    "strength": vote.get("strength"),
                    "reason": vote["reason"],
                    "uncomparable": no_list,
                }
            )
    counts = {arm: sum(v for (q, a), v in utility.items() if a == arm) for arm in "ABC"}
    write_json(
        directory / "assistant-evaluation.json",
        {
            "batch": sheets["batch"],
            "totals": totals,
            "useful": counts,
            "judgments": expanded,
            "reviewer": "assistant, single observer",
        },
    )
    print(totals, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (build if args.action == "build" else evaluate)(args.output)
