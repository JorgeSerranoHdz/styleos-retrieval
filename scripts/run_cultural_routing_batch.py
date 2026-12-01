"""Run frozen requests, complete assisted captures, or publish a blind photo panel."""

import argparse
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import serve_retrieval as demo
from package_transfer_review import inline_photo
from run_query_expansion import write_json
from transfer_review import digest

ROOT = demo.ROOT
SPEC = ROOT / "configs/evaluation/studies/cultural-routing-queries-r1.json"


def panel(directory, rows, allow_pending=False):
    products = demo.catalog()
    photos = demo.load_embedding_job_config(demo.JOB).resolve_paths(ROOT)["image_dir"]
    displays, keys, images = [], {}, {}
    pairs = list(itertools.combinations("ABC", 2))
    orientations = [0, 1] * ((len(rows) * 3 + 1) // 2)
    random.SystemRandom().shuffle(orientations)
    for row in rows:
        base = directory / row["id"]
        final = base / "completed"
        selected = final if (final / "manifest.json").exists() else base / "initial"
        planned = json.loads((selected / "plans.json").read_text())
        if (
            not allow_pending
            and selected != final
            and planned["route"]["route"] in {"dictionary", "web"}
            and planned["arms"]["C"] == planned["arms"]["B"]
        ):
            raise ValueError("source acquisition is still pending: " + row["id"])
        ranks = json.loads((selected / "rankings.json").read_text())
        for first, second in pairs:
            identifier = row["id"] + "-" + first + second
            left, right = (first, second) if orientations.pop() else (second, first)
            keys[identifier] = {"left": left, "right": right, "query": row["id"]}
            display = {"id": identifier, "text": row["query"], "feed": {}}
            for side, arm in [("left", left), ("right", right)]:
                cards = []
                for item in ranks[arm]["ids"][:5]:
                    p = products[item]
                    if item not in images:
                        images[item] = inline_photo(photos / (p["article_id"] + ".jpg"))
                    cards.append(
                        {
                            "id": item,
                            "name": p["product_name"],
                            "type": p["product_type_name"],
                            "color": p["colour_group_name"],
                        }
                    )
                display["feed"][side] = cards
            displays.append(display)
    payload = {
        "mode": "assisted",
        "rows": displays,
        "images": images,
        "batch": digest([displays, keys]),
    }
    template = (ROOT / "scripts/templates/cultural-evidence-review.html").read_text()
    template = template.replace("['meaning','feed'].flatMap", "['feed'].flatMap")
    (directory / "review.html").write_text(
        template.replace(
            "__DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
        )
    )
    write_json(directory / "key.json", keys)
    write_json(
        directory / "panel.json",
        {"batch": payload["batch"], "pair_count": len(displays)},
    )
    print("Published", len(displays), "photo pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("initial", "complete", "panel"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=SPEC)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.queries.read_text())
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if args.action == "panel":
        panel(directory, rows, allow_pending=args.fake)
        return
    started = time.monotonic()
    pending = []
    for row in rows:
        if time.monotonic() - started > 7200:
            raise TimeoutError("batch wall budget exhausted")
        base = directory / row["id"]
        initial = base / "initial"
        capture = base / "assisted-capture.json"
        if args.action == "complete" and not capture.exists():
            continue
        output = initial if args.action == "initial" else base / "completed"
        command = [
            sys.executable,
            str(ROOT / "scripts/run_cultural_routing.py"),
            "--query",
            row["query"],
            "--mode",
            row["mode"],
            "--output",
            str(output),
        ]
        if args.fake:
            command.append("--fake")
        if args.action == "complete":
            command.extend(["--prior", str(initial), "--capture", str(capture)])
        subprocess.run(command, check=True, timeout=demo.STAGE_SECONDS * 2)
        planned = json.loads((output / "plans.json").read_text())
        if (
            planned["route"]["route"] in {"dictionary", "web"}
            and planned["arms"]["C"] == planned["arms"]["B"]
        ):
            from styleos.retrieval.cultural_sources import search_expression

            pending.append(
                {"id": row["id"], "search": search_expression(planned["route"])}
            )
        write_json(directory / "pending-searches.json", pending)
        write_json(
            directory / "progress.json",
            {
                "action": args.action,
                "last_completed": row["id"],
                "seconds": time.monotonic() - started,
            },
        )
    print("Pending source requests:", len(pending))


if __name__ == "__main__":
    main()
