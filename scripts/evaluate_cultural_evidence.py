"""Score human exports from the blinded cultural grounding pilot."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_cultural_evidence import OUT, ROOT, SPEC, read, verify
from run_demo_candidate_coverage import checksum


def summarize(export, directory):
    manifest = read(directory / "manifest.json")
    inputs = read(directory / "inputs.json")
    verify(directory, inputs)
    if inputs[str(SPEC.relative_to(ROOT))] != checksum(SPEC):
        raise ValueError("Review protocol changed since the frozen batch")
    if (export["batch"], export["mode"]) != (manifest["batch"], directory.name):
        raise ValueError("Export does not match this batch")
    keys = read(directory / "key.json")
    rows = read(SPEC)["queries"]
    ratings = export["ratings"]
    if set(ratings) != {q["id"] for q in rows}:
        raise ValueError("All six judgments required")
    totals = {"feed": Counter(), "meaning": Counter()}
    details = []
    for query in rows:
        i = query["id"]
        counts = {}
        for part, counter in totals.items():
            r = ratings[i][part]
            local = keys[part][i]
            other = "right" if local == "left" else "left"
            if r.get("left") not in ("yes", "no") or r.get("right") not in (
                "yes",
                "no",
            ):
                raise ValueError("Both judgments are required")
            pref = r.get("pref")
            if pref not in ("left", "right", "tie", "neither"):
                raise ValueError("Preference required")
            winner = {local: "local", other: "web", "tie": "tie", "neither": "neither"}[
                pref
            ]
            strength = r.get("strength")
            if (pref in ("left", "right") and strength not in ("slight", "clear")) or (
                pref in ("tie", "neither") and strength
            ):
                raise ValueError("Invalid preference strength")
            counts[part] = {
                "preference": winner,
                "strength": strength,
                "local": r[local],
                "web": r[other],
            }
            counter[winner] += 1
            counter["local_yes"] += r[local] == "yes"
            counter["web_yes"] += r[other] == "yes"
        plans = read(directory / (i + "-plans.json"))
        ranks = read(directory / (i + "-ranks.json"))
        details.append(
            {
                **query,
                "route": plans["route"],
                "identical_ids": ranks["local"]["ids"] == ranks["web"]["ids"],
                "judgments": counts,
            }
        )
    return {
        "batch": export["batch"],
        "mode": directory.name,
        "totals": totals,
        "rows": details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    export = read(args.export)
    if export.get("mode") not in ("official", "fake"):
        raise ValueError("Unknown review mode")
    print(json.dumps(summarize(export, OUT / export["mode"]), indent=2))
