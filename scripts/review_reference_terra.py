"""Assemble the three R16 arms under fresh masked assignments."""

import argparse

from review_oracle_ceiling import build
from run_query_expansion import write_json
from run_reference_fidelity import QUERIES, demo, digest, read

BASE = demo.ROOT / "data/derived/evaluation/reference-fidelity-r16"


def prepare(local, terra, output):
    left = read(local / "manifest.json")
    right = read(terra / "manifest.json")
    if left["fake"] != right["fake"] or left["demo"] != right["demo"]:
        raise ValueError("incompatible experiments")
    for key in left["inputs"].keys() & right["inputs"].keys():
        if left["inputs"][key] != right["inputs"][key]:
            raise ValueError("different registered input: " + key)
    rows = read(QUERIES)
    original = read(local / "rankings.json")
    candidate = read(terra / "rankings.json")
    results = {}
    for row in rows:
        key = row["id"]
        bonsai, proposed = original[key], candidate[key]
        if row["family"] == "occasion":
            results[key] = dict.fromkeys("ABC", bonsai["A"])
            continue
        if bonsai["C"] != proposed["C"]:
            raise ValueError("documented comparison differs at " + key)
        results[key] = {"A": bonsai["B"], "B": proposed["B"], "C": bonsai["C"]}
    output.mkdir(parents=True, exist_ok=True)
    rankings = output / "rankings.json"
    if rankings.exists() and read(rankings) != results:
        raise ValueError("previous rankings differ")
    write_json(rankings, results)
    if not (output / "review-key.json").exists():
        build(output, rows=rows)
    review = read(output / "review.json")
    if review["rankings_sha256"] != digest(rankings):
        raise ValueError("masked panels belong to different rankings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    prepare(
        BASE / ("fake" if args.fake else "official"),
        BASE / ("terra-fake" if args.fake else "terra"),
        BASE / ("terra-review-fake" if args.fake else "terra-review"),
    )
