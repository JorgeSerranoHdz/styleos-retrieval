"""Seal masked R17 judgments and aggregate the paired text comparison."""

import argparse
from collections import Counter
from itertools import combinations
from statistics import median

from run_plan_quality import AUDIT, BASE, BUDGETS, LABELS, digest, read, write_json


def validate_votes(review, votes):
    if set(votes) != set(review["cases"]):
        raise ValueError("votes must cover the registered cases")
    for case, row in review["cases"].items():
        if set(votes[case]) != set(LABELS):
            raise ValueError(f"{case}: missing masked answers")
        for label in LABELS:
            vote = votes[case][label]
            scores = vote["scores"]
            if len(scores) != 3 or any(
                type(n) is not int or not 0 <= n <= 2 for n in scores
            ):
                raise ValueError(f"{case} {label}: invalid scores")
            if type(vote["severe"]) is not bool or not vote["note"].strip():
                raise ValueError(f"{case} {label}: incomplete judgment")
            if row["answers"][label].get("invalid") and any(scores):
                raise ValueError(f"{case} {label}: failed responses receive zero")


def score(directory):
    path = directory / "review.json"
    votes_path = directory / "votes.json"
    review = read(path)
    votes = read(votes_path)
    validate_votes(review, votes)
    key_path = directory / "review-key.json"
    if digest(key_path) != review["assignment_sha256"]:
        raise ValueError("masked assignments changed")
    seal = {
        "review": digest(path),
        "votes": digest(votes_path),
        "assignment": digest(key_path),
        "rubric_correction": digest(AUDIT / "plan-quality-r17-rubric-correction.md"),
    }
    seal_path = directory / "vote-seal.json"
    if seal_path.exists() and read(seal_path) != seal:
        raise ValueError("sealed review changed")
    write_json(seal_path, seal)
    assignment = read(key_path)
    results = {}
    for case, row in review["cases"].items():
        results[case] = {}
        for label, model in assignment[case].items():
            answer = row["answers"][label]
            vote = votes[case][label]
            results[case][model] = {
                **answer,
                **vote,
                "total": min(sum(vote["scores"]), 3 if vote["severe"] else 6),
            }
    summary = {}
    for model in BUDGETS:
        responses = [
            r.get("response", {})
            for r in read(directory / model / "api-ledger.json").values()
        ]
        successful = [
            r["seconds"] for r in responses if "final_text" in r and "error" not in r
        ]
        model_rows = [row[model] for row in results.values()]
        summary[model] = {
            "score": sum(r["total"] for r in model_rows),
            "severe": sum(r["severe"] for r in model_rows),
            "invalid": sum(bool(r.get("invalid")) for r in model_rows),
            "actionable_plans": sum(
                "plan" in row[model]
                for case, row in results.items()
                if review["cases"][case]["family"] != "unknown"
            ),
            "unknown_clarifications": sum(
                "question" in row[model]
                for case, row in results.items()
                if review["cases"][case]["family"] == "unknown"
            ),
            "median_seconds": median(successful) if successful else None,
            "estimated_usd": sum(r.get("estimated_usd", 0) for r in responses),
        }
    paired = {}
    for first, second in combinations(BUDGETS, 2):
        all_cases, cultural = Counter(), Counter()
        for case, row in results.items():
            difference = row[first]["total"] - row[second]["total"]
            outcome = "win" if difference > 0 else "loss" if difference < 0 else "tie"
            all_cases[outcome] += 1
            if review["cases"][case]["family"] in {"event", "person", "subculture"}:
                cultural[outcome] += 1
        paired[f"{first} vs {second}"] = {
            "all": dict(all_cases),
            "cultural": dict(cultural),
        }
    write_json(
        directory / "report.json",
        {"fake": review["fake"], "models": summary, "paired": paired, "cases": results},
    )
    print(summary)
    print(paired)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fake", action="store_true")
    args = cli.parse_args()
    score(BASE / ("fake" if args.fake else "official"))
