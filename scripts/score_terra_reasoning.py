"""Seal the R18 judgments and compare the two Terra effort settings."""

import argparse
from statistics import median

from run_terra_reasoning import BASE, LABELS, LEVELS, digest, read, write_json

CULTURAL = {"event", "person", "subculture"}


def summarize(directory):
    review_path = directory / "review.json"
    votes_path = directory / "votes.json"
    key_path = directory / "review-key.json"
    review, votes = read(review_path), read(votes_path)
    key_hash = digest(key_path)
    if key_hash != review["assignment_sha256"] or set(votes) != set(review["cases"]):
        raise ValueError("votes or key do not match the masked review")
    for case, row in review["cases"].items():
        vote = votes[case]
        if vote["clear_preference"] not in (*LABELS, None):
            raise ValueError(f"{case}: invalid preference")
        if row["family"] not in CULTURAL and vote["clear_preference"] is not None:
            raise ValueError(f"{case}: only cultural preferences enter the gate")
        if set(vote["answers"]) != set(LABELS) or not vote["note"].strip():
            raise ValueError(f"{case}: incomplete votes")
        for label, judgment in vote["answers"].items():
            scores = judgment["scores"]
            if (
                len(scores) != 3
                or any(type(n) is not int or not 0 <= n <= 2 for n in scores)
                or type(judgment["severe"]) is not bool
                or (row["answers"][label].get("invalid") and any(scores))
            ):
                raise ValueError(f"{case} {label}: invalid scores")

    seal = {"review": digest(review_path), "votes": digest(votes_path), "key": key_hash}
    seal_path = directory / "vote-seal.json"
    if seal_path.exists() and read(seal_path) != seal:
        raise ValueError("sealed review changed")
    write_json(seal_path, seal)
    key = read(key_path)
    results = {}
    for case, row in review["cases"].items():
        vote = votes[case]
        results[case] = {
            "family": row["family"],
            "query": row["query"],
            "note": vote["note"],
            "clear_preference": key[case].get(vote["clear_preference"]),
            "answers": {},
        }
        for label, effort in key[case].items():
            judgment = vote["answers"][label]
            results[case]["answers"][effort] = {
                **row["answers"][label],
                **judgment,
                "total": min(sum(judgment["scores"]), 3 if judgment["severe"] else 6),
            }
    metrics = {}
    families = set()
    for effort in LEVELS:
        rows = read(directory / effort / "api-ledger.json")
        responses = [value["response"] for value in rows.values()]
        successful = [r for r in responses if "error" not in r and "final_text" in r]
        answers = [row["answers"][effort] for row in results.values()]
        cultural = [row for row in results.values() if row["family"] in CULTURAL]
        wins = [row for row in cultural if row["clear_preference"] == effort]
        if effort == "medium":
            families = {row["family"] for row in wins}
        metrics[effort] = {
            "points": sum(answer["total"] for answer in answers),
            "cultural_points": sum(row["answers"][effort]["total"] for row in cultural),
            "clear_cultural_wins": len(wins),
            "serious_errors": sum(answer["severe"] for answer in answers),
            "invalid": sum(bool(answer.get("invalid")) for answer in answers),
            "actionable_plans": sum(
                "plan" in row["answers"][effort]
                for row in results.values()
                if row["family"] != "unknown"
            ),
            "unknown_clarifications": sum(
                "question" in row["answers"][effort]
                for row in results.values()
                if row["family"] == "unknown"
            ),
            "median_seconds": median(r["seconds"] for r in successful)
            if successful
            else None,
            "max_seconds": max((r["seconds"] for r in successful), default=None),
            "output_tokens": sum(
                r.get("usage", {}).get("output_tokens", 0) for r in successful
            ),
            "estimated_usd": sum(r.get("estimated_usd", 0) for r in responses),
        }
    low, medium = metrics["low"], metrics["medium"]
    promote = (
        medium["clear_cultural_wins"] - low["clear_cultural_wins"] >= 2
        and len(families) >= 2
        and medium["serious_errors"] <= low["serious_errors"]
    )
    report = {
        "fake": review["fake"],
        "recommendation": None if review["fake"] else "medium" if promote else "low",
        "medium_win_families": sorted(families),
        "metrics": metrics,
        "cases": results,
    }
    write_json(directory / "report.json", report)
    print(metrics)
    print(
        "recommended:",
        report["recommendation"],
        "medium win families:",
        sorted(families),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    summarize(BASE / ("fake" if args.fake else "official"))
