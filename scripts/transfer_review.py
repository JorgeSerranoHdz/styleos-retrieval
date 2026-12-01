"""Publish a balanced blind transfer review and score a complete batch export."""

import hashlib
import json
import random
from collections import Counter


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def assign_sides(queries, seed):
    sides = ["left", "right"] * (len(queries) // 2)
    random.Random(seed).shuffle(sides)
    return dict(zip((q["id"] for q in queries), sides, strict=True))


def publish(directory, mode, queries, results, assignment, template):
    rows = []
    for query, result in zip(queries, results, strict=True):
        if query["id"] != result["id"]:
            raise ValueError("query order mismatch")
        direct_side = assignment["direct_side"][query["id"]]
        other = "right" if direct_side == "left" else "left"
        rows.append(
            {
                "id": query["id"],
                "text": query["text"],
                direct_side: result["direct"],
                other: result["planned"],
            }
        )
    payload = {
        "mode": mode,
        "queries": rows,
        "assignment_commitment": digest(assignment),
    }
    payload["batch"] = digest(payload)
    html = template.read_text().replace(
        "__DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    )
    (directory / "review.html").write_text(html)
    return payload["batch"]


def summarize(export, batch, mode, queries, key, results):
    if (export.get("batch"), export.get("mode")) != (batch, mode):
        raise ValueError("review belongs to another batch or execution mode")
    ratings = export.get("ratings")
    if not isinstance(ratings, dict) or set(ratings) != set(key):
        raise ValueError("all eight query judgments are required")
    families = {}
    literal = []
    totals = Counter()
    for q, result in zip(queries, results, strict=True):
        row = ratings[q["id"]]
        if not isinstance(row, dict) or set(row) != {"left", "right", "preference"}:
            raise ValueError("invalid judgment fields")
        direct = key[q["id"]]
        planned = "right" if direct == "left" else "left"
        if any(type(row[side]) is not bool for side in (direct, planned)):
            raise ValueError("both utility judgments must be boolean")
        preference = row["preference"]
        if preference not in ("left", "right", "tie", "neither"):
            raise ValueError("invalid list preference")
        outcome = {
            direct: "direct",
            planned: "planned",
            "tie": "tie",
            "neither": "neither",
        }[preference]
        family = families.setdefault(q["family"], Counter())
        for counts in (family, totals):
            counts[outcome] += 1
            counts["direct_useful"] += row[direct]
            counts["planned_useful"] += row[planned]
            counts["direct_short"] += len(result["direct"]) < 5
            counts["planned_short"] += len(result["planned"]) < 5
            counts["planned_invalid"] += result["invalid_plan"]
        if q["family"] == "literal":
            literal.append((row[direct], row[planned]))
    both_literal_failed = not any(a or b for a, b in literal)
    passes = (
        totals["planned"] >= 6
        and all(families[f]["planned"] for f in ("aesthetic", "occasion"))
        and all(not a or b for a, b in literal)
        and not both_literal_failed
    )
    decision = "validate_planner" if passes else "retain_direct"
    if both_literal_failed:
        decision = "investigate_literal_coverage"
    return {
        "batch": batch,
        "mode": mode,
        "families": families,
        "totals": totals,
        "rule_outcome": decision,
        "eligible_for_decision": mode == "official",
    }
