"""Evaluate the frozen full-catalog Development fusion grid from human judgments."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _latest(path: Path, *, excluded_query_id: str | None = None) -> dict[tuple[str, str], dict[str, object]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    latest: dict[tuple[str, str], dict[str, object]] = {}
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("judgment is not an object")
        pair = (row.get("query_id"), row.get("canonical_id"))
        if row.get("query_id") == excluded_query_id:
            continue
        judgment_id, supersedes = row.get("judgment_id"), row.get("supersedes")
        if not all(isinstance(item, str) and item for item in (*pair, judgment_id)) or judgment_id in seen:
            raise ValueError("judgment identity is malformed")
        previous = latest.get(pair)  # type: ignore[arg-type]
        if (previous is None and supersedes is not None) or (previous is not None and supersedes != previous["judgment_id"]):
            raise ValueError("judgment correction chain is invalid")
        if row.get("cannot_judge") is not False or row.get("query_fit") not in {0, 1, 2, 3}:
            raise ValueError("all judgments require a usable grade")
        seen.add(judgment_id)
        latest[pair] = row  # type: ignore[index]
    return latest


def _dcg(grades: list[int]) -> float:
    return sum((2**grade - 1) / np.log2(position + 1) for position, grade in enumerate(grades, 1))


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--r1-judgments", type=Path, required=True)
    parser.add_argument("--replacement-judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = json.loads(args.rankings.read_text(encoding="utf-8"))
    rows = artifact.get("rankings") if isinstance(artifact, dict) else None
    if not isinstance(rows, list) or len(rows) != 16 * 42:
        raise ValueError("rankings do not match the Development contract")
    old = _latest(args.r1_judgments, excluded_query_id="dev-night-concert")
    replacement = _latest(args.replacement_judgments)
    if any(query_id == "dev-night-concert" for query_id, _ in old) or any(query_id != "dev-night-concert" for query_id, _ in replacement):
        raise ValueError("r1/r2 judgment split is invalid")
    grades = {pair: int(row["query_fit"]) for pair, row in {**old, **replacement}.items()}
    by_condition: dict[str, dict[str, list[str]]] = defaultdict(dict)
    metadata: dict[str, dict[str, object]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("canonical_ids"), list):
            raise TypeError("ranking row is malformed")
        condition, query_id, ids = row["condition_id"], row["query_id"], row["canonical_ids"]
        if not isinstance(condition, str) or not isinstance(query_id, str) or len(ids) != 10:
            raise ValueError("ranking row is malformed")
        if condition in {"rrf-alpha-00", "rrf-alpha-20"}:
            continue
        by_condition[condition][query_id] = ids
        metadata[condition] = {key: row[key] for key in ("method", "alpha")}
    if len(by_condition) != 40 or any(len(value) != 16 for value in by_condition.values()):
        raise ValueError("distinct condition coverage is invalid")
    expected = {(query_id, canonical_id) for rankings in by_condition.values() for query_id, ids in rankings.items() for canonical_id in ids}
    if set(grades) != expected:
        raise ValueError(f"judgments do not cover the r2 pool: {len(grades)} vs {len(expected)}")
    query_ids = sorted({query_id for query_id, _ in grades})
    ideals = {query: _dcg(sorted([grade for (candidate, _), grade in grades.items() if candidate == query], reverse=True)[:10]) for query in query_ids}
    scores: dict[str, list[float]] = {}
    report_conditions = []
    for condition, rankings in sorted(by_condition.items()):
        per_query = []
        for query in query_ids:
            ranked = [grades[(query, item)] for item in rankings[query]]
            per_query.append(_dcg(ranked) / ideals[query] if ideals[query] else 0.0)
        scores[condition] = per_query
        report_conditions.append({"condition_id": condition, **metadata[condition], "mean_ndcg_at_10": float(np.mean(per_query)), "mean_precision_at_10": float(np.mean([sum(grades[(query, item)] >= 2 for item in rankings[query]) / 10 for query in query_ids])), "mean_mrr_grade_3": float(np.mean([next((1 / index for index, item in enumerate(rankings[query], 1) if grades[(query, item)] == 3), 0.0) for query in query_ids]))})
    best = max(float(np.mean(value)) for value in scores.values())
    candidates = [condition for condition, value in scores.items() if best - float(np.mean(value)) <= 0.005]
    rng = np.random.default_rng(20260830)
    samples = rng.integers(0, len(query_ids), size=(10_000, len(query_ids)))
    frequencies = {condition: float(np.mean([np.mean(np.asarray(scores[condition])[sample]) >= max(np.mean(np.asarray(scores[item])[sample]) for item in scores) - 0.005 for sample in samples])) for condition in candidates}
    maximum = max(frequencies.values())
    tied = [condition for condition, value in frequencies.items() if maximum - value <= 0.005]
    winner = min(tied, key=lambda item: (item not in {"z-score-alpha-00", "z-score-alpha-20"}, item))
    output = {"artifact_kind":"full_catalog_development_evaluation_r2","judged_pool_pair_count":len(grades),"query_count":len(query_ids),"condition_count":40,"conditions":report_conditions,"selection":{"best_observed_mean_ndcg_at_10":best,"candidates_within_0_005":candidates,"bootstrap_robustness_frequency":frequencies,"selected_condition_id":winner,"selection_rule":"within_0.005_of_bootstrap_best"}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status":"complete","selected_condition_id":winner,"judged_pool_pair_count":len(grades),"output":str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
