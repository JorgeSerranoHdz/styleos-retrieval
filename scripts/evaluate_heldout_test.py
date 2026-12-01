"""Evaluate the three frozen held-out Test systems exactly once."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np


def _dcg(grades: list[int]) -> float:
    return sum((2**grade - 1) / np.log2(position + 1) for position, grade in enumerate(grades, 1))


def _latest_judgments(path: Path) -> dict[tuple[str, str], int]:
    latest: dict[tuple[str, str], Mapping[str, object]] = {}
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, Mapping):
            raise TypeError("judgment row is malformed")
        query_id, canonical_id, judgment_id = row.get("query_id"), row.get("canonical_id"), row.get("judgment_id")
        if not all(isinstance(value, str) and value for value in (query_id, canonical_id, judgment_id)) or judgment_id in seen:
            raise ValueError("judgment identity is invalid")
        pair = (query_id, canonical_id)
        previous = latest.get(pair)
        if (previous is None and row.get("supersedes") is not None) or (previous is not None and row.get("supersedes") != previous.get("judgment_id")):
            raise ValueError("judgment correction chain is invalid")
        seen.add(judgment_id)
        latest[pair] = row
    grades: dict[tuple[str, str], int] = {}
    for pair, row in latest.items():
        grade = row.get("query_fit")
        if row.get("cannot_judge") is not False or not isinstance(grade, int) or grade not in {0, 1, 2, 3}:
            raise ValueError("all final Test judgments require a grade")
        grades[pair] = grade
    return grades


def _interval(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_delta": float(values.mean()),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ranking_artifact = json.loads(args.rankings.read_text(encoding="utf-8"))
    pool_artifact = json.loads(args.pool.read_text(encoding="utf-8"))
    rows = ranking_artifact.get("rankings") if isinstance(ranking_artifact, Mapping) else None
    pool_rows = pool_artifact.get("rows") if isinstance(pool_artifact, Mapping) else None
    expected_systems = {"text_only", "image_only", "weighted_rrf_alpha_0_80"}
    if not isinstance(rows, list) or len(rows) != 36 or ranking_artifact.get("systems") != ["text_only", "image_only", "weighted_rrf_alpha_0_80"]:
        raise ValueError("held-out rankings differ from the frozen contract")
    rankings: dict[str, dict[str, list[str]]] = {system: {} for system in expected_systems}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("ranking row is malformed")
        system, query_id, ids = row.get("system"), row.get("query_id"), row.get("canonical_ids")
        if system not in expected_systems or not isinstance(query_id, str) or not isinstance(ids, list) or len(ids) != 10:
            raise ValueError("ranking row is malformed")
        rankings[system][query_id] = ids
    grades = _latest_judgments(args.judgments)
    if not isinstance(pool_rows, list):
        raise TypeError("Test pool is malformed")
    expected_pairs = {(row["query_id"], row["canonical_id"]) for row in pool_rows if isinstance(row, Mapping)}
    if len(expected_pairs) != 246 or set(grades) != expected_pairs:
        raise ValueError("Test judgments do not cover the fixed pool")
    query_ids = sorted({query_id for query_id, _ in expected_pairs})
    ideals = {query_id: _dcg(sorted([grade for (candidate, _), grade in grades.items() if candidate == query_id], reverse=True)[:10]) for query_id in query_ids}
    ndcg: dict[str, np.ndarray] = {}
    systems = []
    for system in sorted(expected_systems):
        per_query = []
        precision = []
        mrr = []
        for query_id in query_ids:
            ranked = [grades[(query_id, canonical_id)] for canonical_id in rankings[system][query_id]]
            per_query.append(_dcg(ranked) / ideals[query_id] if ideals[query_id] else 0.0)
            precision.append(sum(grade >= 2 for grade in ranked) / 10)
            mrr.append(next((1 / position for position, grade in enumerate(ranked, 1) if grade == 3), 0.0))
        ndcg[system] = np.asarray(per_query)
        systems.append({"system": system, "mean_ndcg_at_10": float(np.mean(per_query)), "mean_precision_at_10": float(np.mean(precision)), "mean_mrr_grade_3": float(np.mean(mrr)), "per_query_ndcg_at_10": dict(zip(query_ids, per_query, strict=True))})
    rng = np.random.default_rng(20260901)
    samples = rng.integers(0, len(query_ids), size=(10_000, len(query_ids)))
    fusion = "weighted_rrf_alpha_0_80"
    comparisons = {}
    for baseline in ("text_only", "image_only"):
        delta = ndcg[fusion] - ndcg[baseline]
        comparisons[baseline] = _interval(delta[samples].mean(axis=1))
    evidence = "supported_improvement" if all(value["ci_low"] > 0 for value in comparisons.values()) else "promising_but_inconclusive" if all(value["mean_delta"] > 0 for value in comparisons.values()) else "no_generalized_fusion_improvement"
    report = {"artifact_kind":"heldout_test_evaluation_report","query_count":12,"judged_pool_pair_count":246,"systems":systems,"fusion_comparisons":comparisons,"evidence_classification":evidence,"limitations":["One human assessor defines query-only relevance.","Personal taste and a user-profile vector are intentionally absent.","No parameter was tuned on held-out Test."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status":"complete","evidence_classification":evidence,"output":str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
