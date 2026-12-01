"""Evaluate the offline reranker against Development-only pooled human relevance."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np


class DevelopmentEvaluationError(ValueError):
    """Raised when reranker Development evidence is incomplete or mismatched."""


def _dcg(grades: Sequence[int]) -> float:
    return sum(
        (2**grade - 1) / np.log2(position + 1)
        for position, grade in enumerate(grades, start=1)
    )


def _content_checksum(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _load_latest_judgments(
    path: Path, *, allow_ungraded_final_rows: bool
) -> tuple[list[Mapping[str, object]], dict[tuple[str, str], int]]:
    history: list[Mapping[str, object]] = []
    latest: dict[tuple[str, str], Mapping[str, object]] = {}
    seen_ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, Mapping):
            raise DevelopmentEvaluationError("judgment row is malformed")
        query_id = _required_string(row, "query_id")
        canonical_id = _required_string(row, "canonical_id")
        judgment_id = _required_string(row, "judgment_id")
        if judgment_id in seen_ids:
            raise DevelopmentEvaluationError("judgment ID is duplicated")
        pair = (query_id, canonical_id)
        previous = latest.get(pair)
        if (previous is None and row.get("supersedes") is not None) or (
            previous is not None and row.get("supersedes") != previous.get("judgment_id")
        ):
            raise DevelopmentEvaluationError("judgment correction chain is invalid")
        seen_ids.add(judgment_id)
        history.append(row)
        latest[pair] = row
    grades: dict[tuple[str, str], int] = {}
    for pair, row in latest.items():
        grade = row.get("query_fit")
        if row.get("cannot_judge") is not False:
            if allow_ungraded_final_rows:
                continue
            raise DevelopmentEvaluationError("final judgments require a relevance grade")
        if not isinstance(grade, int) or grade not in {0, 1, 2, 3}:
            raise DevelopmentEvaluationError("final judgments require a relevance grade")
        grades[pair] = grade
    return history, grades


def _required_string(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise DevelopmentEvaluationError(f"{key} is required")
    return value


def _rankings_by_system(
    *, reranker_path: Path, baseline_path: Path
) -> tuple[dict[str, dict[str, list[str]]], dict[str, str]]:
    reranker = json.loads(reranker_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(reranker, Mapping) or reranker.get("artifact_mode") != "official":
        raise DevelopmentEvaluationError("reranker rankings are not official")
    reranker_rows = reranker.get("rankings")
    if not isinstance(reranker_rows, list) or len(reranker_rows) != 48:
        raise DevelopmentEvaluationError("reranker ranking contract differs")
    systems: dict[str, dict[str, list[str]]] = {}
    labels = {
        "text-100-image-0": "reranker_text_100_image_0",
        "text-50-image-50": "reranker_text_50_image_50",
        "text-0-image-100": "reranker_text_0_image_100",
    }
    for row in reranker_rows:
        if not isinstance(row, Mapping):
            raise DevelopmentEvaluationError("reranker ranking row is malformed")
        condition = row.get("condition_id")
        query_id = row.get("query_id")
        canonical_ids = row.get("canonical_ids")
        if condition not in labels or not isinstance(query_id, str) or not _valid_top_ten(canonical_ids):
            raise DevelopmentEvaluationError("reranker ranking row is malformed")
        systems.setdefault(labels[condition], {})[query_id] = cast(list[str], canonical_ids)
    if (
        not isinstance(baseline, Mapping)
        or baseline.get("artifact_kind") != "full_catalog_development_fusion_rankings"
    ):
        raise DevelopmentEvaluationError("baseline Development rankings are malformed")
    baseline_rows = baseline.get("rankings")
    if not isinstance(baseline_rows, list) or len(baseline_rows) != 672:
        raise DevelopmentEvaluationError("baseline Development ranking contract differs")
    endpoints = {
        "z-score-alpha-00": "text_only",
        "z-score-alpha-20": "image_only",
    }
    for row in baseline_rows:
        if not isinstance(row, Mapping) or row.get("condition_id") not in endpoints:
            continue
        query_id = row.get("query_id")
        canonical_ids = row.get("canonical_ids")
        if not isinstance(query_id, str) or not _valid_top_ten(canonical_ids):
            raise DevelopmentEvaluationError("baseline endpoint is malformed")
        systems.setdefault(endpoints[cast(str, row["condition_id"])], {})[query_id] = cast(
            list[str], canonical_ids
        )
    query_ids = set.intersection(*(set(ranking) for ranking in systems.values()))
    if len(query_ids) != 16 or any(set(ranking) != query_ids for ranking in systems.values()):
        raise DevelopmentEvaluationError("systems do not share exactly sixteen Development queries")
    checksums = {
        "reranker_rankings": _content_checksum(reranker_path),
        "baseline_rankings": _content_checksum(baseline_path),
    }
    return systems, checksums


def _valid_top_ten(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 10
        and len(set(value)) == 10
        and all(isinstance(item, str) and item for item in value)
    )


def _paired_interval(delta: np.ndarray, samples: np.ndarray) -> dict[str, float]:
    resampled = delta[samples].mean(axis=1)
    return {
        "mean_delta": float(delta.mean()),
        "ci_low": float(np.quantile(resampled, 0.025)),
        "ci_high": float(np.quantile(resampled, 0.975)),
    }


def _mean_ndcg(report: Mapping[str, object]) -> float:
    value = report.get("mean_ndcg_at_10")
    if not isinstance(value, float):
        raise DevelopmentEvaluationError("system report lacks mean nDCG")
    return value


def _system_metrics(
    *, rankings: Mapping[str, list[str]], grades: Mapping[tuple[str, str], int], query_ids: Sequence[str]
) -> tuple[dict[str, object], np.ndarray]:
    per_query: dict[str, dict[str, float]] = {}
    ndcg: list[float] = []
    for query_id in query_ids:
        ranked_grades = [grades[(query_id, canonical_id)] for canonical_id in rankings[query_id]]
        ideal = _dcg(
            sorted(
                [grade for (candidate_query, _), grade in grades.items() if candidate_query == query_id],
                reverse=True,
            )[:10]
        )
        query_ndcg = _dcg(ranked_grades) / ideal if ideal else 0.0
        ndcg.append(query_ndcg)
        per_query[query_id] = {
            "ndcg_at_10": query_ndcg,
            "precision_at_10": sum(grade >= 2 for grade in ranked_grades) / 10,
            "mrr_grade_3": next(
                (1.0 / rank for rank, grade in enumerate(ranked_grades, start=1) if grade == 3),
                0.0,
            ),
        }
    values = np.asarray(ndcg, dtype=np.float64)
    return (
        {
            "mean_ndcg_at_10": float(values.mean()),
            "mean_precision_at_10": float(
                np.mean([value["precision_at_10"] for value in per_query.values()])
            ),
            "mean_mrr_grade_3": float(
                np.mean([value["mrr_grade_3"] for value in per_query.values()])
            ),
            "per_query": per_query,
        },
        values,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker-rankings", type=Path, required=True)
    parser.add_argument("--baseline-rankings", type=Path, required=True)
    parser.add_argument("--baseline-r1-judgments", type=Path, required=True)
    parser.add_argument("--replacement-judgments", type=Path, required=True)
    parser.add_argument("--reranker-judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--overlap-policy",
        choices=("preserve_baseline", "use_reranker_review"),
        default="preserve_baseline",
    )
    args = parser.parse_args()

    systems, checksums = _rankings_by_system(
        reranker_path=args.reranker_rankings, baseline_path=args.baseline_rankings
    )
    all_history: list[Mapping[str, object]] = []
    grades: dict[tuple[str, str], int] = {}
    overlap_pairs = 0
    differing_overlap_grades = 0
    replaced_query_ids: tuple[str, ...] = ()
    for source_kind, path, allow_ungraded_final_rows in (
        ("baseline_r1", args.baseline_r1_judgments, True),
        ("replacement", args.replacement_judgments, False),
        ("reranker", args.reranker_judgments, False),
    ):
        history, latest = _load_latest_judgments(
            path, allow_ungraded_final_rows=allow_ungraded_final_rows
        )
        overlap = set(grades) & set(latest)
        if source_kind == "replacement":
            replaced_query_ids = tuple(sorted({query_id for query_id, _ in latest}))
            grades = {
                pair: grade for pair, grade in grades.items() if pair[0] not in replaced_query_ids
            }
            grades.update(latest)
        elif source_kind == "reranker":
            overlap_pairs = len(overlap)
            differing_overlap_grades = sum(
                grades[pair] != latest[pair] for pair in overlap
            )
            if args.overlap_policy == "use_reranker_review":
                grades.update(latest)
            else:
                grades.update({pair: grade for pair, grade in latest.items() if pair not in overlap})
        elif overlap:
            raise DevelopmentEvaluationError("initial historical judgment source overlaps")
        else:
            grades.update(latest)
        all_history.extend(history)
        checksums[path.name] = _content_checksum(path)
    query_ids = tuple(sorted(next(iter(systems.values()))))
    expected_pairs = {
        (query_id, canonical_id)
        for ranking in systems.values()
        for query_id, canonical_ids in ranking.items()
        for canonical_id in canonical_ids
    }
    if not expected_pairs <= set(grades):
        raise DevelopmentEvaluationError("pooled judgments do not cover all evaluated rankings")

    reports: dict[str, dict[str, object]] = {}
    score_matrix: dict[str, np.ndarray] = {}
    for system_id, ranking in sorted(systems.items()):
        reports[system_id], score_matrix[system_id] = _system_metrics(
            rankings=ranking, grades=grades, query_ids=query_ids
        )
    reranker_ids = tuple(system_id for system_id in reports if system_id.startswith("reranker_"))
    best_score = max(_mean_ndcg(reports[system_id]) for system_id in reranker_ids)
    tied = tuple(
        system_id
        for system_id in reranker_ids
        if best_score - _mean_ndcg(reports[system_id]) <= 0.005
    )
    rng = np.random.default_rng(20260902)
    samples = rng.integers(0, len(query_ids), size=(10_000, len(query_ids)))
    selection_counts: Counter[str] = Counter()
    for sample in samples:
        sampled_means = {
            system_id: float(score_matrix[system_id][sample].mean()) for system_id in tied
        }
        selection_counts[max(sampled_means, key=lambda key: (sampled_means[key], key))] += 1
    selected = max(
        tied,
        key=lambda system_id: (
            selection_counts[system_id],
            _mean_ndcg(reports[system_id]),
            system_id,
        ),
    )
    comparisons = {
        baseline: _paired_interval(score_matrix[selected] - score_matrix[baseline], samples)
        for baseline in ("text_only", "image_only")
    }
    if all(result["ci_low"] > 0 for result in comparisons.values()):
        evidence = "supported_development_improvement"
    elif all(result["mean_delta"] > 0 for result in comparisons.values()):
        evidence = "promising_but_inconclusive_development_improvement"
    else:
        evidence = "no_observed_reranker_improvement"
    output = {
        "artifact_kind": "reranker_development_evaluation_report",
        "evaluation_scope": "development_only",
        "query_count": len(query_ids),
        "pooled_judgment_pair_count": len(grades),
        "history_event_count": len(all_history),
        "judgment_overlap": {
            "pair_count": overlap_pairs,
            "different_grade_count": differing_overlap_grades,
            "policy": args.overlap_policy,
        },
        "historical_replaced_query_ids": list(replaced_query_ids),
        "input_checksums": checksums,
        "selection_rule": "within_0.005_ndcg_of_best_reranker_then_highest_bootstrap_frequency",
        "systems": [{"system_id": system_id, **reports[system_id]} for system_id in sorted(reports)],
        "selection": {
            "reranker_candidates_within_0_005": sorted(tied),
            "selected_reranker_system": selected,
            "bootstrap_selection_frequency": {
                system_id: selection_counts[system_id] / len(samples) for system_id in sorted(tied)
            },
            "ndcg_at_10_comparisons": comparisons,
            "evidence_classification": evidence,
        },
        "limitations": [
            "Development data selects an experimental candidate and cannot establish generalization.",
            "The earlier held-out Test is spent and is not reused for reranker selection.",
            "One human assessor defines generic query relevance; profile preference is absent.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "selected_reranker_system": selected,
                "evidence_classification": evidence,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
