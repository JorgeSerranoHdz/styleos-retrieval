"""Evaluate the five-query owner-directed cultural heldout probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

SYSTEMS = ("text_only", "image_only", "reranker_image_100")


class CulturalEvaluationError(ValueError):
    """Raised when the cultural probe evidence is incomplete or inconsistent."""


def _checksum(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _dcg(grades: Sequence[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(position + 1)
        for position, grade in enumerate(grades, start=1)
    )


def _latest_grades(path: Path) -> tuple[int, dict[tuple[str, str], int]]:
    latest: dict[tuple[str, str], Mapping[str, object]] = {}
    seen: set[str] = set()
    history_count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, Mapping):
            raise CulturalEvaluationError("judgment row is malformed")
        query_id = row.get("query_id")
        canonical_id = row.get("canonical_id")
        judgment_id = row.get("judgment_id")
        if not all(
            isinstance(value, str) and value
            for value in (query_id, canonical_id, judgment_id)
        ):
            raise CulturalEvaluationError("judgment identity is invalid")
        assert isinstance(query_id, str)
        assert isinstance(canonical_id, str)
        assert isinstance(judgment_id, str)
        if judgment_id in seen:
            raise CulturalEvaluationError("judgment ID is duplicated")
        pair = (query_id, canonical_id)
        previous = latest.get(pair)
        expected_parent = None if previous is None else previous.get("judgment_id")
        if row.get("supersedes") != expected_parent:
            raise CulturalEvaluationError("judgment correction chain is invalid")
        seen.add(judgment_id)
        latest[pair] = row
        history_count += 1
    grades: dict[tuple[str, str], int] = {}
    for pair, row in latest.items():
        grade = row.get("query_fit")
        if (
            row.get("cannot_judge") is not False
            or not isinstance(grade, int)
            or grade not in {0, 1, 2, 3}
        ):
            raise CulturalEvaluationError("all final judgments require a grade")
        grades[pair] = grade
    return history_count, grades


def _load_rankings(path: Path) -> dict[str, dict[str, list[str]]]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(artifact, Mapping)
        or artifact.get("artifact_kind") != "reranker_cultural_heldout_rankings"
        or artifact.get("artifact_mode") != "official"
        or artifact.get("systems") != list(SYSTEMS)
    ):
        raise CulturalEvaluationError("ranking artifact differs from the contract")
    rows = artifact.get("rankings")
    if not isinstance(rows, list) or len(rows) != 15:
        raise CulturalEvaluationError("cultural probe requires fifteen rankings")
    rankings: dict[str, dict[str, list[str]]] = {system: {} for system in SYSTEMS}
    for row in rows:
        if not isinstance(row, Mapping):
            raise CulturalEvaluationError("ranking row is malformed")
        system = row.get("system")
        query_id = row.get("query_id")
        identifiers = row.get("canonical_ids")
        if (
            system not in rankings
            or not isinstance(query_id, str)
            or not isinstance(identifiers, list)
            or len(identifiers) != 10
            or len(set(identifiers)) != 10
            or not all(isinstance(item, str) for item in identifiers)
        ):
            raise CulturalEvaluationError("ranking row is malformed")
        rankings[system][query_id] = identifiers
    query_sets = [set(rows_by_query) for rows_by_query in rankings.values()]
    if len(set.intersection(*query_sets)) != 5 or any(
        query_set != query_sets[0] for query_set in query_sets
    ):
        raise CulturalEvaluationError("systems do not share exactly five queries")
    return rankings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rankings = _load_rankings(args.rankings)
    history_count, grades = _latest_grades(args.judgments)
    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    pool_rows = pool.get("rows") if isinstance(pool, Mapping) else None
    if not isinstance(pool_rows, list):
        raise CulturalEvaluationError("judgment pool is malformed")
    expected_pairs = {
        (row["query_id"], row["canonical_id"])
        for row in pool_rows
        if isinstance(row, Mapping)
    }
    if len(expected_pairs) != 133 or set(grades) != expected_pairs:
        raise CulturalEvaluationError("final judgments do not cover the fixed pool")

    query_ids = tuple(sorted(rankings[SYSTEMS[0]]))
    ideal_dcg = {
        query_id: _dcg(
            sorted(
                [
                    grade
                    for (candidate_query, _), grade in grades.items()
                    if candidate_query == query_id
                ],
                reverse=True,
            )[:10]
        )
        for query_id in query_ids
    }
    reports: list[dict[str, object]] = []
    ndcg_by_system: dict[str, dict[str, float]] = {}
    for system in SYSTEMS:
        per_query: dict[str, dict[str, object]] = {}
        for query_id in query_ids:
            ranked_grades = [
                grades[(query_id, canonical_id)]
                for canonical_id in rankings[system][query_id]
            ]
            ndcg = (
                _dcg(ranked_grades) / ideal_dcg[query_id]
                if ideal_dcg[query_id]
                else 0.0
            )
            per_query[query_id] = {
                "ndcg_at_10": ndcg,
                "precision_at_10": sum(grade >= 2 for grade in ranked_grades) / 10,
                "mean_grade": sum(ranked_grades) / 10,
                "ranked_grades": ranked_grades,
            }
        ndcg_by_system[system] = {
            query_id: cast(float, metrics["ndcg_at_10"])
            for query_id, metrics in per_query.items()
        }
        reports.append(
            {
                "system_id": system,
                "mean_ndcg_at_10": sum(ndcg_by_system[system].values()) / 5,
                "mean_precision_at_10": sum(
                    cast(float, metrics["precision_at_10"])
                    for metrics in per_query.values()
                )
                / 5,
                "mean_grade": sum(
                    cast(float, metrics["mean_grade"])
                    for metrics in per_query.values()
                )
                / 5,
                "per_query": per_query,
            }
        )
    winners = {
        query_id: max(
            SYSTEMS,
            key=lambda system: (
                ndcg_by_system[system][query_id],
                -SYSTEMS.index(system),
            ),
        )
        for query_id in query_ids
    }
    report = {
        "artifact_kind": "reranker_cultural_heldout_evaluation_report",
        "evaluation_scope": "owner_directed_exploratory_heldout",
        "query_count": 5,
        "judged_pool_pair_count": len(grades),
        "judgment_history_event_count": history_count,
        "input_checksums": {
            "rankings": _checksum(args.rankings),
            "pool": _checksum(args.pool),
            "judgments": _checksum(args.judgments),
        },
        "systems": reports,
        "per_query_winner": winners,
        "reranker_mean_ndcg_delta": {
            baseline: sum(
                ndcg_by_system["reranker_image_100"][query_id]
                - ndcg_by_system[baseline][query_id]
                for query_id in query_ids
            )
            / 5
            for baseline in ("text_only", "image_only")
        },
        "evidence_classification": "reranker_does_not_transfer_to_cultural_probe",
        "limitations": [
            "Five owner-directed queries provide diagnostic evidence, not a general benchmark.",
            "One human assessor defines generic relevance and personal preference may affect grades.",
            "The probe compares a frozen image-100 reranker and does not test a text-image union.",
            "The spent probe must not be used as fresh heldout evidence after architecture changes.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "classification": report["evidence_classification"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
