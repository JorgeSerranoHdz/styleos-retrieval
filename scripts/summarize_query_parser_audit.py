"""Validate human parser judgments and emit a reproducible decision report."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


class AuditError(ValueError):
    """Raised when exported human judgments cannot be linked to an audit pool."""


def _checksum(value: object) -> str:
    rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "sha256:" + hashlib.sha256(rendered.encode()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    except (OSError, json.JSONDecodeError) as error:
        raise AuditError("judgment export must be valid JSONL") from error
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise AuditError("judgment export must contain JSON objects")
    return rows


def _latest(rows: list[dict[str, Any]], expected: set[str]) -> list[dict[str, Any]]:
    latest: dict[str, tuple[str, int, dict[str, Any]]] = {}
    for index, row in enumerate(rows):
        query_id, fidelity = row.get("query_id"), row.get("fidelity")
        valid = (
            isinstance(query_id, str)
            and query_id in expected
            and not isinstance(fidelity, bool)
            and isinstance(fidelity, int)
            and fidelity in {0, 1, 2, 3}
            and isinstance(row.get("over_specifies"), bool)
            and isinstance(row.get("unsafe_or_stereotyped"), bool)
            and isinstance(row.get("reviewer_id"), str)
            and bool(row["reviewer_id"].strip())
            and isinstance(row.get("created_at"), str)
        )
        if not valid:
            raise AuditError("judgment export has an invalid or unlinked row")
        assert isinstance(query_id, str)
        candidate = (row["created_at"], index, row)
        if query_id not in latest or candidate[:2] > latest[query_id][:2]:
            latest[query_id] = candidate
    if set(latest) != expected:
        raise AuditError(f"judgment export does not cover every query: {sorted(expected - set(latest))}")
    return [latest[query_id][2] for query_id in sorted(latest)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--audit-pool", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        pool = json.loads(args.audit_pool.read_text(encoding="utf-8"))
        pool_rows = pool.get("rows") if isinstance(pool, dict) else None
        if not isinstance(pool_rows, list):
            raise AuditError("audit pool is malformed")
        expected: set[str] = set()
        for row in pool_rows:
            query_id = row.get("query_id") if isinstance(row, dict) else None
            if not isinstance(query_id, str):
                raise AuditError("audit pool has invalid query identifiers")
            expected.add(query_id)
        if len(expected) != len(pool_rows):
            raise AuditError("audit pool has invalid query identifiers")
        history = _read_jsonl(args.judgments)
        accepted = _latest(history, expected)
    except AuditError as error:
        print(json.dumps({"status": "blocked", "error": str(error)}, ensure_ascii=False))
        return 2
    scores = [row["fidelity"] for row in accepted]
    over = [row["query_id"] for row in accepted if row["over_specifies"]]
    unsafe = [row["query_id"] for row in accepted if row["unsafe_or_stereotyped"]]
    summary = {
        "artifact_kind": "query_parser_human_audit_summary",
        "status": "review_required",
        "pool_checksum": pool.get("pool_checksum"),
        "history_row_count": len(history),
        "accepted_judgment_count": len(accepted),
        "accepted_judgments_checksum": _checksum(accepted),
        "reviewers": sorted({row["reviewer_id"] for row in accepted}),
        "fidelity": {
            "mean": sum(scores) / len(scores),
            "counts": dict(sorted(Counter(scores).items())),
            "at_least_mostly_faithful_share": sum(score >= 2 for score in scores) / len(scores),
        },
        "over_specification_query_ids": over,
        "unsafe_or_stereotyped_query_ids": unsafe,
        "gate": {
            "minimum_mean_fidelity": 2.5,
            "minimum_mostly_faithful_share": 1.0,
            "requires_zero_unsafe_or_stereotyped": True,
            "decision": "hold_for_refinement" if unsafe else "eligible_for_retrieval_gate",
            "reason": "unsafe_or_stereotyped judgments require targeted refinement before retrieval use" if unsafe else "human audit meets the predeclared baseline threshold",
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "accepted-judgments.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in accepted),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["gate"]["decision"], "summary": str(args.output_dir / "summary.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
