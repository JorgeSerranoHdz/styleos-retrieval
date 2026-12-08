"""Evaluate any expander prediction JSONL (or --fake) against open-expander-benchmark-v1."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.contract import validate_decision_against_query
from styleos.expander.synthetic_data import (
    TaxonomyMode,
    categories_for_mode,
    simulate_teacher_response,
)

DEFAULT_BENCHMARK = ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"


def _evaluate_subset(
    rows: list[dict[str, Any]], predictions: dict[str, dict[str, Any]], *, fake: bool
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in rows:
        cid = case["id"]
        mode: TaxonomyMode = case["taxonomy_mode"]
        allowed = categories_for_mode(mode)
        pred = predictions.get(cid, {})
        raw = (
            simulate_teacher_response(
                case["query"],
                allowed,
                expect_clarify=(case["expected_kind"] == "clarify"),
            )
            if fake
            else str(pred.get("raw_output") or pred.get("assistant_json") or "")
        )
        latency_ms = 0.1 if fake else pred.get("latency_ms")

        report = validate_decision_against_query(
            raw, case["query"], allowed_categories=allowed
        )
        decision = report.decision
        kind_match = decision is not None and decision.kind == case["expected_kind"]

        taxonomy_ok = False
        budget_ok: bool | None = None
        exclusion_ok: bool | None = None
        material_ok: bool | None = None
        cue_hit_rate: float | None = None

        if decision is not None:
            taxonomy_ok = not any(
                e.startswith(("invalid_taxonomy_category", "invalid_branch_category"))
                for e in report.errors
            )
            if decision.kind == "plan" and decision.plan is not None:
                hc = decision.plan.hard_constraints
                if case["expected_budget_max"] is not None:
                    budget_ok = (
                        hc.budget is not None
                        and hc.budget.max_amount is not None
                        and abs(hc.budget.max_amount - case["expected_budget_max"]) < 1e-6
                    )
                if case["expected_excluded_categories"] or case["expected_excluded_attributes"]:
                    branch_cats = {c for b in decision.plan.searches for c in b.categories}
                    rec_cats = {c.casefold() for c in hc.excluded_categories}
                    cat_ok = not (
                        set(case["expected_excluded_categories"]) & branch_cats
                    ) and all(
                        c.casefold() in rec_cats
                        for c in case["expected_excluded_categories"]
                        if allowed is None or c in allowed
                    )
                    attr_ok = not case["expected_excluded_attributes"] or bool(
                        hc.excluded_attributes
                    )
                    exclusion_ok = cat_ok and attr_ok
                if case["expected_materials"]:
                    blob = " ".join(
                        [
                            *hc.required_materials,
                            *(m for b in decision.plan.searches for m in b.materials),
                            *(b.description for b in decision.plan.searches),
                        ]
                    ).casefold()
                    material_ok = all(m.casefold() in blob for m in case["expected_materials"])
                cues = case.get("expected_cues") or []
                if cues:
                    text_blob = (
                        decision.plan.interpretation
                        + " "
                        + " ".join(b.description for b in decision.plan.searches)
                    ).casefold()
                    cue_hit_rate = sum(c.casefold() in text_blob for c in cues) / len(cues)

        results.append(
            {
                "id": cid,
                "slice": case["slice"],
                "taxonomy_mode": mode,
                "schema_valid": report.decision is not None,
                "valid_overall": report.valid and kind_match,
                "kind_match": kind_match,
                "taxonomy_ok": taxonomy_ok,
                "budget_ok": budget_ok,
                "exclusion_ok": exclusion_ok,
                "material_ok": material_ok,
                "cue_hit_rate": cue_hit_rate,
                "errors": list(report.errors),
                "latency_ms": latency_ms,
            }
        )

    def _rate(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [i[key] for i in items if i[key] is not None]
        if not vals:
            return None
        return sum(1 for v in vals if v) / len(vals)

    def _mean(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(i[key]) for i in items if i[key] is not None]
        return statistics.mean(vals) if vals else None

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        lats = sorted(float(i["latency_ms"]) for i in items if i["latency_ms"] is not None)
        return {
            "n": len(items),
            "schema_valid_rate": _rate(items, "schema_valid"),
            "valid_overall_rate": _rate(items, "valid_overall"),
            "kind_accuracy": _rate(items, "kind_match"),
            "taxonomy_compliance_rate": _rate(items, "taxonomy_ok"),
            "budget_preservation_rate": _rate(items, "budget_ok"),
            "exclusion_compliance_rate": _rate(items, "exclusion_ok"),
            "material_preservation_rate": _rate(items, "material_ok"),
            "mean_cue_hit_rate": _mean(items, "cue_hit_rate"),
            "p50_latency_ms": round(statistics.median(lats), 3) if lats else None,
            "p95_latency_ms": (
                round(lats[math.ceil(0.95 * len(lats)) - 1], 3) if lats else None
            ),
        }

    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in results:
        by_slice[item["slice"]].append(item)

    return {
        "summary": _agg(results),
        "by_slice": {name: _agg(items) for name, items in sorted(by_slice.items())},
        "cases": results,
    }


def evaluate_benchmark(
    *,
    benchmark_path: Path,
    predictions_path: Path | None,
    output_path: Path,
    split: str = "dev",
    fake: bool = False,
) -> dict[str, Any]:
    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
    all_cases: list[dict[str, Any]] = bench["cases"]
    selected = (
        all_cases
        if split == "all"
        else [row for row in all_cases if row["split"] == split]
    )
    preds: dict[str, dict[str, Any]] = {}
    if not fake:
        if predictions_path is None or not predictions_path.is_file():
            raise FileNotFoundError("predictions JSONL is required unless --fake is set")
        for line in predictions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            preds[str(row["id"])] = row

    metrics = _evaluate_subset(selected, preds, fake=fake)
    report = {
        "schema_version": "1",
        "benchmark_id": bench["benchmark_id"],
        "split": split,
        "fake": fake,
        **metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    report = evaluate_benchmark(
        benchmark_path=args.benchmark,
        predictions_path=args.predictions,
        output_path=args.output,
        split=args.split,
        fake=args.fake,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
