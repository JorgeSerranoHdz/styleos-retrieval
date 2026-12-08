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

from styleos.expander.contract import (
    _category_roots,
    _free_form_category_matches,
    _positive_text_contains,
    _text_contains,
    validate_decision_against_query,
)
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
        # Applicability is a benchmark property, independent of prediction validity.
        budget_ok: bool | None = (
            False if case["expected_budget_max"] is not None else None
        )
        exclusion_ok: bool | None = (
            False
            if (
                case["expected_excluded_categories"]
                or case["expected_excluded_attributes"]
            )
            else None
        )
        material_ok: bool | None = False if case["expected_materials"] else None
        cues = case.get("expected_cues") or []
        cue_hit_rate: float | None = 0.0 if cues else None

        if decision is not None and kind_match:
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
                        and abs(hc.budget.max_amount - case["expected_budget_max"])
                        < 1e-6
                        and hc.budget.currency.upper() == "EUR"
                    )
                if (
                    case["expected_excluded_categories"]
                    or case["expected_excluded_attributes"]
                ):
                    branch_cats = {
                        c for b in decision.plan.searches for c in b.categories
                    }

                    def matches(
                        category: str, expected: str, free_form: bool = allowed is None
                    ) -> bool:
                        return (
                            _free_form_category_matches(category, expected)
                            if free_form
                            else category == expected
                        )

                    expected_cats = [
                        c
                        for c in case["expected_excluded_categories"]
                        if allowed is None or c in allowed
                    ]
                    branch_texts = [
                        text
                        for b in decision.plan.searches
                        for text in (b.description, *b.materials)
                    ]
                    cat_ok = all(
                        any(
                            matches(recorded, expected)
                            for recorded in hc.excluded_categories
                        )
                        and not any(
                            matches(category, expected) for category in branch_cats
                        )
                        and not (
                            allowed is None
                            and _category_roots(expected) & {"hat", "cap", "beanie"}
                            and any(
                                _text_contains(text, term)
                                for text in branch_texts
                                for term in ("hat", "cap", "beanie")
                            )
                        )
                        for expected in expected_cats
                    )
                    attr_ok = all(
                        (
                            any(
                                _text_contains(attr, expected)
                                for attr in hc.excluded_attributes
                            )
                            or (
                                expected.casefold() in {"jeans", "denim"}
                                and (allowed is None or "Jeans" in allowed)
                                and any(
                                    category.strip().casefold() in {"jeans", "denim"}
                                    for category in hc.excluded_categories
                                )
                            )
                        )
                        and not any(
                            _text_contains(text, term)
                            for text in (*branch_texts, *branch_cats)
                            for term in (
                                ("jeans", "denim")
                                if expected.casefold() in {"jeans", "denim"}
                                else (expected,)
                            )
                        )
                        for expected in case["expected_excluded_attributes"]
                    )
                    exclusion_ok = cat_ok and attr_ok
                if case["expected_materials"]:
                    texts = [
                        *hc.required_materials,
                        *(m for b in decision.plan.searches for m in b.materials),
                        *(b.description for b in decision.plan.searches),
                    ]
                    material_ok = all(
                        any(_positive_text_contains(text, material) for text in texts)
                        for material in case["expected_materials"]
                    )
                if cues:
                    text_blob = (
                        decision.plan.interpretation
                        + " "
                        + " ".join(b.description for b in decision.plan.searches)
                    ).casefold()
                    cue_hit_rate = sum(c.casefold() in text_blob for c in cues) / len(
                        cues
                    )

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

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        lats = sorted(
            float(i["latency_ms"]) for i in items if i["latency_ms"] is not None
        )
        rates: dict[str, Any] = {}
        counts: dict[str, dict[str, float | int]] = {}
        for metric, key in {
            "schema_valid_rate": "schema_valid",
            "valid_overall_rate": "valid_overall",
            "kind_accuracy": "kind_match",
            "taxonomy_compliance_rate": "taxonomy_ok",
            "budget_preservation_rate": "budget_ok",
            "exclusion_compliance_rate": "exclusion_ok",
            "material_preservation_rate": "material_ok",
            "mean_cue_hit_rate": "cue_hit_rate",
        }.items():
            values = [i[key] for i in items if i[key] is not None]
            numerator = sum(values)
            denominator = len(values)
            counts[metric] = {"numerator": numerator, "denominator": denominator}
            rates[metric] = numerator / denominator if denominator else None
        return {
            "n": len(items),
            **rates,
            "metric_counts": counts,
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
            raise FileNotFoundError(
                "predictions JSONL is required unless --fake is set"
            )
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
