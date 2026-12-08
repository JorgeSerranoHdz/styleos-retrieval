"""Unit and synthetic end-to-end tests for StyleOS Phase 1 open expander pipeline."""

from __future__ import annotations

import importlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from styleos.expander import (
    GENERAL_ECOMMERCE_CATEGORIES,
    HM_MENSWEAR_CATEGORIES,
    ExpanderDecision,
    build_json_schema,
    generate_seed_queries,
    normalize_for_dedup,
    validate_decision_against_query,
)
from styleos.retrieval.constraints import (
    build_tiered_eligibility_mask,
    evaluate_product_constraints,
    extract_constraints,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

seeds_mod = importlib.import_module("build_sft_seed_queries")
gen_mod = importlib.import_module("generate_expander_sft")
prep_mod = importlib.import_module("prepare_sft_dataset")
eval_mod = importlib.import_module("evaluate_expander")


def _sample_plan_payload(**overrides: Any) -> dict[str, Any]:
    hc = {
        "budget": {"min_amount": None, "max_amount": 80.0, "currency": "EUR"},
        "required_categories": [],
        "excluded_categories": ["Blazer"],
        "color_families": ["Dark Green"],
        "required_materials": ["corduroy"],
        "excluded_attributes": ["logo"],
    }
    if "hard_constraints" in overrides:
        hc.update(overrides.pop("hard_constraints"))
    searches = overrides.pop(
        "searches",
        [
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Jacket"],
                "description": "Dark green corduroy zip workwear jacket with clean collar",
                "materials": ["corduroy"],
                "color_families": ["Dark Green"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Relaxed beige woven cotton chinos with clean straight front",
                "materials": ["cotton"],
                "color_families": ["Beige"],
            },
        ],
    )
    return {
        "kind": "plan",
        "plan": {
            "interpretation": "Structured corduroy outerwear look without blazers or visible logos.",
            "hard_constraints": hc,
            "searches": searches,
        },
        "question": None,
        **overrides,
    }


def test_contract_schema_valid_and_rejection_cases() -> None:
    open_schema = build_json_schema()
    closed_schema = build_json_schema(HM_MENSWEAR_CATEGORIES)
    assert open_schema["properties"]["kind"]["enum"] == ["plan", "clarify"]
    assert (
        closed_schema["properties"]["plan"]["anyOf"][0]["properties"]["searches"]["items"][
            "properties"
        ]["categories"]["items"]["enum"]
        == sorted(set(HM_MENSWEAR_CATEGORIES))
    )

    query = (
        "Dark green corduroy jacket under €80, no blazer, without prominent logos"
    )
    valid_raw = json.dumps(_sample_plan_payload())
    valid_report = validate_decision_against_query(
        valid_raw, query, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert valid_report.valid is True
    assert valid_report.decision is not None
    assert valid_report.decision.kind == "plan"
    assert valid_report.preservation_rate == 1.0

    clarify_raw = json.dumps(
        {
            "kind": "clarify",
            "plan": None,
            "question": "¿Puedes describir qué prendas o materiales buscas exactamente?",
        }
    )
    clarify_report = validate_decision_against_query(
        clarify_raw, "Estilo inventado velmora", allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert clarify_report.valid is True
    assert clarify_report.decision is not None
    assert clarify_report.decision.kind == "clarify"

    dropped_budget = validate_decision_against_query(
        json.dumps(_sample_plan_payload(hard_constraints={"budget": None})),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert dropped_budget.valid is False
    assert "budget_max_not_preserved:80.0" in dropped_budget.errors

    leaked_category = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Blazer"],
                        "description": "Tailored dark green corduroy blazer without logos",
                        "materials": ["corduroy"],
                        "color_families": ["Dark Green"],
                    }
                ]
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert leaked_category.valid is False
    assert any(e.startswith("excluded_category_violation:") for e in leaked_category.errors)

    leaked_logo = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Jacket"],
                        "description": "Dark green corduroy jacket with chest logo patch",
                        "materials": ["corduroy"],
                        "color_families": ["Dark Green"],
                    }
                ]
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert leaked_logo.valid is False
    assert any(e.startswith("excluded_attribute_violation:") for e in leaked_logo.errors)

    out_of_taxonomy = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Overshirt"],
                        "description": "Dark green corduroy overshirt with clean buttons",
                        "materials": ["corduroy"],
                        "color_families": ["Dark Green"],
                    }
                ]
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert out_of_taxonomy.valid is False
    assert "invalid_branch_category:Overshirt" in out_of_taxonomy.errors

    missing_material = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                hard_constraints={"required_materials": []},
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Jacket"],
                        "description": "Dark green brushed cotton work jacket clean collar",
                        "materials": ["cotton"],
                        "color_families": ["Dark Green"],
                    }
                ],
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert missing_material.valid is False
    assert "required_material_missing:corduroy" in missing_material.errors

    invalid_envelope = validate_decision_against_query(
        json.dumps(_sample_plan_payload(question="Should not exist")),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert invalid_envelope.valid is False
    assert invalid_envelope.decision is None
    assert any(e.startswith("schema:") for e in invalid_envelope.errors)


def test_tiered_eligibility_mask_and_sneaker_exclusion() -> None:
    sneaker_constraints = extract_constraints(
        "Smart-casual dinner under €120, no jeans and no sneakers"
    )
    assert "Sneakers" in sneaker_constraints.excluded_types
    assert sneaker_constraints.excluded_terms == ("jeans", "denim")

    catalog_relaxed = [
        {
            "canonical_id": "p-green-plain",
            "product_type_name": "Trousers",
            "colour_group_name": "Dark Green",
            "perceived_colour_master_name": "Green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Slim tailored cotton twill trousers.",
        },
        {
            "canonical_id": "p-khaki-cord",
            "product_type_name": "Trousers",
            "colour_group_name": "Greenish Khaki",
            "perceived_colour_master_name": "Khaki green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Wide-wale cotton corduroy 5-pocket trousers.",
        },
    ]
    cord_constraints = extract_constraints("Show me dark green corduroy trousers.")
    assert cord_constraints.required_materials == ("corduroy",)
    assert cord_constraints.required_colors == ("Dark Green",)

    mask_relaxed, tier_relaxed = build_tiered_eligibility_mask(
        catalog_relaxed,
        cord_constraints,
        enforce_required_types=True,
        enforce_required_colors=True,
        enforce_required_materials=True,
    )
    assert tier_relaxed == "color_family_relaxed"
    assert mask_relaxed.tolist() == [False, True]
    audit_relaxed = evaluate_product_constraints(
        catalog_relaxed[1],
        cord_constraints,
        check_required=True,
        allow_color_family=True,
    )
    assert audit_relaxed.violations == ()

    catalog_exact = [
        *catalog_relaxed,
        {
            "canonical_id": "p-dark-green-cord",
            "product_type_name": "Trousers",
            "colour_group_name": "Dark Green",
            "perceived_colour_master_name": "Green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Dark green cotton corduroy trousers.",
        },
    ]
    mask_exact, tier_exact = build_tiered_eligibility_mask(
        catalog_exact,
        cord_constraints,
        enforce_required_types=True,
        enforce_required_colors=True,
        enforce_required_materials=True,
    )
    assert tier_exact == "exact"
    assert mask_exact.tolist() == [False, False, True]


def test_benchmark_integrity_and_zero_leakage() -> None:
    bench_path = ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    cases = bench["cases"]
    assert len(cases) == 30
    assert Counter(c["split"] for c in cases) == {"dev": 15, "test": 15}
    assert Counter(c["slice"] for c in cases) == {
        "cultural_reference": 6,
        "aesthetic_style": 6,
        "attribute_material": 6,
        "budget_and_exclusions": 6,
        "abstention_clarify": 6,
    }
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == 30
    norm_queries = [normalize_for_dedup(c["query"]) for c in cases]
    assert len(set(norm_queries)) == 30

    seeds = generate_seed_queries(
        count=600,
        seed=42,
        forbidden_queries=[c["query"] for c in cases],
    )
    seed_norms = {normalize_for_dedup(s.query) for s in seeds}
    assert len(seeds) == 600
    assert seed_norms.isdisjoint(norm_queries)
    assert set(GENERAL_ECOMMERCE_CATEGORIES) - set(HM_MENSWEAR_CATEGORIES) == {
        "Chinos",
        "Jeans",
        "Loafers",
        "Overshirt",
    }


def test_synthetic_end_to_end_pipeline(tmp_path: Path) -> None:
    seeds_dir = tmp_path / "seeds"
    seed_manifest = seeds_mod.build_seeds(
        output_dir=seeds_dir,
        count=40,
        seed=7,
    )
    assert seed_manifest["count"] == 40
    assert seed_manifest["leakage_count"] == 0
    seeds_path = seeds_dir / "seed-queries.jsonl"
    assert seeds_path.is_file()

    teacher_dir = tmp_path / "teacher-fake"
    first_run = gen_mod.run_generation(
        seeds_path=seeds_path,
        output_dir=teacher_dir,
        model_config_path=gen_mod.DEFAULT_MODEL_CONFIG,
        limit=25,
        fake=True,
    )
    assert first_run["accepted_total"] == 25
    assert first_run["rejected_total"] == 0
    assert first_run["accepted_this_run"] == 25

    second_run = gen_mod.run_generation(
        seeds_path=seeds_path,
        output_dir=teacher_dir,
        model_config_path=gen_mod.DEFAULT_MODEL_CONFIG,
        limit=30,
        fake=True,
    )
    assert second_run["accepted_total"] == 30
    assert second_run["rejected_total"] == 0
    assert second_run["accepted_this_run"] == 5
    assert (teacher_dir / "progress.json").is_file()
    assert (teacher_dir / "runtime.json").is_file()
    progress = json.loads((teacher_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["completed"] == 30
    assert progress["total"] == 30
    assert progress["accepted_total"] == 30

    sft_dir = tmp_path / "sft"
    sft_manifest = prep_mod.prepare_sft_splits(
        accepted_path=teacher_dir / "accepted.jsonl",
        output_dir=sft_dir,
        val_ratio=0.1,
        seed=42,
    )
    assert sft_manifest["train_count"] + sft_manifest["val_count"] == 30
    assert sft_manifest["val_count"] >= 1
    for split_file in (sft_dir / "train.jsonl", sft_dir / "val.jsonl"):
        for line in split_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert [m["role"] for m in row["messages"]] == [
                "system",
                "user",
                "assistant",
            ]
            ExpanderDecision.model_validate_json(row["messages"][2]["content"])

    eval_out = tmp_path / "eval-fake.json"
    eval_report = eval_mod.evaluate_benchmark(
        benchmark_path=eval_mod.DEFAULT_BENCHMARK,
        predictions_path=None,
        output_path=eval_out,
        split="all",
        fake=True,
    )
    summary = eval_report["summary"]
    assert summary["n"] == 30
    assert summary["schema_valid_rate"] == 1.0
    assert summary["valid_overall_rate"] == 1.0
    assert summary["kind_accuracy"] == 1.0
    assert summary["taxonomy_compliance_rate"] == 1.0
    assert summary["budget_preservation_rate"] == 1.0
    assert summary["exclusion_compliance_rate"] == 1.0
    assert summary["material_preservation_rate"] == 1.0
