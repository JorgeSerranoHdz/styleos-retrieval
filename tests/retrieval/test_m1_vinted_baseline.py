"""Synthetic unit and smoke tests for StyleOS x Vinted Milestone 1 components."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from styleos.retrieval.constraints import (
    build_exclusion_mask,
    evaluate_product_constraints,
    extract_constraints,
)
from styleos.retrieval.lexical import BM25Index
from styleos.retrieval.vinted_bridge import build_vinted_search_specs

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
eval_mod = importlib.import_module("evaluate_m1_comparison")
demo_mod = importlib.import_module("query_m1_demo")


def test_extract_constraints_bilingual_budget_exclusions_and_types() -> None:
    c1 = extract_constraints("una chaqueta estilo Steve McQueen por menos de 80 €")
    assert c1.price is not None
    assert c1.price.max_eur == 80.0
    assert c1.required_types == ("Jacket",)
    assert c1.excluded_types == ()

    c2 = extract_constraints(
        "Voy a una boda informal de día en verano. Quiero algo fresco y sin americana."
    )
    assert c2.excluded_types == ("Blazer",)
    assert "Blazer" not in c2.required_types

    c3 = extract_constraints(
        "Trabajo de pie en una librería. Quiero calzado cerrado y nada de vaqueros."
    )
    assert c3.excluded_terms == ("jeans", "denim")
    assert "Trousers" not in c3.required_types

    c4 = extract_constraints("I am looking for a striped long-sleeve T-shirt.")
    assert c4.required_types == ("T-shirt",)

    c5 = extract_constraints("Old money para verano, sin logos grandes")
    assert c5.no_prominent_logos is True


def test_evaluate_constraints_price_checked_vs_unchecked() -> None:
    constraints = extract_constraints("una chaqueta estilo Steve McQueen por menos de 80 €")
    hm_item = {
        "canonical_id": "hm:0735123002",
        "product_name": "Barack Harrington Jacket",
        "product_type_name": "Jacket",
        "colour_group_name": "Beige",
        "graphical_appearance_name": "Solid",
        "detail_description": "Jacket with stand-up collar.",
    }
    hm_audit = evaluate_product_constraints(hm_item, constraints, check_required=True)
    assert hm_audit.violations == ()
    assert hm_audit.unchecked == ("price_max_eur",)

    cheap_vinted = {**hm_item, "price_eur": 65.0}
    ok_audit = evaluate_product_constraints(cheap_vinted, constraints, check_required=True)
    assert ok_audit.violations == ()
    assert ok_audit.unchecked == ()

    expensive_vinted = {**hm_item, "price_eur": 145.0}
    bad_audit = evaluate_product_constraints(
        expensive_vinted, constraints, check_required=True
    )
    assert len(bad_audit.violations) == 1
    assert "price_eur=145.00>max_80.00" in bad_audit.violations[0]


def test_build_exclusion_mask_filters_blazers_jeans_and_logos() -> None:
    rows = [
        {
            "canonical_id": "1",
            "product_type_name": "Blazer",
            "colour_group_name": "Dark Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Linen blazer",
        },
        {
            "canonical_id": "2",
            "product_type_name": "Trousers",
            "colour_group_name": "Blue",
            "graphical_appearance_name": "Denim",
            "detail_description": "Straight denim jeans",
        },
        {
            "canonical_id": "3",
            "product_type_name": "Shirt",
            "colour_group_name": "White",
            "graphical_appearance_name": "Front print",
            "detail_description": "Cotton shirt with logo",
        },
        {
            "canonical_id": "4",
            "product_type_name": "Shirt",
            "colour_group_name": "White",
            "graphical_appearance_name": "Solid",
            "detail_description": "Plain breathable linen shirt",
        },
    ]
    constraints = extract_constraints(
        "Algo fresco sin americana, sin vaqueros y sin logos"
    )
    mask = build_exclusion_mask(rows, constraints)
    assert mask.tolist() == [False, False, False, True]


def test_bm25_index_ranking_mask_and_zero_overlap() -> None:
    ids = ("p1", "p2", "p3")
    products = {
        "p1": {
            "product_name": "Corduroy Pants",
            "product_type_name": "Trousers",
            "product_group_name": "Garment Lower body",
            "colour_group_name": "Dark Green",
            "perceived_colour_master_name": "Green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Dark green corduroy trousers straight leg.",
        },
        "p2": {
            "product_name": "Blue Jeans",
            "product_type_name": "Trousers",
            "product_group_name": "Garment Lower body",
            "colour_group_name": "Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Denim",
            "detail_description": "Classic washed denim jeans.",
        },
        "p3": {
            "product_name": "White Tee",
            "product_type_name": "T-shirt",
            "product_group_name": "Garment Upper body",
            "colour_group_name": "White",
            "perceived_colour_master_name": "White",
            "graphical_appearance_name": "Solid",
            "detail_description": "Plain crew-neck cotton t-shirt.",
        },
    }
    index = BM25Index.from_products(ids, products)
    hits = index.search("dark green corduroy trousers", limit=3)
    assert hits[0].canonical_id == "p1"
    assert set(hits[0].matched_terms) == {"dark", "green", "corduroy", "trousers"}
    only_p1 = index.search(
        "trousers",
        limit=3,
        eligibility=build_exclusion_mask(
            [products[k] for k in ids],
            extract_constraints("trousers sin vaqueros"),
        ),
    )
    assert [h.canonical_id for h in only_p1] == ["p1"]
    assert index.search("estilo Steve McQueen", limit=3) == ()


def test_vinted_bridge_builds_native_urls_and_excludes_types() -> None:
    constraints = extract_constraints(
        "una chaqueta estilo Steve McQueen por menos de 80 € sin americana"
    )
    plan = {
        "searches": [
            {"types": ["Blazer"], "description": "Navy wool blazer"},
            {
                "types": ["Jacket"],
                "description": "Short beige Harrington jacket with zip front",
            },
        ]
    }
    specs = build_vinted_search_specs(
        "una chaqueta estilo Steve McQueen por menos de 80 € sin americana",
        constraints,
        plan,
    )
    assert len(specs) == 1
    assert specs[0].price_to_eur == 80.0
    parsed = parse_qs(urlparse(specs[0].vinted_url).query)
    assert parsed["price_to"] == ["80"]
    assert "Harrington" in parsed["search_text"][0]


def test_m1_fake_evaluation_and_demo_smoke(tmp_path: Path) -> None:
    out = tmp_path / "m1-fake.json"
    report = eval_mod.run_evaluation(
        cases_path=eval_mod.DEFAULT_CASES, output_path=out, fake=True
    )
    assert out.is_file()
    parsed = json.loads(out.read_text(encoding="utf-8"))
    assert parsed["simulation"] is True
    assert parsed["price_contract_verification"]["all_passed"] is True
    assert len(report["cases"]) == 16

    demo_out = demo_mod.run_demo_query(
        query="una chaqueta estilo Steve McQueen por menos de 80 €",
        case_id=None,
        plan_case_id="m1-steve-mcqueen",
        limit=5,
        fake=True,
    )
    assert demo_out["constraints"]["price_max_eur"] == 80.0
    assert demo_out["constraints"]["required_types"] == ["Jacket"]
    assert len(demo_out["semantic_results"]) >= 1
    assert all(item["type"] == "Jacket" for item in demo_out["semantic_results"])
