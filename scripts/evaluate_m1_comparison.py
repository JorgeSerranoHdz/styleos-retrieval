"""Milestone 1 offline 3-way evaluation over authorized H&M data and precomputed vectors.

Compares:
1. lexical_bm25 (plus filtered lexical control)
2. semantic_direct (Qwen dual-modality rank_direct on raw query vectors)
3. semantic_expanded (expanded plan/Bonsai retrieval + R26 repairs + explicit constraints)

Never loads Qwen or calls external APIs; uses precomputed official embeddings/vectors
in official mode, or synthetic fixtures in --fake mode.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import islice, zip_longest
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import serve_retrieval as demo
from attribute_ranker import AttributeRanker, repair_padded_vests

from styleos.embeddings.contracts import DeterministicFakeEncoder
from styleos.retrieval.constraints import (
    QueryConstraints,
    build_exclusion_mask,
    build_tiered_eligibility_mask,
    evaluate_product_constraints,
    extract_constraints,
)
from styleos.retrieval.lexical import BM25Index
from styleos.retrieval.product_search import (
    explicit_color_groups,
    resolve_product_types,
    search_product_types,
)

DEFAULT_CASES = ROOT / "configs/evaluation/studies/vinted-m1-eval-cases.json"
DEFAULT_OUTPUT = ROOT / "data/derived/evaluation/vinted-m1/comparison-report.json"

_SYNTHETIC_LISTINGS: tuple[dict[str, Any], ...] = (
    {
        "canonical_id": "vinted-fx:01",
        "product_name": "Baracuta G9 Style Harrington Jacket",
        "product_type_name": "Jacket",
        "product_group_name": "Garment Upper body",
        "colour_group_name": "Beige",
        "perceived_colour_master_name": "Beige",
        "graphical_appearance_name": "Solid",
        "detail_description": "Short beige zip Harrington jacket with stand collar.",
        "price_eur": 65.0,
    },
    {
        "canonical_id": "vinted-fx:02",
        "product_name": "Vintage Leather Racer Jacket",
        "product_type_name": "Jacket",
        "product_group_name": "Garment Upper body",
        "colour_group_name": "Dark Beige",
        "perceived_colour_master_name": "Brown",
        "graphical_appearance_name": "Solid",
        "detail_description": "Brown leather cafe racer jacket inspired by 1960s style.",
        "price_eur": 145.0,
    },
    {
        "canonical_id": "vinted-fx:03",
        "product_name": "Logo Bomber Jacket",
        "product_type_name": "Jacket",
        "product_group_name": "Garment Upper body",
        "colour_group_name": "Black",
        "perceived_colour_master_name": "Black",
        "graphical_appearance_name": "Front print",
        "detail_description": "Black zip bomber jacket with large chest logo.",
        "price_eur": 45.0,
    },
    {
        "canonical_id": "vinted-fx:04",
        "product_name": "Olive Field Jacket",
        "product_type_name": "Jacket",
        "product_group_name": "Garment Upper body",
        "colour_group_name": "Greenish Khaki",
        "perceived_colour_master_name": "Khaki green",
        "graphical_appearance_name": "Solid",
        "detail_description": "Olive cotton field jacket with four front pockets.",
        "price_eur": 78.0,
    },
    {
        "canonical_id": "vinted-fx:05",
        "product_name": "Chunky Wool Cardigan",
        "product_type_name": "Cardigan",
        "product_group_name": "Garment Upper body",
        "colour_group_name": "Olive",
        "perceived_colour_master_name": "Khaki green",
        "graphical_appearance_name": "Solid",
        "detail_description": "Plain knit wool-blend cardigan with horn buttons.",
        "price_eur": 38.0,
    },
    {
        "canonical_id": "vinted-fx:06",
        "product_name": "Graphic Logo Cardigan",
        "product_type_name": "Cardigan",
        "product_group_name": "Garment Upper body",
        "colour_group_name": "Black",
        "perceived_colour_master_name": "Black",
        "graphical_appearance_name": "Placement print",
        "detail_description": "Cardigan with bold back logo print.",
        "price_eur": 35.0,
    },
    {
        "canonical_id": "vinted-fx:07",
        "product_name": "Luxury Cashmere Cardigan",
        "product_type_name": "Cardigan",
        "product_group_name": "Garment Upper body",
        "colour_group_name": "Dark Grey",
        "perceived_colour_master_name": "Grey",
        "graphical_appearance_name": "Solid",
        "detail_description": "Fine plain knit cashmere cardigan.",
        "price_eur": 120.0,
    },
    {
        "canonical_id": "vinted-fx:08",
        "product_name": "Cotton Chino Trousers",
        "product_type_name": "Trousers",
        "product_group_name": "Garment Lower body",
        "colour_group_name": "Beige",
        "perceived_colour_master_name": "Beige",
        "graphical_appearance_name": "Solid",
        "detail_description": "Straight-leg cotton chinos.",
        "price_eur": 32.0,
    },
)


def _load_plan(spec: Mapping[str, Any]) -> dict[str, Any]:
    raw = json.loads((ROOT / spec["plan_path"]).read_text(encoding="utf-8"))
    selector = spec["plan_selector"]
    if selector == "plan":
        return dict(raw["plan"])
    if selector.startswith("id:"):
        target_id = selector.removeprefix("id:")
        for entry in raw:
            if entry.get("id") == target_id:
                return dict(entry["plan"])
    raise ValueError(f"Unable to locate plan with selector {selector}")


def _rank_branches_constrained(
    matrices: Any,
    catalogue: Mapping[str, Mapping[str, Any]],
    searches: Sequence[Mapping[str, Any]],
    vectors: NDArray[np.float32],
    exclusion_mask: NDArray[np.bool_],
    *,
    ranker: AttributeRanker | None = None,
    query: str = "",
    branch_limit: int = 3,
) -> list[str]:
    ids = matrices.canonical_ids
    types = [catalogue[cid]["product_type_name"] for cid in ids]
    colors = np.asarray([catalogue[cid]["colour_group_name"] for cid in ids])
    allowed_set = {
        cid for cid, keep in zip(ids, exclusion_mask, strict=True) if bool(keep)
    }

    branches: list[list[str]] = []
    for search, vector in zip(searches, vectors, strict=True):
        description = str(search["description"])
        palette = explicit_color_groups(description)
        eligibility = exclusion_mask.copy()
        if palette:
            eligibility &= np.isin(colors, palette)
        hits = search_product_types(
            identifiers=ids,
            product_types=types,
            allowed_types=resolve_product_types(description, search["types"]),
            eligibility=eligibility,
            query=vector,
            text=matrices.text,
            image=matrices.image,
            limit=branch_limit,
        )
        branches.append([hit.canonical_id for hit in hits])

    by_depth = (
        item for level in zip_longest(*branches) for item in level if item is not None
    )
    baseline = list(islice(dict.fromkeys(by_depth), demo.LIMIT))
    if ranker is None:
        return baseline

    repaired = ranker.repair(baseline, searches, vectors)
    repaired = repair_padded_vests(
        matrices, catalogue, ranker, repaired, searches, vectors, query
    )
    filtered = [cid for cid in repaired if cid in allowed_set]
    if len(filtered) < demo.LIMIT:
        for cid in baseline:
            if cid in allowed_set and cid not in filtered:
                filtered.append(cid)
            if len(filtered) >= demo.LIMIT:
                break
    return filtered[: demo.LIMIT]


def _rank_direct_constrained(
    matrices: Any,
    vector: NDArray[np.float32],
    eligibility: NDArray[np.bool_] | None = None,
) -> list[str]:
    ids = np.asarray(matrices.canonical_ids)
    text, image = matrices.text @ vector, matrices.image @ vector
    standardized = [
        (scores - scores.mean()) / max(float(scores.std()), 1e-6)
        for scores in (text, image)
    ]
    combined = 0.5 * (standardized[0] + standardized[1])
    if eligibility is None:
        pool = np.union1d(
            np.lexsort((ids, -text))[:100], np.lexsort((ids, -image))[:100]
        )
        return ids[pool[np.lexsort((ids[pool], -combined[pool]))[: demo.LIMIT]]].tolist()
    eligible_idx = np.flatnonzero(eligibility)
    if not len(eligible_idx):
        return []
    order = np.lexsort((ids[eligible_idx], -combined[eligible_idx]))[: demo.LIMIT]
    return ids[eligible_idx[order]].tolist()


def _cue_matches(product: Mapping[str, Any], cue: Mapping[str, Any]) -> bool:
    if "types" in cue and product.get("product_type_name") not in cue["types"]:
        return False
    color_match = True
    if "colors" in cue or "master_colors" in cue:
        in_group = product.get("colour_group_name") in cue.get("colors", ())
        in_master = product.get("perceived_colour_master_name") in cue.get(
            "master_colors", ()
        )
        color_match = in_group or in_master
    if not color_match:
        return False

    has_app = "appearances" in cue
    has_rx = "regex" in cue
    if has_app or has_rx:
        app_ok = bool(
            has_app and product.get("graphical_appearance_name") in cue["appearances"]
        )
        blob = " ".join(
            str(product.get(field) or "")
            for field in (
                "product_name",
                "product_type_name",
                "colour_group_name",
                "graphical_appearance_name",
                "detail_description",
            )
        )
        rx_ok = bool(
            has_rx and re.search(str(cue["regex"]), blob, re.IGNORECASE) is not None
        )
        if has_app and has_rx:
            return app_ok or rx_ok
        return app_ok if has_app else rx_ok
    return True


def _score_arm(
    ranked_ids: Sequence[str],
    catalogue: Mapping[str, Mapping[str, Any]],
    cues: Sequence[Mapping[str, Any]],
    constraints: QueryConstraints,
    *,
    single_item: bool,
    latency_ms: float,
    allow_color_family: bool = False,
    filter_tier: str | None = None,
) -> dict[str, Any]:
    top5 = [catalogue[cid] for cid in ranked_ids[:5]]
    top10 = [catalogue[cid] for cid in ranked_ids[:10]]
    cue_count = max(len(cues), 1)
    hits_5 = sum(any(_cue_matches(prod, cue) for prod in top5) for cue in cues)
    hits_10 = sum(any(_cue_matches(prod, cue) for prod in top10) for cue in cues)
    relevant_items_5 = sum(
        any(_cue_matches(prod, cue) for cue in cues) for prod in top5
    )

    violation_count = 0
    violated_examples: list[dict[str, Any]] = []
    unchecked_fields: set[str] = set()
    for prod in top10:
        audit = evaluate_product_constraints(
            prod,
            constraints,
            check_required=single_item,
            allow_color_family=allow_color_family,
        )
        unchecked_fields.update(audit.unchecked)
        if audit.violations:
            violation_count += 1
            violated_examples.append(
                {
                    "canonical_id": prod["canonical_id"],
                    "violations": list(audit.violations),
                }
            )

    return {
        "available": True,
        "result_count": len(top10),
        "non_empty": bool(top10),
        "cue_hit_rate_at_5": hits_5 / cue_count,
        "cue_hit_rate_at_10": hits_10 / cue_count,
        "cues_covered_at_5": hits_5,
        "cues_covered_at_10": hits_10,
        "cues_total": len(cues),
        "relevant_items_at_5": relevant_items_5,
        "constraint_compliant": violation_count == 0,
        "constraint_violations_in_top_10": violation_count,
        "unchecked_constraints": sorted(unchecked_fields),
        "violated_examples": violated_examples[:3],
        "local_scoring_ms": round(latency_ms, 3),
        "filter_tier": filter_tier,
        "top5": [
            {
                "canonical_id": prod["canonical_id"],
                "name": prod.get("product_name"),
                "type": prod.get("product_type_name"),
                "color": prod.get("colour_group_name"),
            }
            for prod in top5
        ],
    }


def _aggregate_arms(
    case_rows: Sequence[Mapping[str, Any]], arm_names: Sequence[str]
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in arm_names:
        items = [
            row["arms"][arm]
            for row in case_rows
            if arm in row["arms"] and row["arms"][arm].get("available")
        ]
        if not items:
            continue
        latencies = sorted(float(item["local_scoring_ms"]) for item in items)
        summary[arm] = {
            "query_count": len(items),
            "non_empty_rate": sum(1 for i in items if i["non_empty"]) / len(items),
            "mean_cue_hit_rate_at_5": statistics.mean(
                i["cue_hit_rate_at_5"] for i in items
            ),
            "mean_cue_hit_rate_at_10": statistics.mean(
                i["cue_hit_rate_at_10"] for i in items
            ),
            "mean_relevant_items_at_5": statistics.mean(
                i["relevant_items_at_5"] for i in items
            ),
            "constraint_compliance_rate": sum(
                1 for i in items if i["constraint_compliant"]
            )
            / len(items),
            "total_violations_in_top_10": sum(
                int(i["constraint_violations_in_top_10"]) for i in items
            ),
            "p50_local_scoring_ms": round(statistics.median(latencies), 3),
            "p95_local_scoring_ms": round(
                latencies[math.ceil(0.95 * len(latencies)) - 1], 3
            ),
        }
    return summary


def _run_price_contract_checks(
    contract_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in contract_cases:
        constraints = extract_constraints(case["query"])
        mask = build_exclusion_mask(
            _SYNTHETIC_LISTINGS,
            constraints,
            enforce_required_types=True,
            enforce_required_colors=bool(constraints.required_colors),
        )
        admitted = [
            row
            for row, keep in zip(_SYNTHETIC_LISTINGS, mask, strict=True)
            if bool(keep)
        ]
        violations = [
            evaluate_product_constraints(row, constraints, check_required=True).violations
            for row in admitted
        ]
        ok_price = (
            constraints.price is not None
            and constraints.price.max_eur == case["expected_max_eur"]
        )
        ok_types = list(constraints.required_types) == list(
            case["expected_required_types"]
        )
        ok_logos = not case.get("expected_no_logos") or constraints.no_prominent_logos
        results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "parsed_max_eur": constraints.price.max_eur
                if constraints.price
                else None,
                "parsed_required_types": list(constraints.required_types),
                "admitted_ids": [row["canonical_id"] for row in admitted],
                "admitted_prices_eur": [row["price_eur"] for row in admitted],
                "zero_violations_on_admitted": all(not v for v in violations),
                "contract_passed": bool(
                    ok_price
                    and ok_types
                    and ok_logos
                    and admitted
                    and all(not v for v in violations)
                ),
            }
        )
    return {
        "fixture_type": "synthetic_marketplace_schema_only",
        "listing_count": len(_SYNTHETIC_LISTINGS),
        "all_passed": all(item["contract_passed"] for item in results),
        "cases": results,
    }


def _build_synthetic_environment() -> tuple[Any, dict[str, dict[str, Any]], np.ndarray]:
    types = (
        "Jacket",
        "Cardigan",
        "Shirt",
        "Trousers",
        "T-shirt",
        "Hoodie",
        "Belt",
        "Blazer",
        "Sneakers",
        "Outdoor Waistcoat",
        "Sweater",
        "Boots",
    )
    colors = (
        "Beige",
        "Dark Green",
        "Light Grey",
        "Yellowish Brown",
        "Dark Blue",
        "White",
        "Light Pink",
        "Black",
    )
    catalogue: dict[str, dict[str, Any]] = {}
    canonical_ids: list[str] = []
    for idx in range(48):
        cid = f"hm:900000{idx:04d}"
        canonical_ids.append(cid)
        kind = types[idx % len(types)]
        color = colors[idx % len(colors)]
        extra = {
            "Trousers": "Corduroy chino jeans straight trousers",
            "T-shirt": "Striped long sleeve cotton jersey t-shirt",
            "Hoodie": "Plain zip cotton sweatshirt hoodie",
            "Jacket": "Harrington zip canvas denim padded jacket",
            "Shirt": "Oxford plaid flannel linen cotton shirt",
            "Cardigan": "Chunky knit wool cardigan",
            "Belt": "Narrow dark brown leather belt",
            "Blazer": "Tailored suit blazer jacket",
            "Sneakers": "Minimalist low leather canvas sneakers",
            "Outdoor Waistcoat": "Quilted padded sleeveless vest",
            "Sweater": "Crewneck merino sweater",
            "Boots": "Suede desert lace-up leather boots",
        }[kind]
        catalogue[cid] = {
            "canonical_id": cid,
            "article_id": cid.removeprefix("hm:"),
            "product_name": f"Synthetic {color} {kind}",
            "product_type_name": kind,
            "product_group_name": "Garment Upper body",
            "colour_group_name": color,
            "perceived_colour_master_name": "Brown"
            if color == "Yellowish Brown"
            else color,
            "graphical_appearance_name": "Stripe"
            if kind == "T-shirt"
            else ("Check" if kind == "Shirt" else "Solid"),
            "detail_description": extra,
        }
    encoder = DeterministicFakeEncoder()
    text_mat = np.asarray(
        encoder.encode_product_texts(
            [catalogue[cid]["detail_description"] for cid in canonical_ids]
        ),
        dtype=np.float32,
    )
    img_mat = text_mat.copy()

    class _FakeMatrices:
        def __init__(self) -> None:
            self.canonical_ids = tuple(canonical_ids)
            self.text = text_mat
            self.image = img_mat
            self.generation_signature = "synthetic-fake-v1"

    fake_vec = np.asarray(
        encoder.encode_queries(["synthetic fashion query"])[0], dtype=np.float32
    )
    return _FakeMatrices(), catalogue, fake_vec


def run_evaluation(*, cases_path: Path, output_path: Path, fake: bool) -> dict[str, Any]:
    spec = json.loads(cases_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = spec["cases"]

    if fake:
        matrices, catalogue, fake_vec = _build_synthetic_environment()
        ranker = None
    else:
        job = demo.load_embedding_job_config(demo.JOB)
        matrices = demo.official_products(job)
        catalogue = demo.catalog()
        ranker = AttributeRanker(matrices, catalogue)
        fake_vec = np.zeros(1, dtype=np.float32)

    admitted_rows = [catalogue[cid] for cid in matrices.canonical_ids]

    t0 = time.perf_counter()
    bm25 = BM25Index.from_products(matrices.canonical_ids, catalogue)
    bm25_build_ms = (time.perf_counter() - t0) * 1000.0

    vector_cache: dict[Path, NDArray[np.float32]] = {}

    def _load_vec(rel_path: str, index: int) -> NDArray[np.float32]:
        if fake:
            return fake_vec
        resolved = ROOT / rel_path
        if resolved not in vector_cache:
            vector_cache[resolved] = np.load(resolved, allow_pickle=False).astype(
                np.float32, copy=False
            )
        return vector_cache[resolved][index]

    case_reports: list[dict[str, Any]] = []
    for case in cases:
        query = case["query"]
        cues = case["expected_cues"]
        single_item = bool(case["single_item"])
        constraints = extract_constraints(query)
        exclusion_mask, filter_tier = build_tiered_eligibility_mask(
            admitted_rows,
            constraints,
            enforce_required_types=single_item and bool(constraints.required_types),
            enforce_required_colors=single_item and bool(constraints.required_colors),
            enforce_required_materials=single_item
            and bool(constraints.required_materials),
        )
        allow_family = filter_tier in {"color_family_relaxed", "color_family_only"}
        hard_exclusions_only = build_exclusion_mask(
            admitted_rows,
            constraints,
            enforce_required_types=False,
            enforce_required_colors=False,
        )

        arms: dict[str, Any] = {}

        # 1. Lexical BM25 (raw + filtered)
        t_start = time.perf_counter()
        bm25_raw_hits = bm25.search(query, limit=demo.LIMIT)
        bm25_ms = (time.perf_counter() - t_start) * 1000.0
        arms["lexical_bm25"] = _score_arm(
            [h.canonical_id for h in bm25_raw_hits],
            catalogue,
            cues,
            constraints,
            single_item=single_item,
            latency_ms=bm25_ms,
        )

        t_start = time.perf_counter()
        bm25_flt_hits = bm25.search(query, limit=demo.LIMIT, eligibility=exclusion_mask)
        bm25_flt_ms = (time.perf_counter() - t_start) * 1000.0
        arms["lexical_bm25_filtered"] = _score_arm(
            [h.canonical_id for h in bm25_flt_hits],
            catalogue,
            cues,
            constraints,
            single_item=single_item,
            latency_ms=bm25_flt_ms,
            allow_color_family=allow_family,
            filter_tier=filter_tier,
        )

        # 2. Semantic direct (raw query vector)
        raw_spec = case["artifacts"].get("raw_vector")
        if raw_spec is not None:
            raw_vec = _load_vec(raw_spec["vectors_path"], int(raw_spec["index"]))
            t_start = time.perf_counter()
            direct_ids = _rank_direct_constrained(matrices, raw_vec, eligibility=None)
            direct_ms = (time.perf_counter() - t_start) * 1000.0
            arms["semantic_direct"] = _score_arm(
                direct_ids,
                catalogue,
                cues,
                constraints,
                single_item=single_item,
                latency_ms=direct_ms,
            )
        else:
            arms["semantic_direct"] = {
                "available": False,
                "reason": "no_precomputed_raw_query_vector",
            }

        # 3. Semantic expanded (or direct-constrained for single-item baseline)
        exp_spec = case["artifacts"].get("expanded")
        if exp_spec is not None and exp_spec["kind"] == "plan_branches":
            plan = _load_plan(exp_spec)
            indices = [int(i) for i in exp_spec["branch_indices"]]
            branch_vecs = np.stack(
                [_load_vec(exp_spec["vectors_path"], idx) for idx in indices], axis=0
            )
            t_start = time.perf_counter()
            exp_ids = _rank_branches_constrained(
                matrices,
                catalogue,
                plan["searches"],
                branch_vecs,
                exclusion_mask,
                ranker=ranker,
                query=query,
            )
            exp_ms = (time.perf_counter() - t_start) * 1000.0
            arms["semantic_expanded"] = _score_arm(
                exp_ids,
                catalogue,
                cues,
                constraints,
                single_item=single_item,
                latency_ms=exp_ms,
                allow_color_family=allow_family,
                filter_tier=filter_tier,
            )
            arms["semantic_expanded"]["mode"] = "plan_branches"
        elif exp_spec is not None and exp_spec["kind"] == "single_vector":
            exp_vec = _load_vec(exp_spec["vectors_path"], int(exp_spec["index"]))
            t_start = time.perf_counter()
            exp_ids = _rank_direct_constrained(
                matrices, exp_vec, eligibility=hard_exclusions_only
            )
            exp_ms = (time.perf_counter() - t_start) * 1000.0
            arms["semantic_expanded"] = _score_arm(
                exp_ids,
                catalogue,
                cues,
                constraints,
                single_item=single_item,
                latency_ms=exp_ms,
            )
            arms["semantic_expanded"]["mode"] = "single_vector_r13"
        elif raw_spec is not None:
            raw_vec = _load_vec(raw_spec["vectors_path"], int(raw_spec["index"]))
            t_start = time.perf_counter()
            constrained_ids = _rank_direct_constrained(
                matrices, raw_vec, eligibility=exclusion_mask
            )
            exp_ms = (time.perf_counter() - t_start) * 1000.0
            arms["semantic_expanded"] = _score_arm(
                constrained_ids,
                catalogue,
                cues,
                constraints,
                single_item=single_item,
                latency_ms=exp_ms,
                allow_color_family=allow_family,
                filter_tier=filter_tier,
            )
            arms["semantic_expanded"]["mode"] = "direct_item_with_constraints"
        else:
            arms["semantic_expanded"] = {
                "available": False,
                "reason": "no_expanded_artifact",
            }

        case_reports.append(
            {
                "id": case["id"],
                "slice": case["slice"],
                "language": case["language"],
                "single_item": single_item,
                "query": query,
                "explicit_constraints_note": case["explicit_constraints_note"],
                "extracted_constraints": {
                    "required_types": list(constraints.required_types),
                    "required_colors": list(constraints.required_colors),
                    "required_materials": list(constraints.required_materials),
                    "excluded_types": list(constraints.excluded_types),
                    "excluded_terms": list(constraints.excluded_terms),
                    "no_prominent_logos": constraints.no_prominent_logos,
                },
                "arms": arms,
            }
        )

    arm_names = (
        "lexical_bm25",
        "lexical_bm25_filtered",
        "semantic_direct",
        "semantic_expanded",
    )
    matched_3way = [
        row
        for row in case_reports
        if row["arms"]["semantic_direct"].get("available")
        and row["arms"]["semantic_expanded"].get("available")
        and row["arms"]["semantic_expanded"].get("mode") != "direct_item_with_constraints"
    ]
    by_slice: dict[str, Any] = {}
    for slice_name in (
        "cultural_reference",
        "aesthetic",
        "attribute_direct",
        "explicit_filter",
    ):
        subset = [row for row in case_reports if row["slice"] == slice_name]
        by_slice[slice_name] = _aggregate_arms(subset, arm_names)

    price_contract = _run_price_contract_checks(
        spec.get("synthetic_price_contract_cases", ())
    )

    report = {
        "schema_version": "1",
        "artifact_kind": "vinted_m1_three_way_comparison",
        "generated_utc": datetime.now(UTC).isoformat(),
        "simulation": fake,
        "catalogue_size": len(matrices.canonical_ids),
        "catalogue_generation": matrices.generation_signature,
        "bm25_index_build_ms": round(bm25_build_ms, 3),
        "historical_end_to_end_latency_reference": {
            "source": "docs/audit/portfolio-eval.md (2026-11-30, Apple Silicon MPS)",
            "direct_qwen_subprocess_p50_seconds": 3.46,
            "style_qwen_subprocess_saved_plan_p50_seconds": 3.64,
            "terra_low_planner_p50_seconds": 4.27,
        },
        "summary_all_cases": _aggregate_arms(case_reports, arm_names),
        "summary_matched_3way_cohort": {
            "query_ids": [row["id"] for row in matched_3way],
            "metrics": _aggregate_arms(matched_3way, arm_names),
        },
        "summary_by_slice": by_slice,
        "price_contract_verification": price_contract,
        "cases": case_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    report = run_evaluation(
        cases_path=args.cases, output_path=args.output, fake=args.fake
    )
    print(f"Wrote {args.output}")
    print(
        json.dumps(
            {
                "catalogue_size": report["catalogue_size"],
                "matched_3way": report["summary_matched_3way_cohort"]["metrics"],
                "price_contract_passed": report["price_contract_verification"][
                    "all_passed"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
