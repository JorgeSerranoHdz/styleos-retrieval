"""Milestone 1 end-to-end CLI demo: parse constraints, run BM25 vs semantic search, and emit Vinted copilot links."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import serve_retrieval as demo
from attribute_ranker import AttributeRanker
from evaluate_m1_comparison import (
    DEFAULT_CASES,
    _build_synthetic_environment,
    _load_plan,
    _rank_branches_constrained,
    _rank_direct_constrained,
)

from styleos.retrieval.constraints import (
    build_exclusion_mask,
    evaluate_product_constraints,
    extract_constraints,
)
from styleos.retrieval.lexical import BM25Index
from styleos.retrieval.vinted_bridge import build_vinted_search_specs


def run_demo_query(
    *,
    query: str | None,
    case_id: str | None,
    plan_case_id: str | None,
    limit: int,
    fake: bool,
    cases_path: Path = DEFAULT_CASES,
) -> dict[str, Any]:
    cases = {
        c["id"]: c
        for c in json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    }
    selected_id = case_id or plan_case_id
    selected = cases.get(selected_id) if selected_id else None
    if selected_id and selected is None:
        raise ValueError(f"Unknown case ID: {selected_id}")

    effective_query = query or (selected["query"] if selected else "")
    if not effective_query.strip():
        raise ValueError("Provide --query or --case")

    if fake:
        matrices, catalogue, fake_vec = _build_synthetic_environment()
        ranker = None
    else:
        job = demo.load_embedding_job_config(demo.JOB)
        matrices = demo.official_products(job)
        catalogue = demo.catalog()
        ranker = AttributeRanker(matrices, catalogue)
        fake_vec = np.zeros(1, dtype=np.float32)

    constraints = extract_constraints(effective_query)
    admitted_rows = [catalogue[cid] for cid in matrices.canonical_ids]
    enforce_pos = bool(constraints.required_types) and (
        query is not None or (selected is not None and bool(selected["single_item"]))
    )
    eligibility = build_exclusion_mask(
        admitted_rows,
        constraints,
        enforce_required_types=enforce_pos,
        enforce_required_colors=bool(constraints.required_colors) and enforce_pos,
    )

    t0 = time.perf_counter()
    bm25 = BM25Index.from_products(matrices.canonical_ids, catalogue)
    bm25_hits = bm25.search(effective_query, limit=limit)
    bm25_filtered_hits = bm25.search(
        effective_query, limit=limit, eligibility=eligibility
    )
    bm25_ms = (time.perf_counter() - t0) * 1000.0

    plan: dict[str, Any] | None = None
    semantic_ids: list[str] = []
    semantic_ms: float | None = None
    semantic_mode = "lexical_only"

    if selected is not None:
        exp_spec = selected["artifacts"].get("expanded")
        raw_spec = selected["artifacts"].get("raw_vector")
        if exp_spec is not None and exp_spec["kind"] == "plan_branches":
            plan = _load_plan(exp_spec)
            vecs = (
                np.stack([fake_vec] * len(exp_spec["branch_indices"]), axis=0)
                if fake
                else np.load(
                    ROOT / exp_spec["vectors_path"], allow_pickle=False
                ).astype(np.float32, copy=False)[exp_spec["branch_indices"]]
            )
            t1 = time.perf_counter()
            semantic_ids = _rank_branches_constrained(
                matrices,
                catalogue,
                plan["searches"],
                vecs,
                eligibility,
                ranker=ranker,
                query=effective_query,
                branch_limit=max(3, limit) if enforce_pos else 3,
            )[:limit]
            semantic_ms = (time.perf_counter() - t1) * 1000.0
            semantic_mode = "expanded_plan_branches"
        elif exp_spec is not None and exp_spec["kind"] == "single_vector":
            vec = (
                fake_vec
                if fake
                else np.load(
                    ROOT / exp_spec["vectors_path"], allow_pickle=False
                ).astype(np.float32, copy=False)[int(exp_spec["index"])]
            )
            t1 = time.perf_counter()
            semantic_ids = _rank_direct_constrained(
                matrices, vec, eligibility=eligibility
            )[:limit]
            semantic_ms = (time.perf_counter() - t1) * 1000.0
            semantic_mode = "expanded_single_vector"
        elif raw_spec is not None:
            vec = (
                fake_vec
                if fake
                else np.load(
                    ROOT / raw_spec["vectors_path"], allow_pickle=False
                ).astype(np.float32, copy=False)[int(raw_spec["index"])]
            )
            t1 = time.perf_counter()
            semantic_ids = _rank_direct_constrained(
                matrices, vec, eligibility=eligibility
            )[:limit]
            semantic_ms = (time.perf_counter() - t1) * 1000.0
            semantic_mode = "semantic_direct_constrained"

    def _format_item(cid: str) -> dict[str, Any]:
        row = catalogue[cid]
        audit = evaluate_product_constraints(
            row, constraints, check_required=enforce_pos
        )
        return {
            "canonical_id": cid,
            "name": row.get("product_name"),
            "type": row.get("product_type_name"),
            "color": row.get("colour_group_name"),
            "description": (row.get("detail_description") or "")[:120],
            "violations": list(audit.violations),
            "unchecked": list(audit.unchecked),
        }

    vinted_specs = build_vinted_search_specs(effective_query, constraints, plan)
    return {
        "query": effective_query,
        "simulation": fake,
        "catalogue_size": len(matrices.canonical_ids),
        "constraints": {
            "price_max_eur": constraints.price.max_eur
            if constraints.price
            else None,
            "price_min_eur": constraints.price.min_eur
            if constraints.price
            else None,
            "required_types": list(constraints.required_types),
            "required_colors": list(constraints.required_colors),
            "excluded_types": list(constraints.excluded_types),
            "excluded_terms": list(constraints.excluded_terms),
            "no_prominent_logos": constraints.no_prominent_logos,
            "price_field_status": "unchecked_in_hm_catalogue_no_price_column",
        },
        "plan": plan,
        "lexical_bm25_raw": [_format_item(h.canonical_id) for h in bm25_hits],
        "lexical_bm25_filtered": [
            _format_item(h.canonical_id) for h in bm25_filtered_hits
        ],
        "lexical_ms": round(bm25_ms, 3),
        "semantic_mode": semantic_mode,
        "semantic_results": [_format_item(cid) for cid in semantic_ids],
        "semantic_ms": round(semantic_ms, 3) if semantic_ms is not None else None,
        "vinted_copilot_specs": [
            {
                "label": s.label,
                "search_text": s.search_text,
                "price_to_eur": s.price_to_eur,
                "excluded_notes": list(s.excluded_notes),
                "vinted_url": s.vinted_url,
            }
            for s in vinted_specs
        ],
    }


def _print_human(payload: Mapping[str, Any]) -> None:
    print(f"=== StyleOS × Vinted Hito 1 · Demo ({payload['catalogue_size']} artículos) ===")
    print(f"Consulta: {payload['query']}")
    c = payload["constraints"]
    print(
        f"Restricciones -> max_eur={c['price_max_eur']} | tipos={c['required_types']} | "
        f"colores={c['required_colors']} | excluir_tipos={c['excluded_types']} | "
        f"excluir_términos={c['excluded_terms']}"
    )
    if c["price_max_eur"] is not None or c["price_min_eur"] is not None:
        print(
            "Aviso catálogo: H&M no incluye columna de precio; el filtro de precio "
            "queda marcado como unchecked en H&M y se propaga al puente Vinted (price_to)."
        )
    if payload["plan"]:
        print(f"\nPlan de expansión: {payload['plan'].get('interpretation')}")
        for idx, branch in enumerate(payload["plan"].get("searches", ()), start=1):
            print(f"  Rama {idx} {branch['types']}: {branch['description']}")

    print(f"\n--- Búsqueda léxica BM25 (sin filtros, {payload['lexical_ms']} ms) ---")
    if not payload["lexical_bm25_raw"]:
        print("  (0 coincidencias léxicas)")
    for i, item in enumerate(payload["lexical_bm25_raw"], start=1):
        print(
            f"  {i}. [{item['canonical_id']}] {item['name']} · {item['type']} · {item['color']}"
        )

    print(f"\n--- Búsqueda semántica ({payload['semantic_mode']}, {payload['semantic_ms']} ms) ---")
    if not payload["semantic_results"]:
        print("  (sin resultados semánticos; pasa --case o --plan-case)")
    for i, item in enumerate(payload["semantic_results"], start=1):
        print(
            f"  {i}. [{item['canonical_id']}] {item['name']} · {item['type']} · {item['color']} "
            f"| unchecked={item['unchecked']} | violations={item['violations']}"
        )

    print("\n--- Puente Vinted (copiloto offline, sin scraping) ---")
    for spec in payload["vinted_copilot_specs"]:
        print(f"  - {spec['label']}: {spec['vinted_url']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Natural-language query text")
    parser.add_argument("--case", help="Frozen case ID from vinted-m1-eval-cases.json")
    parser.add_argument(
        "--plan-case",
        help="Reuse precomputed plan/vectors from a frozen case while applying constraints from --query",
    )
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    payload = run_demo_query(
        query=args.query,
        case_id=args.case,
        plan_case_id=args.plan_case,
        limit=args.limit,
        fake=args.fake,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_human(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
