"""Measure the shipped StyleOS search with frozen cases and saved Terra plans."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from run_query_expansion import write_json
from serve_styleos import (
    DEMO_CONFIG,
    StylistLedger,
    demo,
    fake_transport,
    make_search,
    search_request,
    style_request,
)

ROOT = demo.ROOT
CASES = ROOT / "configs/evaluation/studies/portfolio-eval-cases.json"
EVALUATION = ROOT / "data/derived/evaluation"
LEDGER = EVALUATION / "styleos-local-demo/official-r26/api-ledger.json"
CUTOFFS = (5, 10)


class SavedPlans:
    """Provide only previously recorded responses, without credentials or writes."""

    def __init__(self, records):
        self.records = records

    def call(self, identifier, payload):
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        record = self.records.get(identifier, {})
        response = record.get("response", {})
        if (
            record.get("request_sha256") != key
            or response.get("status") != "completed"
            or "error" in response
            or "estimated_usd" not in response
        ):
            raise ValueError("No completed saved Terra response for this request.")
        return response | {"resumed": True}


def relevant_ids(products, relevance):
    pattern = (
        re.compile(relevance["description_pattern"], re.IGNORECASE)
        if ("description_pattern" in relevance)
        else None
    )
    return {
        row["article_id"]
        for row in products
        if row["product_type_name"] in relevance["types"]
        and row["colour_group_name"] in relevance["colors"]
        and (pattern is None or pattern.search(row.get("detail_description") or ""))
    }


def retrieval_metrics(ranked, relevant):
    if not relevant or len(ranked) != len(set(ranked)):
        raise ValueError("Recall requires reference positives and unique result IDs.")
    hits = {k: len(relevant.intersection(ranked[:k])) for k in CUTOFFS}
    return {
        **{f"hits_at_{k}": count for k, count in hits.items()},
        **{f"recall_at_{k}": count / len(relevant) for k, count in hits.items()},
        "recall_ceiling_at_10": min(10, len(relevant)) / len(relevant),
        "precision_among_returned": hits[10] / len(ranked[:10]) if ranked else 0.0,
    }


def latency(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "n": len(values),
        "p50_seconds": statistics.median(ordered),
        "p95_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def summarize(rows):
    summary = {}
    for mode in ("item", "ideas"):
        group = [row for row in rows if row["mode"] == mode and "error" not in row]
        if not group:
            continue
        api_costs = [row["estimated_api_usd_per_fresh_request"] for row in group]
        result = {
            "completed": len(group),
            "with_products": sum(bool(row["ranked_ids"]) for row in group),
            "without_response_cache": latency([row["first_seconds"] for row in group]),
            "with_response_cache": latency([row["repeat_seconds"] for row in group]),
            "mean_estimated_api_usd_per_fresh_request": statistics.mean(api_costs),
            "total_estimated_api_usd_for_sample": math.fsum(api_costs),
        }
        if mode == "item":
            result["macro_retrieval"] = {
                name: statistics.mean(row["retrieval"][name] for row in group)
                for name in (
                    "recall_at_5",
                    "recall_at_10",
                    "recall_ceiling_at_10",
                    "precision_among_returned",
                )
            }
        else:
            result["historical_terra_latency"] = latency(
                [row["historical_terra_seconds"] for row in group]
            )
        summary[mode] = result
    return summary


def run(args, cases):
    job = demo.load_embedding_job_config(demo.JOB)
    matrices = demo.official_products(job)
    catalogue = demo.catalog()
    admitted = [catalogue[key] for key in matrices.canonical_ids]
    vocabulary = sorted({row["product_type_name"] for row in catalogue.values()})
    (EVALUATION / "local-retrieval-demo").mkdir(parents=True, exist_ok=True)
    os.environ.pop("OPENAI_API_KEY", None)

    rows = []
    report = {
        "status": "running",
        "simulation": args.fake,
        "started_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "catalogue_size": len(admitted),
        "catalogue_generation": matrices.generation_signature,
        "ranking": "direct/R26",
        "planner_model": DEMO_CONFIG.model,
        "planner_reasoning_effort": DEMO_CONFIG.reasoning_effort,
        "planner_rate_usd_per_million": {
            "input": DEMO_CONFIG.input_usd_per_million,
            "output": DEMO_CONFIG.output_usd_per_million,
        },
        "input_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                CASES,
                Path(__file__).resolve(),
                ROOT / "scripts/serve_styleos.py",
            )
        },
        "case_count": len(cases),
        "cases": rows,
    }
    write_json(args.output, report)

    with tempfile.TemporaryDirectory(dir=EVALUATION, prefix="portfolio-eval-") as path:
        work = Path(path)
        if args.fake:
            ledger = StylistLedger(work, DEMO_CONFIG, transport=fake_transport)
        else:
            records = (
                json.loads(args.ledger.read_text())
                if any("relevance" not in case for case in cases)
                else {}
            )
            ledger = SavedPlans(records)
        search = make_search(matrices, catalogue, ledger, work, fake=args.fake)

        for case in cases:
            row = {"id": case["id"], "query": case["query"]}
            rows.append(row)
            try:
                request = {"query": case["query"]}
                mode, query, automatic = search_request(request)
                row["mode"] = mode
                expected_mode = "item" if "relevance" in case else "ideas"
                if mode != expected_mode:
                    raise ValueError(f"Expected route {expected_mode}, got {mode}.")

                if mode == "item":
                    relevant = relevant_ids(admitted, case["relevance"])
                    if not relevant:
                        raise ValueError("No catalogue positives for this case.")
                    row["relevant_ids"] = sorted(relevant)
                    row["estimated_api_usd_per_fresh_request"] = 0.0
                else:
                    key, payload = style_request(query, vocabulary, automatic)
                    row["terra_request_sha256"] = key
                    if not args.fake:
                        ledger.call(
                            key, payload
                        )  # Check that this plan can be replayed.

                print(f"[{len(rows)}/{len(cases)}] {case['id']}", flush=True)
                start = time.perf_counter()
                result = search(*search_request(request))
                row["first_seconds"] = time.perf_counter() - start
                start = time.perf_counter()
                repeat = search(*search_request(request))
                row["repeat_seconds"] = time.perf_counter() - start
                if repeat is not result:
                    raise RuntimeError(
                        "The immediate repeat missed the response cache."
                    )

                ranked = [product["id"] for product in result["products"]]
                if len(ranked) > 10 or len(ranked) != len(set(ranked)):
                    raise ValueError(
                        "Unexpected result length or repeated article IDs."
                    )
                row["ranked_ids"] = ranked
                row["clarification"] = "question" in result
                if mode == "item":
                    row["retrieval"] = retrieval_metrics(ranked, relevant)
                else:
                    audit = ledger.call(key, payload)
                    row["estimated_api_usd_per_fresh_request"] = audit["estimated_usd"]
                    row["historical_terra_seconds"] = audit["seconds"]
                    row["terra_tokens"] = {
                        field: audit["usage"][field]
                        for field in ("input_tokens", "output_tokens")
                    }
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                row["error"] = str(error)
                print(f"{case['id']}: {error}", flush=True)
            write_json(args.output, report)

    failed = sum("error" in row for row in rows)
    report["status"] = "failed" if failed else "complete"
    report["failed_count"] = failed
    report["summary"] = summarize(rows)
    write_json(args.output, report)
    print(args.output, flush=True)
    return bool(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--case", help="Run a single frozen case by ID.")
    parser.add_argument(
        "--fake", action="store_true", help="Use simulated encoders and plans."
    )
    args = parser.parse_args()

    cases = json.loads(CASES.read_text())
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
    if not cases:
        parser.error("no matching evaluation cases")
    if args.output.exists():
        parser.error("output already exists; choose a new file")
    return run(args, cases)


if __name__ == "__main__":
    raise SystemExit(main())
