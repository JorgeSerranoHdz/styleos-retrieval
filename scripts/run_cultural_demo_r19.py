"""Run the paired R19 comparison with the frozen R18 planner contract."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import run_hosted_stylist as experiment
import serve_retrieval as demo
from run_plan_quality import (
    BUDGETS,
    PROMPT,
    ROOT,
    digest,
    freeze,
    read,
    simulate,
)
from run_query_expansion import write_json

from styleos.retrieval.hosted_stylist import (
    StylistLedger,
    payload_for,
    reservation,
    validate_decision,
)

AUDIT = ROOT / "docs/audit"
BASE = ROOT / "data/derived/evaluation/cultural-demo-r19"
QUERIES = ROOT / "configs/evaluation/studies/cultural-demo-r19-queries.json"
RUBRIC = ROOT / "configs/evaluation/studies/cultural-demo-r19-rubric.json"
CONFIG = replace(BUDGETS["Terra"], max_calls=12, max_total_usd=0.25)
R18 = ROOT / "data/derived/evaluation/terra-reasoning-r18/official"
DEMO_RUN = BASE.parent / "local-retrieval-demo"


def decision(response, vocabulary):
    if response.get("model") != CONFIG.model:
        raise ValueError("Unexpected provider model")
    return validate_decision(response, lambda raw: demo.validate_plan(raw, vocabulary))


def prepare(directory, fake):
    rows = read(QUERIES)
    if [row["id"] for row in rows] != [f"{i:02}" for i in range(1, 15)]:
        raise ValueError("Unexpected case IDs")
    if set(read(RUBRIC)) != {row["id"] for row in rows}:
        raise ValueError("Rubric does not cover the requests")
    for row in rows:
        expected_mode = "item" if int(row["id"]) >= 13 else "ideas"
        if demo.validate_request(row) != (expected_mode, row["query"]):
            raise ValueError("Unexpected request or mode")
    for path in QUERIES.parent.glob("*queries*.json"):
        if path == QUERIES:
            continue
        previous = path.read_text()
        if any(
            json.dumps(row["query"], ensure_ascii=False) in previous for row in rows
        ):
            raise ValueError(f"Reused exact request in {path.name}")

    vocabulary = sorted(
        {product["product_type_name"] for product in demo.catalog().values()}
    )
    jobs = []
    requests = {}
    for index, row in enumerate(rows):
        case = row["id"]
        if row["mode"] == "item":
            arms = ("item",)
        else:
            arms = ("B", "A") if index % 2 else ("A", "B")
            requests[case + "-B"] = payload_for(
                CONFIG, row["query"], PROMPT, vocabulary, web=False
            )
        for arm in arms:
            jobs.append({"id": case + "-" + arm, "arm": arm, "case": case})
    reserved = sum(reservation(CONFIG, request) for request in requests.values())
    if len(requests) != CONFIG.max_calls or reserved > CONFIG.max_total_usd:
        raise ValueError("Prepared requests exceed budget")

    old = read(R18 / "manifest.json")
    original = next(iter(old["requests"]["low"].values()))
    if any(
        request | {"input": original["input"]} != original
        for request in requests.values()
    ):
        raise ValueError("R18 request contract changed")
    if fake:
        records = read(R18 / "low/api-ledger.json")
        for case, field in (("t01", "plan"), ("t11", "question")):
            if field not in decision(records[case]["response"], set(vocabulary)):
                raise ValueError("R18 fixture failed the R19 adapter")

    job = demo.load_embedding_job_config(demo.JOB)
    output = job.resolve_paths(ROOT)["output_dir"]
    paths = [
        QUERIES,
        RUBRIC,
        AUDIT / "cultural-demo-r19-spec.md",
        Path(__file__),
        ROOT / "scripts/run_plan_quality.py",
        ROOT / "scripts/run_hosted_stylist.py",
        ROOT / "scripts/review_cultural_demo_r19.py",
        ROOT / "scripts/serve_retrieval.py",
        ROOT / "src/styleos/retrieval/hosted_stylist.py",
        ROOT / "src/styleos/retrieval/hosted_reference.py",
        output / "embedding-manifest.json",
    ]
    manifest = {
        "rows": rows,
        "jobs": jobs,
        "fake": fake,
        "requests": requests,
        "vocabulary": vocabulary,
        "config": asdict(CONFIG),
        "demo_contract": demo.protocol(),
        "reserved_usd": reserved,
        "inputs": {str(path.relative_to(ROOT)): digest(path) for path in paths},
    }
    directory.mkdir(parents=True, exist_ok=True)
    freeze(directory, manifest)
    return manifest


def fake_transport(payload, key, timeout):
    query = payload["input"]
    if "zolven patioflux" in query:
        response = simulate(payload, key, timeout)
        response["output"][0]["content"][0]["text"] = json.dumps(
            {
                "decision": {
                    "kind": "clarify",
                    "question": "¿En qué referente se basa ese estilo?",
                }
            }
        )
        return response
    if "threllow quayshift" in query:
        return {"status": "failed", "model": CONFIG.model}
    return experiment.fake_transport(payload, key, timeout)


def provider_result(ledger, entry, manifest):
    audit = ledger.call(entry["id"], manifest["requests"][entry["id"]])
    result = {
        "planner_seconds": audit.get("seconds"),
        "api_usd": audit.get("estimated_usd"),
        "resumed": audit.get("resumed", False),
    }
    if "error" in audit:
        return result | {"error": audit["error"], "provider_error": True}
    if audit.get("model") != CONFIG.model:
        return result | {"error": "unexpected_model", "provider_error": True}
    try:
        return result | decision(audit, set(manifest["vocabulary"]))
    except (ValueError, TypeError, KeyError):
        return result | {"error": "invalid_decision"}


def run(directory, manifest):
    fake = manifest["fake"]
    ledger = StylistLedger(
        directory, CONFIG, transport=fake_transport if fake else None
    )
    # Keep the credential in the transport object and out of local worker environments.
    os.environ.pop("OPENAI_API_KEY", None)
    rows = {row["id"]: row for row in manifest["rows"]}
    DEMO_RUN.mkdir(parents=True, exist_ok=True)
    with experiment.model_lock():
        for entry in manifest["jobs"]:
            target = directory / entry["id"]
            path = target / "result.json"
            if path.exists():
                if read(path).get("provider_error") and not fake:
                    raise RuntimeError(f"Provider failure recorded for {entry['id']}")
                continue
            row = rows[entry["case"]]
            target.mkdir(exist_ok=True)
            started = time.monotonic()
            result = {}
            try:
                if entry["arm"] == "A":
                    write_json(target / "request.json", row)
                    demo.isolated("plan", target, fake)
                    result = {
                        "plan": read(target / "plan.json"),
                        "planner_seconds": time.monotonic() - started,
                    }
                elif entry["arm"] == "B":
                    result = provider_result(ledger, entry, manifest)
                if not ({"question", "error"} & result.keys()):
                    ids, encoding, ranking = experiment.rank_isolated(
                        target, row, result.get("plan"), fake
                    )
                    if not ids:
                        raise ValueError("empty_feed")
                    result.update(
                        ids=ids, encoder_seconds=encoding, rank_seconds=ranking
                    )
                if entry["arm"] == "item":
                    # Exercise the deployed worker independently of the audit ranker.
                    write_json(target / "request.json", row)
                    demo.isolated("rank", target, fake)
                    direct = [
                        "hm:" + product["id"]
                        for product in read(target / "rank.json")["products"]
                    ]
                    if direct != result["ids"]:
                        raise ValueError("direct_route_mismatch")
                    result["direct_verified"] = True
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.TimeoutExpired,
            ) as error:
                result.pop("ids", None)
                result["error"] = type(error).__name__
            result["end_to_end_seconds"] = (
                None if result.get("resumed") else time.monotonic() - started
            )
            if "ids" in result:
                result["vectors_sha256"] = digest(target / "vectors.npy")
            write_json(path, result)
            print(
                entry["id"],
                "feed" if "ids" in result else result.get("error", "clarification"),
                flush=True,
            )
            if result.get("provider_error") and not fake:
                raise RuntimeError(
                    f"Provider failure at {entry['id']}; ledger retained"
                )


def replay(directory, manifest):
    records = read(directory / "api-ledger.json")
    for entry in manifest["jobs"]:
        target = directory / entry["id"]
        result = read(target / "result.json")
        if (
            "ids" in result
            and digest(target / "vectors.npy") != result["vectors_sha256"]
        ):
            raise ValueError(f"Saved vector hash differs for {entry['id']}")
        if entry["arm"] == "item" and not result.get("direct_verified"):
            raise ValueError(f"Direct route parity missing for {entry['id']}")
        if entry["arm"] == "B":
            payload = manifest["requests"][entry["id"]]
            expected = hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest()
            if records[entry["id"]]["request_sha256"] != expected:
                raise ValueError("Recorded payload changed")
    experiment.replay(directory, manifest)


def diagnostics(directory, manifest):
    product_catalog = demo.catalog()
    matrices = demo.official_products(demo.load_embedding_job_config(demo.JOB))
    data = {}
    for job in manifest["jobs"]:
        target = directory / job["id"]
        result = read(target / "result.json")
        if "ids" not in result or "plan" not in result:
            continue
        branches = []
        vectors = np.load(target / "vectors.npy", allow_pickle=False)
        for search, vector in zip(result["plan"]["searches"], vectors, strict=True):
            description = search["description"]
            branches.append(
                {
                    "description": description,
                    "proposed_types": search["types"],
                    "effective_types": demo.resolve_product_types(
                        description, search["types"]
                    ),
                    "effective_colors": sorted(
                        demo.explicit_color_groups(description) or ()
                    ),
                    "hits": demo.rank_branches(
                        matrices, product_catalog, [search], [vector]
                    ),
                }
            )
        data[job["id"]] = branches
    write_json(directory / "rank-diagnostics.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "replay", "diagnostics"))
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    result_dir = BASE / ("fake" if args.fake else "official")
    manifest = prepare(result_dir, args.fake)
    print(
        f"Prepared {len(manifest['requests'])} calls, USD {manifest['reserved_usd']:.5f} reserved"
    )
    if args.stage == "run":
        run(result_dir, manifest)
    elif args.stage == "replay":
        replay(result_dir, manifest)
    elif args.stage == "diagnostics":
        diagnostics(result_dir, manifest)
