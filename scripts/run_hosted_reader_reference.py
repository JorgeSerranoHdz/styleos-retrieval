"""Prepare, fake-test or explicitly execute a ten-call hosted reading reference."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from run_query_expansion import write_json

from styleos.retrieval.evidence_queries import (
    PROMPT,
    compile_queries,
    evidence_packet,
    response_schema,
)
from styleos.retrieval.hosted_reference import (
    HostedReference,
    ReferenceConfig,
    request_payload,
    reserve_usd,
)


def manifest(rows, config):
    requests = []
    for row in rows:
        if row.get("documents"):
            raise ValueError("reference uses frozen metadata-only passages")
        evidence = evidence_packet(row["passages"])
        if not evidence:
            raise ValueError("reference expects ten nonempty spent source packets")
        payload = request_payload(
            config,
            json.dumps(
                {"request": row["query"], "evidence": evidence}, ensure_ascii=False
            ),
            PROMPT,
            {"type": "json_object", "schema": response_schema(evidence)},
        )
        requests.append(
            {
                "id": row["id"],
                "payload": payload,
                "reserved_usd": reserve_usd(config, payload),
            }
        )
    maximum = sum(r["reserved_usd"] for r in requests)
    if len(requests) > config.max_calls or maximum > config.max_total_usd:
        raise ValueError("prepared study exceeds call/dollar budget")
    return {
        "requests": requests,
        "reserved_total_usd": maximum,
        "config": config.model_dump(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "fake", "live"))
    cli.add_argument("--cases", type=Path, required=True)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--prepared", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    config = ReferenceConfig.model_validate_json(args.config.read_text())
    cases = json.loads(args.cases.read_text())
    if cases.get("fake"):
        raise ValueError("synthetic sources cannot enter hosted reference")
    rows = cases["cases"]
    plan = manifest(rows, config)
    plan["lineage"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            args.cases,
            args.config,
            Path(__file__),
            Path("src/styleos/retrieval/evidence_queries.py"),
            Path("src/styleos/retrieval/hosted_reference.py"),
        )
    }
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        write_json(args.output / "prepared.json", plan)
        print(
            "prepared",
            len(rows),
            "requests; conservative token reservation USD",
            round(plan["reserved_total_usd"], 4),
        )
        return
    if not args.prepared or json.loads(args.prepared.read_text()) != plan:
        raise ValueError("prepared requests differ; review and prepare again")
    frozen = {"mode": args.mode, "plan": plan}
    path = args.output / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError("different hosted execution inputs already saved")
    write_json(path, frozen)
    results_path = args.output / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    if [r["id"] for r in results] != [r["id"] for r in rows[: len(results)]]:
        raise ValueError("different saved results prefix")
    if len(results) == len(rows):
        print("complete; no requests made")
        return

    def fake_transport(*_):
        return {
            "model": "fake-only",
            "status": "completed",
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": '{"queries": []}'}],
                }
            ],
        }

    generate = HostedReference(
        args.output, config, transport=fake_transport if args.mode == "fake" else None
    )
    for row in rows[len(results) :]:
        start = time.monotonic()
        result = {"id": row["id"], "expected": row["expected"]}
        try:
            compiled = compile_queries(row["query"], row["passages"], generate)
            result.update(compiled, accepted=bool(compiled["queries"]))
        except (ValueError, TypeError, KeyError) as exc:
            result.update(accepted=False, error=str(exc))
        finally:
            result["seconds"] = time.monotonic() - start
            results.append(result)
            write_json(results_path, results)
        print(row["id"], result.get("accepted", False), flush=True)


if __name__ == "__main__":
    main()
