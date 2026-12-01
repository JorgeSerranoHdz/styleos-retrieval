"""Run the R16 Terra memory comparator using the approved Bonsai plan contract."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import serve_retrieval as demo
from run_hosted_stylist import digest, freeze, model_lock, read
from run_query_expansion import write_json
from run_reference_fidelity import EVIDENCE, QUERIES, rank
from run_transfer_comparison import Plan

from styleos.retrieval.hosted_reference import request_payload
from styleos.retrieval.hosted_stylist import StylistLedger, reservation


@dataclass(frozen=True)
class Budget:
    model: str = "gpt-6.1-terra"
    reasoning_effort: str = "low"
    max_calls: int = 6
    max_searches: int = 0
    max_total_usd: float = 0.15
    max_input_bytes: int = 16000
    max_output_tokens: int = 1500
    timeout_seconds: int = 90
    input_usd_per_million: float = 1.0
    output_usd_per_million: float = 5.0
    search_usd_per_call: float = 0.0


def simulate(payload, _key, _timeout):
    with demo.planner(None, True, {}) as generate:
        raw = generate(payload["input"])
    return {
        "status": "completed",
        "model": payload["model"],
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": raw}]}
        ],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "plan", "rank", "replay"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--approved-usd", type=float)
    args = cli.parse_args()
    budget = Budget()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows, evidence = read(QUERIES), read(EVIDENCE)
    prompt = demo.PROMPT.read_text().removesuffix("\n")
    schema = {"type": "json_object", "schema": Plan.model_json_schema()}
    requests = {
        r["id"]: request_payload(budget, r["query"], prompt, schema) for r in rows
    }
    reserved = sum(reservation(budget, p) for p in requests.values())
    if len(requests) != budget.max_calls or reserved > budget.max_total_usd:
        raise ValueError("trial exceeds budget")
    with model_lock():
        freeze(
            output,
            {
                "fake": args.fake,
                "budget": asdict(budget),
                "requests": requests,
                "reserved_usd": reserved,
                "demo": demo.protocol(),
                "inputs": {
                    p.name: digest(p)
                    for p in [
                        QUERIES,
                        EVIDENCE,
                        Path(__file__),
                        Path(__file__).with_name("run_reference_fidelity.py"),
                    ]
                },
            },
        )
        if args.stage == "prepare":
            print(f"{len(requests)} requests; USD {reserved:.5f} reserved")
            return
        if args.stage in {"rank", "replay"}:
            rank(output, rows, evidence, args.fake, args.stage == "replay")
            return
        if not args.fake and args.approved_usd != budget.max_total_usd:
            raise ValueError("specify the approved USD 0.15 ceiling")
        vocab = {p["product_type_name"] for p in demo.catalog().values()}
        ledger = StylistLedger(
            output, budget, transport=simulate if args.fake else None
        )
        plans = []
        for key, payload in requests.items():
            audit = ledger.call(key, payload)
            if audit.get("error") or audit.get("model") != budget.model:
                raise ValueError(
                    f"{key}: incomplete or wrong model; inspect the ledger"
                )
            plans.append(
                {"id": key, "plan": demo.validate_plan(audit["final_text"], vocab)}
            )
            write_json(output / "baseline.json", plans)
            print(key, "validated", flush=True)


if __name__ == "__main__":
    main()
