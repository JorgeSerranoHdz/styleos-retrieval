"""Compare three hosted planners without running retrieval."""

import argparse
import hashlib
import json
import secrets
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

from run_hosted_stylist import digest, freeze, read
from run_query_expansion import write_json
from run_transfer_comparison import CATALOG, validate_plan

from styleos.retrieval.hosted_stylist import (
    StylistLedger,
    payload_for,
    reservation,
    validate_decision,
)

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs/audit"
INPUTS = [
    AUDIT / "plan-quality-r17.md",
    ROOT / "configs/evaluation/studies/plan-quality-r17-queries.json",
    ROOT / "configs/evaluation/studies/plan-quality-r17-rubric.json",
]
BASE = ROOT / "data/derived/evaluation/plan-quality-r17"
PROMPT = """Turn the menswear request into a structured search plan.
For an actionable request return 4–6 distinct searches, each for one garment,
shoe or accessory. Use 1–2 applicable catalogue types from the schema per
search. Use 12–240 characters per search and 20–1000 for the interpretation.
Put the visible distinguishing features in the individual search descriptions.
Preserve the named person, appearance, period and constraints. Distinguish
observed attire from a practical adaptation. Prefer strongly characteristic
details. Avoid unrelated filler and unsupported specific historical claims.
The descriptions go directly to an item search: describe the product, with
positive attributes, without comparisons to unrelated garments.
If the reference cannot be resolved and it materially affects the result,
ask one short, helpful question in the user's language. Do not invent a style.
No tools or external references are supplied. Return an empty citations list."""
LABELS = ("X", "Y", "Z")


@dataclass(frozen=True)
class Budget:
    model: str
    input_usd_per_million: float
    output_usd_per_million: float
    max_calls: int = 8
    max_searches: int = 0
    max_total_usd: float = 0.45
    reasoning_effort: str = "low"
    max_input_bytes: int = 16000
    max_output_tokens: int = 1500
    timeout_seconds: int = 60
    search_usd_per_call: float = 0.0


BUDGETS = {
    "Luna": Budget("gpt-6-luna", 0.10, 0.50),
    "Terra": Budget("gpt-6.1-terra", 1, 5),
    "Sol": Budget("gpt-6.2-sol", 2, 10),
}


def simulate(payload, _key, _timeout):
    decision = {
        "kind": "clarify",
        "question": "¿Puedes compartir una referencia de ese estilo?",
    }
    return {
        "status": "completed",
        "model": payload["model"],
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": json.dumps({"decision": decision})}
                ],
            }
        ],
        "usage": {"input_tokens": 1000, "output_tokens": 50},
    }


def prepare(directory, fake):
    rows = read(INPUTS[1])
    rubric = read(INPUTS[2])
    if len(rows) != 8 or set(rubric) != {row["id"] for row in rows}:
        raise ValueError("different benchmark cases")
    with CATALOG.open() as catalog:
        vocab = sorted({json.loads(line)["product_type_name"] for line in catalog})
    requests = {
        name: {
            row["id"]: payload_for(config, row["query"], PROMPT, vocab, web=False)
            for row in rows
        }
        for name, config in BUDGETS.items()
    }
    reserved = sum(
        reservation(BUDGETS[name], payload)
        for name, batch in requests.items()
        for payload in batch.values()
    )
    if reserved > 0.45:
        raise ValueError("benchmark budget exceeded")
    manifest = {
        "fake": fake,
        "vocabulary": vocab,
        "requests": requests,
        "reserved_usd": reserved,
        "inputs": {
            str(path.relative_to(ROOT)): digest(path)
            for path in [
                *INPUTS,
                Path(__file__),
                ROOT / "src/styleos/retrieval/hosted_stylist.py",
                ROOT / "src/styleos/retrieval/hosted_reference.py",
                ROOT / "scripts/run_transfer_comparison.py",
            ]
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    freeze(directory, manifest)
    return rows, rubric, manifest


def live(directory, manifest):
    for name, config in BUDGETS.items():
        folder = directory / name
        folder.mkdir(exist_ok=True)
        ledger = StylistLedger(
            folder, config, transport=simulate if manifest["fake"] else None
        )
        for case, payload in manifest["requests"][name].items():
            result = ledger.call(case, payload)
            print(name, case, result.get("error", result.get("status")), flush=True)
            if result.get("error") in {"reservation_exceeded", "tool_limit_exceeded"}:
                raise ValueError("provider response exceeded the registered budget")


def mask(directory, rows, rubric, manifest):
    ledgers = {name: read(directory / name / "api-ledger.json") for name in BUDGETS}
    cases = [row["id"] for row in rows]
    for name, records in ledgers.items():
        if sorted(records) != sorted(cases):
            raise ValueError(f"{name} batch is incomplete")
    key_file = directory / "review-key.json"
    if key_file.exists():
        assignments = read(key_file)
    else:
        orders = list(permutations(BUDGETS)) * 2
        secrets.SystemRandom().shuffle(orders)
        assignments = {
            case: dict(zip(LABELS, order, strict=True))
            for case, order in zip(cases, orders[: len(cases)], strict=True)
        }
        write_json(key_file, assignments)
    review = {}
    for row in rows:
        case = row["id"]
        anonymous = {}
        for label, name in assignments[case].items():
            payload = manifest["requests"][name][case]
            record = ledgers[name][case]
            expected = hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest()
            if record["request_sha256"] != expected:
                raise ValueError("request differs from manifest")
            response = record.get("response", {})
            try:
                if response.get("model") != BUDGETS[name].model or "error" in response:
                    raise ValueError("unsuccessful response")
                decision = validate_decision(
                    response,
                    lambda raw: validate_plan(raw, set(manifest["vocabulary"])),
                )
                anonymous[label] = {
                    key: decision[key]
                    for key in ("plan", "question")
                    if key in decision
                }
            except (TypeError, KeyError, ValueError):
                anonymous[label] = {"invalid": True}
        review[case] = {**row, "rubric": rubric[case], "answers": anonymous}
    result = {
        "fake": manifest["fake"],
        "assignment_sha256": digest(key_file),
        "cases": review,
    }
    path = directory / "review.json"
    if path.exists() and read(path) != result:
        raise ValueError("previous masked review differs")
    write_json(path, result)
    print(len(review), "masked cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "live", "mask"))
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    directory = BASE / ("fake" if args.fake else "official")
    rows, rubric, manifest = prepare(directory, args.fake)
    if args.stage == "prepare":
        print(f"24 requests, USD {manifest['reserved_usd']:.5f} reserved")
    elif args.stage == "live":
        live(directory, manifest)
    else:
        mask(directory, rows, rubric, manifest)


if __name__ == "__main__":
    main()
