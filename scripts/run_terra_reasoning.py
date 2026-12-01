"""Run a masked, plan-only comparison of two Terra reasoning settings."""

import argparse
import hashlib
import json
import secrets
from dataclasses import replace
from pathlib import Path

from run_plan_quality import (
    AUDIT,
    BUDGETS,
    CATALOG,
    PROMPT,
    ROOT,
    digest,
    freeze,
    read,
    simulate,
    validate_plan,
    write_json,
)

from styleos.retrieval.hosted_stylist import (
    StylistLedger,
    payload_for,
    reservation,
    validate_decision,
)

BASE = ROOT / "data/derived/evaluation/terra-reasoning-r18"
DOCS = [
    AUDIT / "terra-reasoning-r18.md",
    ROOT / "configs/evaluation/studies/terra-reasoning-r18-queries.json",
    ROOT / "configs/evaluation/studies/terra-reasoning-r18-rubric.json",
]
LEVELS = {
    effort: replace(
        BUDGETS["Terra"], reasoning_effort=effort, max_calls=12, max_total_usd=0.40
    )
    for effort in ("low", "medium")
}
LABELS = ("X", "Y")


def prepare(directory, fake):
    rows, rubric = read(DOCS[1]), read(DOCS[2])
    if (
        len(rows) != 12
        or {row["id"] for row in rows} != set(rubric)
        or len(rubric) != 12
    ):
        raise ValueError("unexpected case set")
    with CATALOG.open() as file:
        vocabulary = sorted({json.loads(line)["product_type_name"] for line in file})
    requests = {
        effort: {
            row["id"]: payload_for(config, row["query"], PROMPT, vocabulary, web=False)
            for row in rows
        }
        for effort, config in LEVELS.items()
    }
    reserved = sum(
        reservation(LEVELS[effort], request)
        for effort, batch in requests.items()
        for request in batch.values()
    )
    if reserved > 0.40:
        raise ValueError("planned requests exceed the experiment ceiling")
    paths = [
        *DOCS,
        Path(__file__),
        ROOT / "scripts/run_plan_quality.py",
        ROOT / "scripts/run_transfer_comparison.py",
        ROOT / "src/styleos/retrieval/hosted_stylist.py",
        ROOT / "src/styleos/retrieval/hosted_reference.py",
    ]
    manifest = {
        "fake": fake,
        "vocabulary": vocabulary,
        "requests": requests,
        "reserved_usd": reserved,
        "inputs": {p.name: digest(p) for p in paths},
    }
    directory.mkdir(parents=True, exist_ok=True)
    freeze(directory, manifest)
    return rows, rubric, manifest


def run(directory, rows, manifest):
    ledgers = {}
    for effort, config in LEVELS.items():
        folder = directory / effort
        folder.mkdir(exist_ok=True)
        ledgers[effort] = StylistLedger(
            folder, config, transport=simulate if manifest["fake"] else None
        )
    for index, row in enumerate(rows):
        case = row["id"]
        order = list(LEVELS)
        if index % 2:
            order.reverse()
        for effort in order:
            result = ledgers[effort].call(case, manifest["requests"][effort][case])
            print(case, effort, result.get("error", result.get("status")), flush=True)
            if result.get("error") in {"reservation_exceeded", "tool_limit_exceeded"}:
                raise ValueError("provider response exceeded the experiment ceiling")


def mask(directory, rows, rubric, manifest):
    ledgers = {
        effort: read(directory / effort / "api-ledger.json") for effort in LEVELS
    }
    cases = [row["id"] for row in rows]
    if any(
        set(records) != set(cases) or any("response" not in r for r in records.values())
        for records in ledgers.values()
    ):
        raise ValueError("experiment is unfinished")
    key = directory / "review-key.json"
    if not key.exists():
        orders = [tuple(LEVELS), tuple(reversed(LEVELS))] * 6
        secrets.SystemRandom().shuffle(orders)
        write_json(
            key,
            {
                case: dict(zip(LABELS, order, strict=True))
                for case, order in zip(cases, orders, strict=True)
            },
        )
    assignments = read(key)
    review = {}
    for row in rows:
        case = row["id"]
        answers = {}
        for label, effort in assignments[case].items():
            request = manifest["requests"][effort][case]
            record = ledgers[effort][case]
            expected = hashlib.sha256(
                json.dumps(request, sort_keys=True).encode()
            ).hexdigest()
            if record["request_sha256"] != expected:
                raise ValueError("ledger payload differs from manifest")
            response = record["response"]
            try:
                if response.get("model") != LEVELS[effort].model or "error" in response:
                    raise ValueError("unsuccessful response")
                decision = validate_decision(
                    response,
                    lambda raw: validate_plan(raw, set(manifest["vocabulary"])),
                )
                answers[label] = {
                    field: decision[field]
                    for field in ("plan", "question")
                    if field in decision
                }
            except (ValueError, TypeError, KeyError):
                answers[label] = {"invalid": True}
        review[case] = {**row, "rubric": rubric[case], "answers": answers}
    path = directory / "review.json"
    masked = {
        "fake": manifest["fake"],
        "assignment_sha256": digest(key),
        "cases": review,
    }
    if path.exists() and read(path) != masked:
        raise ValueError("masked review changed")
    write_json(path, masked)
    print(len(review), "masked pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "live", "mask"))
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    directory = BASE / ("fake" if args.fake else "official")
    rows, rubric, manifest = prepare(directory, args.fake)
    if args.stage == "prepare":
        print(f"24 requests, USD {manifest['reserved_usd']:.5f} reserved")
    elif args.stage == "live":
        run(directory, rows, manifest)
    else:
        mask(directory, rows, rubric, manifest)
