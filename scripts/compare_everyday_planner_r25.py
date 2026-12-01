"""Compare the deployed planner with context adaptation instructions."""

import argparse
import os
import random
from dataclasses import replace

from audit_everyday_layers_r25 import OUT
from run_cultural_demo_r19 import (
    CONFIG,
    StylistLedger,
    demo,
    fake_transport,
    freeze,
    payload_for,
    provider_result,
    read,
    reservation,
)
from run_query_expansion import write_json
from serve_styleos import STYLE_PROMPT

CASES = demo.ROOT / "configs/evaluation/studies/everyday-layers-r25-planner.json"
CANDIDATE = (
    STYLE_PROMPT
    + """
When a request combines an aesthetic, reference or cultural setting with an
occasion, carry at least one visible, characteristic garment or silhouette
from that aesthetic into the first searches. Adapt how it is worn, its
formality or its fabric to fit the occasion. Read exclusions narrowly:
discard the excluded clothing, then consider which distinctive details can
still work. Use the stated local or workplace context when judging formality.
Honor explicit dress codes. When the user asks for a simple look without a
specific aesthetic, offer suitable, combinable clothes.
"""
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    directory = OUT / ("planner-fake" if args.fake else "planner")
    directory.mkdir(parents=True, exist_ok=True)
    rows = read(CASES)
    config = replace(CONFIG, max_calls=16, max_total_usd=0.25)
    vocab = sorted({p["product_type_name"] for p in demo.catalog().values()})
    rng = random.Random(25)
    requests = {}
    assignments = {}
    execution = []
    for i, row in enumerate(rows):
        case = row["id"]
        order = list("AB")
        rng.shuffle(order)
        assignments[case] = dict(zip("XY", order, strict=True))
        for side, prompt in zip("AB", (STYLE_PROMPT, CANDIDATE), strict=True):
            requests[f"{case}-{side}"] = payload_for(
                config, row["query"], prompt, vocab, web=False
            )
        execution.extend(f"{case}-{side}" for side in ("AB" if i % 2 == 0 else "BA"))
    reserved = sum(reservation(config, value) for value in requests.values())
    if len(execution) != 16 or reserved > config.max_total_usd:
        raise ValueError("Planner pilot exceeded its call or cost limit")
    manifest = {
        "rows": rows,
        "vocabulary": vocab,
        "requests": requests,
        "execution": execution,
        "reserved_usd": reserved,
        "fake": args.fake,
    }
    freeze(directory, manifest)
    path = directory / "results.json"
    saved = read(path) if path.exists() else {}
    pending = [key for key in execution if key not in saved]
    if args.replay and pending:
        raise ValueError("Complete the stored pilot before replaying")
    if pending:
        ledger = StylistLedger(
            directory, config, transport=fake_transport if args.fake else None
        )
        os.environ.pop("OPENAI_API_KEY", None)
        print(f"{len(pending)} pending; USD {reserved:.5f} reserved", flush=True)
        for key in pending:
            result = provider_result(ledger, {"id": key}, manifest)
            saved[key] = result
            write_json(path, saved)
            if result.get("provider_error"):
                raise RuntimeError(f"Provider did not complete {key}")
    blind = []
    for row in rows:
        case = row["id"]
        alternatives = {}
        for label, side in assignments[case].items():
            result = saved[f"{case}-{side}"]
            alternatives[label] = result.get("plan") or {
                "outcome": result.get("question") or result.get("error")
            }
        blind.append(row | {"plans": alternatives})
    write_json(directory / "blind.json", blind)
    write_json(directory / "assignment.json", assignments)
    print(directory / "blind.json")


if __name__ == "__main__":
    main()
