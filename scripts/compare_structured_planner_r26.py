"""Compare the released Terra plan with an explicit intent contract."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict, replace
from random import Random

from run_cultural_demo_r19 import (
    CONFIG,
    StylistLedger,
    decision,
    demo,
    fake_transport,
    freeze,
    payload_for,
    read,
    reservation,
)
from run_query_expansion import write_json
from serve_styleos import STYLE_PROMPT

from styleos.retrieval.hosted_stylist import object_schema

SPEC = demo.ROOT / "configs/evaluation/studies/everyday-adjustments-r26.json"
BASE = demo.ROOT / "data/derived/evaluation/everyday-adjustments-r26"
FIELDS = ("aesthetic", "occasion", "explicit_requirements")
ADDENDUM = """
For a plan decision complete intent first, in the request language.
aesthetic: the style the person wants to convey, with one or two concrete
wearable markers. It can come from a named reference or an explicit cultural
setting. Leave it empty when the request supplies no distinct aesthetic.
occasion: how this context changes formality, comfort or practicality.
explicit_requirements: dress codes, exclusions or required features only,
stated by the user. Leave empty when none are stated.
Use occasion to adapt the aesthetic. Include a concrete marker near the top
when it fits the occasion and requirements. Honor explicit requirements first.
Descriptions still use English catalogue language.
"""


def request(config, query, vocab, structured):
    payload = payload_for(config, query, STYLE_PROMPT, vocab, web=False)
    if structured:
        payload["instructions"] += ADDENDUM
        schema = payload["text"]["format"]["schema"]
        arms = schema["properties"]["decision"]["anyOf"]
        plan = arms[0]["properties"]
        intent = object_schema(**{name: {"type": "string"} for name in FIELDS})
        arms[0] = object_schema(
            kind=plan["kind"],
            intent=intent,
            plan=plan["plan"],
            citations=plan["citations"],
        )
        if len(json.dumps(payload).encode()) > config.max_input_bytes:
            raise ValueError("Structured prompt exceeded input byte limit")
    return payload


def simulated(payload, key, timeout):
    response = fake_transport(payload, key, timeout)
    if payload["instructions"].endswith(ADDENDUM):
        part = response["output"][0]["content"][0]
        envelope = json.loads(part["text"])
        if envelope["decision"]["kind"] == "plan":
            envelope["decision"]["intent"] = {
                name: "Synthetic fixture" for name in FIELDS
            }
            part["text"] = json.dumps(envelope)
    return response


def normalize(audit, vocab, structured):
    result = {"seconds": audit.get("seconds"), "usd": audit.get("estimated_usd")}
    if "error" in audit:
        return result | {"error": audit["error"]}
    try:
        intent = {}
        if structured:
            envelope = json.loads(audit["final_text"])
            if envelope["decision"]["kind"] == "plan":
                intent = envelope["decision"].pop("intent")
                if set(intent) != set(FIELDS) or any(
                    not isinstance(value, str) or len(value) > 500
                    for value in intent.values()
                ):
                    raise ValueError("Invalid intent fields")
            audit = audit | {"final_text": json.dumps(envelope)}
        return result | decision(audit, set(vocab)) | {"intent": intent}
    except (KeyError, TypeError, ValueError):
        return result | {"error": "invalid_decision"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    root = BASE / ("fake" if args.fake else "official") / "planner"
    root.mkdir(parents=True, exist_ok=True)
    config = replace(CONFIG, max_calls=16, max_total_usd=0.25)
    rows = read(SPEC)["planner"]
    vocab = sorted({v["product_type_name"] for v in demo.catalog().values()})
    schedule = [
        (row, side)
        for i, row in enumerate(rows)
        for side in ("AB" if i % 2 == 0 else "BA")
    ]
    requests = {
        f"{r['id']}-{side}": request(config, r["query"], vocab, side == "B")
        for r, side in schedule
    }
    reserved = sum(reservation(config, payload) for payload in requests.values())
    if not len(requests) == len(schedule) == 16 or reserved > config.max_total_usd:
        raise ValueError("Invalid evaluation budget")
    freeze(
        root,
        {
            "rows": rows,
            "requests": requests,
            "order": list(requests),
            "config": asdict(config),
            "dataset_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
            "fake": args.fake,
        },
    )
    path = root / "results.json"
    data = read(path) if path.exists() else {}
    pending = [key for key in requests if key not in data]
    if args.replay and pending:
        raise ValueError("Evaluation is incomplete")
    if pending:
        ledger = StylistLedger(root, config, transport=simulated if args.fake else None)
        os.environ.pop("OPENAI_API_KEY", None)
        print(f"{len(pending)} pending, USD {reserved:.5f} reserved", flush=True)
        for key in pending:
            audit = ledger.call(key, requests[key])
            data[key] = normalize(audit, vocab, key.endswith("-B"))
            write_json(path, data)
    rng = Random(26)
    blind, reveal = [], {}
    for row in rows:
        key = row["id"]
        pair = list("AB")
        rng.shuffle(pair)
        reveal[key] = dict(zip("XY", pair, strict=True))
        plans = {}
        for label, side in reveal[key].items():
            record = data[f"{key}-{side}"]
            plans[label] = record.get("plan") or {
                "outcome": record.get("question") or record.get("error")
            }
        blind.append(row | {"plans": plans})
    write_json(root / "blind.json", blind)
    write_json(root / "assignment.json", reveal)
    print(root / "blind.json", flush=True)


if __name__ == "__main__":
    main()
