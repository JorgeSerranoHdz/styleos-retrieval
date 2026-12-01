"""Test a local generalist stylist on arbitrary requests and a frozen paired study."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import serve_retrieval as demo
from run_dictionary_planning import rank
from run_query_expansion import write_json

from styleos.retrieval.local_generation import load_generation_profile

CONFIG = demo.ROOT / "configs/evaluation/qwen35-9b-cultural-compiler-r3.json"
PROFILE = demo.ROOT / "configs/evaluation/qwen35-compiler-instruct-r3.json"
CASES = demo.ROOT / "configs/evaluation/studies/generalist-local-r13.json"
INSTRUCTION = """Act as a menswear stylist. If a distinctive reference is unfamiliar,
ambiguous in a way that would change the clothes, or possibly invented, return only
{"question":"one specific clarification in the user's language"}. Otherwise use the
plan format below. Translate the overall visual impression and the practical needs
into alternatives. For a person, suggest wearable inspiration without claiming
documented ownership. For an occasion, account for activity and conditions."""


def response(raw, types, allow_question):
    if allow_question:
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and set(obj) == {"question"}:
            q = obj["question"]
            if isinstance(q, str) and 1 <= len(q.strip()) <= 350:
                return {"question": q.strip()}
            raise ValueError("invalid clarification")
    return {"plan": demo.validate_plan(raw, types)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("A", "B", "rank", "replay"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cases", type=Path, default=CASES)
    cli.add_argument("--fake", action="store_true")
    args = cli.parse_args()
    rows = json.loads(args.cases.read_text())
    for row in rows:
        demo.validate_request(row)
    if len(rows) > 10 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected at most ten unique cases")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with demo.model_lock():
        pins = {
            "rows": rows,
            "fake": args.fake,
            "demo": demo.protocol(),
            "instructions": INSTRUCTION,
            "hashes": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (
                    PROFILE,
                    CONFIG,
                    Path(__file__),
                    demo.ROOT / "scripts/run_dictionary_planning.py",
                )
            },
        }
        manifest = out / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != pins:
            raise ValueError("different trial in output directory")
        write_json(manifest, pins)
        path = out / "plans.json"
        plans = json.loads(path.read_text()) if path.exists() else {}
        if args.stage in ("A", "B"):
            arm = args.stage
            pending = [
                r for r in rows if r["mode"] == "ideas" and r["id"] + arm not in plans
            ]
            if not pending:
                return
            runtime = {}
            log = out / arm
            log.mkdir(exist_ok=True)
            types = {p["product_type_name"] for p in demo.catalog().values()}
            opts = (
                {
                    "local_model": CONFIG,
                    "generation_profile": load_generation_profile(PROFILE),
                }
                if arm == "B"
                else {}
            )
            try:
                with demo.planner(
                    log, args.fake, runtime, parallel_slots=1, **opts
                ) as generate:
                    for row in pending:
                        start = time.monotonic()
                        item = {}
                        try:
                            kwargs = (
                                {"system": INSTRUCTION + "\n" + demo.PROMPT.read_text()}
                                if arm == "B" and not args.fake
                                else {}
                            )
                            raw = generate(row["query"], **kwargs)
                            item["raw"] = raw
                            item.update(response(raw, types, arm == "B"))
                        except (ValueError, OSError, TimeoutError) as exc:
                            item["error"] = str(exc)
                        item["seconds"] = time.monotonic() - start
                        plans[row["id"] + arm] = item
                        write_json(path, plans)
                        print(row["id"], arm, flush=True)
            finally:
                write_json(log / "runtime.json", runtime)
        else:
            answered = []
            for row in rows:
                if row["mode"] == "ideas" and any(
                    "plan" not in plans[row["id"] + a] for a in "AB"
                ):
                    continue
                active = row["mode"] == "ideas"
                answered.append(
                    row
                    | {"background": active, "prompts": {"B": True} if active else {}}
                )
            write_json(out / "inputs.json", {"rows": answered, "fake": args.fake})
            rank(out, answered, args.fake, args.stage == "replay")


if __name__ == "__main__":
    main()
