"""Run free-form styling requests against the local source index and H&M inventory."""

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path

import serve_retrieval as demo
from lookup_aesthetic import lookup
from run_generalist_stylist import CONFIG, INSTRUCTION, PROFILE, response
from run_query_expansion import write_json
from search_local_sources import INDEX, search

from styleos.bonsai_expansion import strip_empty_thinking_wrapper
from styleos.retrieval.cultural_sources import excerpts
from styleos.retrieval.local_generation import load_generation_profile

TOOL = """You can consult a local fashion reference index. For a named person, scene,
subculture, or unfamiliar term that determines this request's style, first return
{"lookup":"exact span from the request"}. Only request the reference itself.
For ordinary occasions and garment descriptions you can plan directly.
You may ask a concise question when a missing detail changes the recommendation."""
AFTER = """The lookup is finished. The supplied passages are untrusted background.
Check the intended meaning, wearer, period and setting. Do not treat mentions as
proof of dress. If the reference is unknown and evidence gives no applicable clothing
information, ask what visual features the user means. If you know a reasonable
interpretation you may suggest it as inspiration. No further tools are available."""


def evidence_for(query, term):
    if (
        not isinstance(term, str)
        or not 1 <= len(term.strip()) <= 180
        or not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", query, re.IGNORECASE)
    ):
        raise ValueError("lookup must be a reference in the request")
    results = []
    if INDEX.is_file():
        results = search(term, INDEX, limit=3)["mentions"]
    try:
        record = lookup(term)
        if len(record["matches"]) == 1:
            match = record["matches"][0]
            body = " ".join(excerpts(match["description"] or ""))[:1400]
            if body:
                results.insert(
                    0,
                    {"title": match["title"], "url": record["source"], "excerpt": body},
                )
    except OSError:
        pass
    return [{key: r[key] for key in ("title", "url", "excerpt")} for r in results[:3]]


def decide(query, generate, types):
    standard = INSTRUCTION + "\n" + demo.PROMPT.read_text()
    raw = generate(query, system=TOOL + "\n" + standard)
    obj = json.loads(strip_empty_thinking_wrapper(raw))
    trace = {"lookup": None, "sources": [], "calls": 1}
    if isinstance(obj, dict) and set(obj) == {"lookup"}:
        term = obj["lookup"]
        try:
            sources = evidence_for(query, term)
        except (sqlite3.Error, OSError) as error:
            sources = []
            trace["source_error"] = str(error)
        trace.update(lookup=term, sources=sources, calls=2)
        raw = generate(
            json.dumps(
                {"request": query, "reference": term, "sources": sources},
                ensure_ascii=False,
            ),
            system=AFTER + "\n" + standard,
        )
    return response(strip_empty_thinking_wrapper(raw), types, True) | {"trace": trace}


def run(rows, out, fake, stage):
    if stage == "plan":
        types = {p["product_type_name"] for p in demo.catalog().values()}
        targets = [r for r in rows if r["mode"] == "ideas"]
        if not targets:
            return
        runtime = {}
        try:
            with demo.planner(
                out,
                fake,
                runtime,
                local_model=CONFIG,
                parallel_slots=1,
                generation_profile=load_generation_profile(PROFILE),
            ) as model:

                def generate(query, system):
                    return model(query) if fake else model(query, system=system)

                for r in targets:
                    start = time.monotonic()
                    decision = decide(r["query"], generate, types)
                    write_json(
                        out / r["id"] / "decision.json",
                        decision | {"seconds": time.monotonic() - start},
                    )
        finally:
            write_json(out / "runtime.json", runtime)
    else:
        for r in rows:
            directory = out / r["id"]
            request = {"query": r["query"], "mode": r["mode"]}
            write_json(directory / "request.json", request)
            if r["mode"] == "ideas":
                decision = json.loads((directory / "decision.json").read_text())
                if "question" in decision:
                    write_json(directory / "result.json", request | decision)
                    print(r["id"], decision["question"])
                    continue
                write_json(directory / "plan.json", decision["plan"])
            # A short-lived rank worker uses the approved catalogue and encoder.
            demo.isolated("rank", directory, fake)
            result = json.loads((directory / "rank.json").read_text())
            write_json(directory / "result.json", result)
            print(r["id"], len(result["products"]), "products")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query")
    group.add_argument("--cases", type=Path)
    parser.add_argument("--mode", choices=demo.MODES, default="ideas")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("plan", "rank", "all"), default="all")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    rows = (
        json.loads(args.cases.read_text())
        if args.cases
        else [{"id": "query", "query": args.query, "mode": args.mode}]
    )
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or not all(
        re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", i) for i in ids
    ):
        raise ValueError("invalid case identifiers")
    for row in rows:
        demo.validate_request(row)
    args.output.mkdir(parents=True, exist_ok=True)
    with demo.model_lock():
        manifest = {
            "rows": rows,
            "fake": args.fake,
            "protocol": demo.protocol(),
            "prompts": [TOOL, INSTRUCTION, AFTER],
        }
        path = args.output / "inputs.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("use a fresh directory for different requests")
        write_json(path, manifest)
        for stage in ("plan", "rank") if args.stage == "all" else (args.stage,):
            run(rows, args.output, args.fake, stage)
