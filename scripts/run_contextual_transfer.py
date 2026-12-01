"""Compare original and automatically contextualized requests with the same planner."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import compare_cultural_evidence as paired
import open_cultural_evidence as acquire
from run_query_expansion import write_json

ROOT = paired.ROOT
SPEC = ROOT / "configs/evaluation/studies/cultural-context-r4.json"
INSTRUCTION = ROOT / "configs/evaluation/cultural-context-r4.txt"
OUT = ROOT / "data/derived/evaluation/cultural-context-r4"


def collect(spec, directory: Path):
    search = json.loads((directory / "search.json").read_text())
    kinds = acquire.clothing_vocabulary()
    with (directory / "pages.jsonl").open("x") as out:
        for q in spec["queries"]:
            entry = search[q["id"]]
            if entry["search"] != acquire.search_text(q["text"]):
                raise ValueError("unexpected reformulation")
            start = time.monotonic()
            pages = []
            for hit in entry["hits"][:3]:
                try:
                    pages.append(
                        acquire.read_page(hit, acquire.topic_for(q["text"]), kinds)
                    )
                except (ValueError, OSError, LookupError) as error:
                    pages.append({**hit, "passages": [], "error": str(error)})
            row = {
                **q,
                "pages": pages,
                "read_seconds": time.monotonic() - start,
                "search_seconds": entry["seconds"],
            }
            out.write(json.dumps(row) + "\n")
            out.flush()


def with_context(query, pages):
    sources = [
        {"title": p["title"], "passages": p["passages"]} for p in pages if p["passages"]
    ][:2]
    if not sources:
        return query
    return (
        query
        + "\n\n"
        + INSTRUCTION.read_text().strip()
        + "\n"
        + json.dumps(sources, ensure_ascii=False)
    )


def run(mode, rows):
    fake = mode == "fake"
    directory = OUT / mode
    directory.mkdir(exist_ok=True)
    paths = [
        SPEC,
        INSTRUCTION,
        Path(__file__).resolve(),
        Path(paired.__file__),
        Path(acquire.__file__),
        paired.TEMPLATE,
        ROOT / "scripts/serve_retrieval.py",
        OUT / "search.json",
        OUT / "pages.jsonl",
    ]
    inputs = {
        **paired.frozen.protocol(),
        **{str(p.relative_to(ROOT)): paired.frozen.checksum(p) for p in paths},
    }
    if not fake:
        paired.verify(OUT / "fake", inputs)
    if (directory / "manifest.json").exists():
        paired.verify(directory, inputs)
        return
    if (directory / "inputs.json").exists() and paired.read(
        directory / "inputs.json"
    ) != inputs:
        raise ValueError("prior attempt belongs to another revision")
    write_json(directory / "inputs.json", inputs)
    requests = []
    for r in rows:
        requests.append({"id": r["id"] + "-local", "text": r["text"]})
        augmented = with_context(r["text"], r["pages"])
        if augmented != r["text"]:
            requests.append({"id": r["id"] + "-web", "text": augmented})
    stage = directory / "planner"
    stage.mkdir(exist_ok=True)
    if (
        not (stage / "plan-runtime.json").exists()
        or not (stage / "plans.json").exists()
        or len(paired.read(stage / "plans.json")) != len(requests)
    ):
        paired.frozen.isolated("plan", stage, fake, requests)
    plans = {p["id"]: p for p in paired.read(stage / "plans.json")}
    for r in rows:
        i = r["id"]
        local = plans[i + "-local"]
        candidate = plans.get(i + "-web")
        chosen = candidate if candidate and candidate.get("plan") else local

        def prep(p):
            return {"plan": p.get("plan"), "seconds": p["seconds"]}

        write_json(
            directory / (i + "-plans.json"),
            {
                "local": prep(local),
                "web": prep(chosen),
                "route": "enriched" if chosen is candidate else "fallback",
            },
        )
    # The encoder owns an isolated process and releases all allocations before publishing.
    proc = subprocess.Popen(
        [sys.executable, __file__, mode, "--rank"], start_new_session=True
    )
    try:
        if proc.wait(timeout=480):
            raise RuntimeError("rank stage failed")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    paired.panel(directory, mode, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("queries", "collect", "fake", "official"))
    parser.add_argument("--rank", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    queries = paired.read(SPEC)["queries"]
    if args.action == "queries":
        print(json.dumps({r["id"]: acquire.search_text(r["text"]) for r in queries}))
        return
    if args.action == "collect":
        collect({"queries": queries}, directory=OUT)
        return
    rows = [json.loads(l) for l in (OUT / "pages.jsonl").read_text().splitlines()]
    if [{k: r[k] for k in ("id", "text", "family")} for r in rows] != queries:
        raise ValueError("capture does not match frozen requests")
    if args.rank:
        paired.rank_rows(OUT / args.action, args.action == "fake", rows)
    else:
        with (OUT / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.action, rows)


if __name__ == "__main__":
    main()
