"""Evaluate source-local, verbatim garment searches on held-out cultural requests."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from itertools import zip_longest
from pathlib import Path

import compare_cultural_evidence as paired
import open_cultural_evidence as acquire
from run_query_expansion import write_json

ROOT = paired.ROOT
OUT = ROOT / "data/derived/evaluation/cultural-extractive-r3"
SPEC = ROOT / "configs/evaluation/studies/cultural-extractive-r3.json"
PROMPT = ROOT / "configs/evaluation/cultural-source-reader-r3.txt"
CONTROLS = ROOT / "configs/evaluation/cultural-reader-controls-r3.json"


def items(raw, passages, types):
    text = paired.frozen.strip_empty_thinking_wrapper(raw).strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    parsed = json.loads(fence[1] if fence else text)
    rows = parsed["items"]
    if not isinstance(rows, list) or len(rows) > 4:
        raise ValueError("invalid item count")
    result = []
    for item in rows:
        idx, phrase, kind = item["passage"], item["phrase"], item["type"]
        if (
            type(idx) is not int
            or not 1 <= idx <= len(passages)
            or kind not in types
            or not isinstance(phrase, str)
        ):
            continue
        if not 1 <= len(phrase.split()) <= 10 or not re.search(
            r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", passages[idx - 1], re.IGNORECASE
        ):
            continue
        result.append({"phrase": phrase, "type": kind, "passage": idx})
    return result


def extract(generate, req, page, types):
    start = time.monotonic()
    body = {
        "request": req,
        "title": page["title"],
        "passages": dict(enumerate(page["passages"], 1)),
        "available_types": sorted(types),
    }
    raw = generate(PROMPT.read_text(), json.dumps(body, ensure_ascii=False))
    result = {"raw": raw, "seconds": time.monotonic() - start}
    try:
        result["items"] = items(raw, page["passages"], types)
    except (ValueError, KeyError, TypeError) as error:
        result.update(items=[], error=str(error))
    return result


def select_searches(extractions):
    selected = []
    seen_types = set()
    seen_phrases = set()
    for level in zip_longest(*(e["items"] for e in extractions)):
        for item in level:
            if (
                item
                and item["type"] not in seen_types
                and item["phrase"].casefold() not in seen_phrases
            ):
                selected.append(
                    {"description": item["phrase"], "types": [item["type"]]}
                )
                seen_phrases.add(item["phrase"].casefold())
                seen_types.add(item["type"])
                if len(selected) == 6:
                    return selected
    return selected


def plan(directory, fake, rows):
    vocab = {p["product_type_name"] for p in paired.catalog().values()}
    runtime = {}
    with paired.chat(directory, fake, runtime) as chat:
        write_json(directory / "plan-runtime.json", runtime)
        controls = []

        def generate(system, body):
            if fake:
                payload = json.loads(body)
                passage = payload["passages"]["1"]
                # Exercise the transport and span validator with fixture-only text.
                demo = [
                    (p, k)
                    for p, k in (
                        ("corduroy jacket", "Jacket"),
                        ("striped cotton shirts", "Shirt"),
                    )
                    if p in passage
                ]
                if not payload["title"].startswith("Fixture"):
                    demo = [
                        (" ".join(passage.split()[i : i + 2]), kind)
                        for i, kind in enumerate(("Shirt", "Jacket", "Sweater"))
                    ]
                return json.dumps(
                    {"items": [{"phrase": p, "type": k, "passage": 1} for p, k in demo]}
                )
            return chat(system, body)

        for row in paired.read(CONTROLS):
            result = extract(
                generate,
                row["text"],
                {"title": "Fixture: " + row["text"], "passages": [row["paragraph"]]},
                vocab,
            )
            accepted = row["accept"]
            passed = (
                (
                    bool(result["items"])
                    and all(
                        item["phrase"].lower() in accepted
                        and item["type"] == row["type"]
                        for item in result["items"]
                    )
                )
                if accepted
                else not result["items"]
            )
            controls.append({"passed": passed and "error" not in result, **result})
        write_json(directory / "controls.json", controls)
        if not all(r["passed"] for r in controls):
            raise RuntimeError(
                "reader failed the frozen controls; no cultural inference"
            )
        for row in rows:
            target = directory / (row["id"] + "-plans.json")
            if target.exists():
                continue
            local = paired.planned(
                chat, paired.frozen.PROMPT.read_text().strip(), row["text"], vocab
            )
            pages = [p for p in row["pages"] if p["passages"]][:2]
            extractions = [
                {**extract(generate, row["text"], p, vocab), "url": p["url"]}
                for p in pages
            ]
            searches = select_searches(extractions)
            result = {
                "local": local,
                "web": local,
                "route": "abstention",
                "extractions": extractions,
            }
            if len(searches) >= 3:
                result["route"] = "enriched"
                result["web"] = {
                    "plan": {
                        "interpretation": ", ".join(s["description"] for s in searches),
                        "searches": searches,
                    },
                    "seconds": sum(e["seconds"] for e in extractions),
                }
            write_json(target, result)
            print(row["id"], "plans complete", flush=True)


def collect(spec):
    search = paired.read(OUT / "search.json")
    kinds = acquire.clothing_vocabulary()
    with (OUT / "pages.jsonl").open("x") as out:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("queries", "collect", "fake", "official"))
    parser.add_argument("--stage", choices=("plan", "rank"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = paired.read(SPEC)
    if args.action == "queries":
        print(
            json.dumps(
                {q["id"]: acquire.search_text(q["text"]) for q in spec["queries"]}
            )
        )
        return
    if args.action == "collect":
        collect(spec)
        return
    directory = OUT / args.action
    directory.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in (OUT / "pages.jsonl").read_text().splitlines()]
    if [{k: r[k] for k in ("id", "text", "family")} for r in rows] != spec["queries"]:
        raise ValueError("unexpected capture")
    paths = [
        SPEC,
        PROMPT,
        CONTROLS,
        Path(__file__).resolve(),
        Path(paired.__file__),
        Path(acquire.__file__),
        paired.TEMPLATE,
        ROOT / "scripts/serve_retrieval.py",
        OUT / "pages.jsonl",
        OUT / "search.json",
    ]
    inputs = {
        **paired.frozen.protocol(),
        **{str(p.relative_to(ROOT)): paired.frozen.checksum(p) for p in paths},
    }
    fake = args.action == "fake"
    if args.stage:
        if paired.read(directory / "inputs.json") != inputs:
            raise ValueError("input revision differs")
        (plan if args.stage == "plan" else paired.rank_rows)(directory, fake, rows)
        return
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not fake:
            paired.verify(OUT / "fake", inputs)
        if (directory / "manifest.json").exists():
            paired.verify(directory, inputs)
            return
        if (directory / "inputs.json").exists() and paired.read(
            directory / "inputs.json"
        ) != inputs:
            raise ValueError("preserve previous input revision")
        write_json(directory / "inputs.json", inputs)
        for stage, suffix in (("plan", "plans"), ("rank", "ranks")):
            if all(
                (directory / (r["id"] + "-" + suffix + ".json")).exists() for r in rows
            ):
                continue
            worker = subprocess.Popen(
                [sys.executable, __file__, args.action, "--stage", stage],
                start_new_session=True,
            )
            try:
                if worker.wait(timeout=480):
                    raise RuntimeError(
                        f"{stage} worker failed; inspect stored diagnostics"
                    )
            finally:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker.wait()
        paired.panel(directory, args.action, rows)


if __name__ == "__main__":
    main()
