"""Exercise selective cultural routing on Development inputs in isolated stages."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import serve_retrieval as demo
from lookup_aesthetic import lookup
from run_query_expansion import write_json

from styleos.retrieval.cultural_routing import (
    READER_PROMPT,
    ROUTER_PROMPT,
    interpret,
    supported_plan,
)
from styleos.retrieval.cultural_sources import TextSources

ROOT = demo.ROOT


def identity():
    paths = [
        Path(__file__),
        ROOT / "src/styleos/retrieval/cultural_routing.py",
        ROOT / "src/styleos/retrieval/cultural_sources.py",
        ROOT / "scripts/lookup_aesthetic.py",
        demo.PROMPT,
    ]
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    } | demo.protocol()


def fake_generate(text, system=None):
    if system == ROUTER_PROMPT:
        return json.dumps(
            {
                "route": "dictionary",
                "reference": text,
                "context": [],
                "constraints": [],
                "question": "",
            }
        )
    return '{"observations": [], "plan": null}'


def plan(directory, fake):
    request = json.loads((directory / "request.json").read_text())
    products = demo.catalog()
    vocabulary = {p["product_type_name"] for p in products.values()}
    capture_file = request.get("capture")
    capture = json.loads(Path(capture_file).read_text()) if capture_file else None
    sources = TextSources(lookup, capture, live=request["acquisition"] == "live")
    runtime = {}

    def source_validate(raw, vocabulary):
        return demo.validate_plan(raw, vocabulary, source_descriptions=True)

    def run(generate):
        calls = []

        def logged(text, system=None):
            start = time.monotonic()
            call = {"system": system, "input": text}
            try:
                call["raw"] = generate(text, system) if system else generate(text)
                return call["raw"]
            finally:
                call["seconds"] = time.monotonic() - start
                calls.append(call)
                write_json(directory / "calls.json", calls)

        def local(query):
            return demo.validate_plan(logged(query), vocabulary)

        if request.get("prior"):
            prior = json.loads((Path(request["prior"]) / "plans.json").read_text())
            if prior["query"] != request["query"] or prior["mode"] != request["mode"]:
                raise ValueError("prior request differs")
            if prior["arms"]["C"] != prior["arms"]["B"]:
                raise ValueError("prior already has an accepted expansion")
            passages = sources.web(prior["route"])
            event = {"provider": "assisted-web-replay", "passages": passages}
            result = None
            if passages:
                raw = logged(
                    json.dumps(
                        {
                            "query": request["query"],
                            "route": prior["route"],
                            "product_types": sorted(vocabulary),
                            "passages": passages,
                        },
                        ensure_ascii=False,
                    ),
                    READER_PROMPT,
                )
                event["raw"] = raw
                try:
                    result = supported_plan(
                        raw, passages, vocabulary, source_validate
                    )
                except (ValueError, KeyError, TypeError) as error:
                    event["error"] = str(error)
            if result:
                prior["arms"]["C"] = {"kind": "plan", **result}
                event["accepted"] = True
            prior["events"].append(event)
            return prior
        return interpret(
            request["query"],
            request["mode"],
            logged,
            local,
            sources.dictionary,
            sources.web,
            vocabulary,
            source_validate,
        )

    if fake or request["mode"] == "item":

        def generate(text, system=None):
            return (
                fake_generate(text, system)
                if system
                else json.dumps(
                    {
                        "interpretation": "Synthetic fixture",
                        "searches": [
                            {"description": f"Black {kind.lower()}", "types": [kind]}
                            for kind in ("Shirt", "Trousers", "Sweater", "Jacket")
                        ],
                    }
                )
            )

        result = run(generate)
    else:
        with demo.planner(directory, False, runtime) as generate:
            result = run(lambda text, system=None: generate(text, system=system))
    result["acquisition_trace"] = sources.trace
    if sources.capture:
        write_json(directory / "capture.json", sources.capture)
    write_json(directory / "plans.json", result)
    write_json(directory / "planner-runtime.json", runtime)


def rank(directory, fake):
    planned = json.loads((directory / "plans.json").read_text())
    job = demo.load_embedding_job_config(demo.JOB)
    matrices = demo.official_products(job)
    products = demo.catalog()
    texts = []
    for arm in planned["arms"].values():
        if arm["kind"] == "direct":
            texts.append(arm["query"])
        if arm["kind"] == "plan":
            texts.extend(s["description"] for s in arm["plan"]["searches"])
    texts = list(dict.fromkeys(texts))
    runtime = {}
    start = time.monotonic()
    if texts:
        if fake:
            adapter = demo.DeterministicFakeEncoder()
        else:
            from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

            runtime["available_gib"] = demo.require_memory_headroom(8)
            adapter = Qwen3VLEmbeddingAdapter(
                demo.load_encoder_config(demo.ENCODER),
                batch_size=1,
                project_root=ROOT,
                visual_token_budget=256,
            )
        vectors = np.asarray(
            demo.validate_embedding_batch(adapter.encode_queries(texts), len(texts)),
            dtype=np.float32,
        )
    else:
        vectors = np.empty((0, 2048), dtype=np.float32)
    by_text = dict(zip(texts, vectors, strict=True))
    results = {}
    for name, arm in planned["arms"].items():
        ids = []
        if arm["kind"] == "direct":
            ids = demo.rank_direct(matrices, by_text[arm["query"]])
        elif arm["kind"] == "plan":
            searches = arm["plan"]["searches"]
            ids = demo.rank_branches(
                matrices,
                products,
                searches,
                [by_text[s["description"]] for s in searches],
            )
        results[name] = {
            "kind": arm["kind"],
            "ids": ids,
            "products": [products[i] for i in ids],
        }
    np.save(directory / "vectors.npy", vectors, allow_pickle=False)
    write_json(directory / "vector-texts.json", texts)
    write_json(directory / "rankings.json", results)
    runtime["seconds"] = time.monotonic() - start
    write_json(directory / "rank-runtime.json", runtime)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--query")
    cli.add_argument("--mode", choices=("ideas", "item"), default="ideas")
    cli.add_argument("--acquisition", choices=("replay", "live"), default="replay")
    cli.add_argument("--capture", type=Path)
    cli.add_argument(
        "--prior", type=Path, help="Complete captured web evidence without rerouting"
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--stage", choices=("plan", "rank"), help=argparse.SUPPRESS)
    args = cli.parse_args()
    directory = args.output.resolve()
    if args.stage:
        (plan if args.stage == "plan" else rank)(directory, args.fake)
        return
    demo.validate_request({"mode": args.mode, "query": args.query})
    directory.mkdir(parents=True, exist_ok=True)
    request = {
        "query": args.query,
        "mode": args.mode,
        "acquisition": args.acquisition,
        "capture": str(args.capture.resolve()) if args.capture else None,
        "fake": args.fake,
    }
    if args.prior:
        if not args.capture or args.acquisition != "replay":
            raise ValueError("prior completion requires a replay capture")
        request["prior"] = str(args.prior.resolve())
        request["prior_sha256"] = hashlib.sha256(
            (args.prior / "plans.json").read_bytes()
        ).hexdigest()
    if args.capture:
        request["capture_sha256"] = hashlib.sha256(
            args.capture.read_bytes()
        ).hexdigest()
    inputs = {"request": request, "sources": identity()}
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        input_path = directory / "inputs.json"
        if input_path.exists() and json.loads(input_path.read_text()) != inputs:
            raise ValueError("output belongs to different inputs")
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            for name, checksum in manifest.get("artifacts", {}).items():
                if (
                    hashlib.sha256((directory / name).read_bytes()).hexdigest()
                    != checksum
                ):
                    raise ValueError("completed artifact changed: " + name)
        write_json(input_path, inputs)
        write_json(directory / "request.json", request)
        with demo.model_lock():
            for stage, artifact in [("plan", "plans.json"), ("rank", "rankings.json")]:
                if (directory / artifact).exists():
                    continue
                command = [
                    sys.executable,
                    __file__,
                    "--output",
                    str(directory),
                    "--stage",
                    stage,
                ]
                if args.fake:
                    command.append("--fake")
                with (directory / (stage + ".log")).open("w") as log:
                    child = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        if child.wait(timeout=demo.STAGE_SECONDS):
                            raise RuntimeError(f"{stage} failed; see {stage}.log")
                    finally:
                        if child.poll() is None:
                            os.killpg(child.pid, 15)
                            try:
                                child.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, 9)
                                child.wait()
                write_json(directory / "progress.json", {"completed": stage})
        artifacts = {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in (
                "plans.json",
                "rankings.json",
                "vectors.npy",
                "vector-texts.json",
            )
        }
        write_json(directory / "manifest.json", {**inputs, "artifacts": artifacts})
    print(directory)


if __name__ == "__main__":
    main()
