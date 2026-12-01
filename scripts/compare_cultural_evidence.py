"""Compare local discovery against the same planner with verified public evidence."""

import argparse
import fcntl
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import run_transfer_comparison as frozen
from open_cultural_evidence import OUT, SPEC
from package_transfer_review import inline_photo
from run_query_expansion import write_json
from serve_retrieval import catalog, rank_branches
from transfer_review import assign_sides, digest

ROOT = frozen.ROOT
VERIFY = ROOT / "configs/evaluation/cultural-evidence-verifier-r2.txt"
TEMPLATE = ROOT / "scripts/templates/cultural-evidence-review.html"
ARMS = ("local", "web")


def read(path):
    return json.loads(path.read_text())


def supported(raw, pages):
    value = json.loads(frozen.strip_empty_thinking_wrapper(raw))
    cues = value["cues"]
    if not isinstance(cues, list) or len(cues) > 3:
        raise ValueError("invalid evidence list")
    accepted = []
    for entry in cues:
        evidence = entry["evidence"]
        cue = entry["cue"]
        if (
            not isinstance(cue, str)
            or not 1 <= len(cue.strip()) <= 150
            or len(evidence) != 2
        ):
            continue
        domains = set()
        for item in evidence:
            i, quote = item["page"], item["quote"]
            if (
                type(i) is not int
                or not 1 <= i <= len(pages)
                or not isinstance(quote, str)
            ):
                continue
            page = pages[i - 1]
            if not 4 <= len(quote.split()) <= 24:
                continue
            if any(
                re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", p)
                for p in page["passages"]
            ):
                domains.add(
                    urlsplit(page.get("final_url", page["url"])).hostname.removeprefix(
                        "www."
                    )
                )
        if len(domains) == 2:
            accepted.append(entry)
    return accepted


@contextmanager
def chat(directory, fake, runtime):
    if fake:
        with frozen.planner(directory, True, {}) as generate:

            def simulate(system, text):
                if system == VERIFY.read_text().strip():
                    pages = json.loads(text)["sources"]
                    quotes = [
                        {
                            "page": p["page"],
                            "quote": " ".join(p["passages"][0].split()[:8]),
                        }
                        for p in pages[:2]
                    ]
                    return json.dumps(
                        {
                            "cues": [
                                {"cue": "simulated characteristic", "evidence": quotes}
                            ]
                        }
                    )
                return generate(text)

            yield simulate
        return
    config = frozen.load_bonsai_config(frozen.BONSAI, ROOT)
    if not frozen.verify_artifacts(config, ROOT)["ready"]:
        raise RuntimeError("Bonsai artifacts missing")
    runtime["available_gib"] = frozen.require_memory_headroom(10.5)
    paths = frozen.artifact_paths(config, ROOT)
    port = frozen.free_loopback_port()
    url = f"http://127.0.0.1:{port}"
    cmd = frozen.server_command(
        paths["binary"], paths["model"], port, 4096, 42, "product-search"
    )
    with (directory / "server.log").open("a") as log:
        proc = subprocess.Popen(
            cmd,
            env=dict(os.environ, DYLD_LIBRARY_PATH=str(paths["binary"].parent)),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            start = time.monotonic()
            frozen.wait_for_server(proc, url, 90, "product-search")
            runtime["load_seconds"] = time.monotonic() - start

            def generate(system, text):
                data = {
                    "model": "product-search",
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": text},
                    ],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": 1000,
                    "stream": False,
                }
                return frozen.completion_text(
                    frozen.request_json(url + "/v1/chat/completions", data, 80)
                )[0]

            yield generate
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def planned(generate, prompt, query, kinds):
    start = time.monotonic()
    raw = generate(prompt, query)
    try:
        value = frozen.validate_plan(raw, kinds)
        return {"plan": value, "seconds": time.monotonic() - start}
    except (ValueError, TypeError) as error:
        return {
            "plan": None,
            "error": str(error),
            "raw": raw,
            "seconds": time.monotonic() - start,
        }


def plan_rows(directory, fake, rows):
    kinds = {p["product_type_name"] for p in catalog().values()}
    prompt = frozen.PROMPT.read_text().strip()
    verifier = VERIFY.read_text().strip()
    runtime = {}
    with chat(directory, fake, runtime) as generate:
        write_json(directory / "plan-runtime.json", runtime)
        for row in rows:
            target = directory / (row["id"] + "-plans.json")
            if target.exists():
                continue
            query, pages = row["text"], row["pages"]
            local = planned(generate, prompt, query, kinds)
            result = {
                "local": local,
                "web": local,
                "route": "local",
                "cues": [],
                "verify_seconds": 0,
            }
            sources = [
                {"page": i, "title": p["title"], "passages": p["passages"]}
                for i, p in enumerate(pages, 1)
                if p["passages"]
            ]
            if len(sources) >= 2:
                start = time.monotonic()
                raw = generate(
                    verifier,
                    json.dumps(
                        {"request": query, "sources": sources}, ensure_ascii=False
                    ),
                )
                result["verifier_output"] = raw
                try:
                    result["cues"] = supported(raw, pages)
                except (ValueError, KeyError, TypeError) as error:
                    result["verifier_error"] = str(error)
                result["verify_seconds"] = time.monotonic() - start
                if result["cues"]:
                    text = (
                        query
                        + "\nSource-backed context about characteristic clothing. Respect the original request.\n"
                        + json.dumps(
                            [c["cue"] for c in result["cues"]], ensure_ascii=False
                        )
                    )
                    candidate = planned(generate, prompt, text, kinds)
                    if candidate["plan"]:
                        result.update(web=candidate, route="enriched")
                    else:
                        result.update(
                            invalid_candidate=candidate, route="invalid_candidate"
                        )
                else:
                    result["route"] = "verifier_abstention"
            elif pages:
                result["route"] = "insufficient_sources"
            write_json(target, result)
            print(row["id"], "plans complete", flush=True)


def rank_rows(directory, fake, rows):
    matrices = frozen.official_products(frozen.load_embedding_job_config(frozen.JOB))
    products = catalog()
    start = time.monotonic()
    if fake:
        adapter = frozen.DeterministicFakeEncoder()
    else:
        from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

        frozen.require_memory_headroom(8)
        adapter = Qwen3VLEmbeddingAdapter(
            frozen.load_encoder_config(frozen.ENCODER),
            batch_size=1,
            project_root=ROOT,
            visual_token_budget=256,
        )
    write_json(
        directory / "rank-runtime.json",
        {
            "load_seconds": time.monotonic() - start,
            "matrix": matrices.generation_signature,
        },
    )
    for row in rows:
        target = directory / (row["id"] + "-ranks.json")
        if target.exists():
            continue
        plans = read(directory / (row["id"] + "-plans.json"))
        ranks = {}
        for arm in ARMS:
            if arm == "web" and plans["route"] != "enriched":
                ranks[arm] = ranks["local"]
                continue
            plan = plans[arm]["plan"]
            if plan is None:
                ranks[arm] = {"ids": [], "encode_seconds": 0, "rank_seconds": 0}
                continue
            searches = plan["searches"]
            start = time.monotonic()
            vectors = np.asarray(
                frozen.validate_embedding_batch(
                    adapter.encode_queries([s["description"] for s in searches]),
                    len(searches),
                ),
                dtype=np.float32,
            )
            encoded = time.monotonic()
            ids = rank_branches(matrices, products, searches, vectors)[:5]
            ranks[arm] = {
                "ids": ids,
                "encode_seconds": encoded - start,
                "rank_seconds": time.monotonic() - encoded,
            }
        write_json(target, ranks)


def panel(directory, mode, rows):
    lookups = catalog()
    photos = frozen.load_embedding_job_config(frozen.JOB).resolve_paths(ROOT)[
        "image_dir"
    ]
    keys = {
        part: assign_sides(rows, secrets.randbits(128)) for part in ("meaning", "feed")
    }
    write_json(directory / "key.json", keys)
    payload = []
    images = {}
    for row in rows:
        i = row["id"]
        plans = read(directory / (i + "-plans.json"))
        ranks = read(directory / (i + "-ranks.json"))
        display = {"id": i, "text": row["text"], "feed": {}, "meaning": {}}
        for arm in ARMS:

            def side(part, i=i, arm=arm):
                local_side = keys[part][i]
                return (
                    local_side
                    if arm == "local"
                    else {"left": "right", "right": "left"}[local_side]
                )

            plan = plans[arm]["plan"]
            display["meaning"][side("meaning")] = (
                plan["interpretation"] if plan else "Sin interpretación válida."
            )
            cards = []
            for id_ in ranks[arm]["ids"]:
                p = lookups[id_]
                if id_ not in images:
                    images[id_] = inline_photo(photos / (p["article_id"] + ".jpg"))
                cards.append(
                    {
                        "id": id_,
                        "name": p["product_name"],
                        "type": p["product_type_name"],
                        "color": p["colour_group_name"],
                    }
                )
            display["feed"][side("feed")] = cards
        payload.append(display)
    batch = digest([mode, payload, keys, read(directory / "inputs.json")])
    data = {"mode": mode, "rows": payload, "batch": batch, "images": images}
    html = TEMPLATE.read_text().replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    )
    (directory / "review.html").write_text(html)
    write_json(
        directory / "manifest.json",
        {
            "batch": batch,
            "artifacts": {
                p.name: frozen.checksum(p)
                for p in directory.iterdir()
                if p.is_file() and p.name not in {"manifest.json", "server.log"}
            },
        },
    )


def run(mode, stage=None):
    directory = OUT / mode
    directory.mkdir(exist_ok=True)
    fake = mode == "fake"
    inputs = {
        **frozen.protocol(),
        **{
            str(p.relative_to(ROOT)): frozen.checksum(p)
            for p in (
                SPEC,
                VERIFY,
                TEMPLATE,
                Path(__file__).resolve(),
                ROOT / "scripts/open_cultural_evidence.py",
                ROOT / "scripts/serve_retrieval.py",
                OUT / "search.json",
                OUT / "pages.jsonl",
            )
        },
    }
    rows = [json.loads(l) for l in (OUT / "pages.jsonl").read_text().splitlines()]
    if [{k: r[k] for k in ("id", "text", "family")} for r in rows] != read(SPEC)[
        "queries"
    ]:
        raise ValueError("snapshot differs from frozen query list")
    if stage:
        if read(directory / "inputs.json") != inputs:
            raise ValueError("input revision mismatch")
        (plan_rows if stage == "plan" else rank_rows)(directory, fake, rows)
        return
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not fake:
            verify(OUT / "fake", inputs)
        if (directory / "manifest.json").exists():
            verify(directory, inputs)
            return
        if (directory / "inputs.json").exists() and read(
            directory / "inputs.json"
        ) != inputs:
            raise ValueError("preserve previous attempt; inputs changed")
        write_json(directory / "inputs.json", inputs)
        for name, suffix in (("plan", "plans"), ("rank", "ranks")):
            if all(
                (directory / (r["id"] + "-" + suffix + ".json")).exists() for r in rows
            ):
                continue
            proc = subprocess.Popen(
                [sys.executable, __file__, mode, "--stage", name],
                start_new_session=True,
            )
            try:
                if proc.wait(frozen.STAGE_SECONDS):
                    raise RuntimeError(f"{name} worker failed")
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        panel(directory, mode, rows)


def verify(directory, inputs):
    if read(directory / "inputs.json") != inputs:
        raise ValueError("input revision mismatch")
    for name, expected in read(directory / "manifest.json")["artifacts"].items():
        if frozen.checksum(directory / name) != expected:
            raise ValueError(f"artifact differs: {name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fake", "official"))
    cli.add_argument("--stage", choices=("plan", "rank"), help=argparse.SUPPRESS)
    args = cli.parse_args()
    run(args.mode, args.stage)
