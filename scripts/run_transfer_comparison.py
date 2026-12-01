"""Run the frozen eight-query transfer comparison with isolated local stages."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import resource
import secrets
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from run_bonsai_query_expansion import free_loopback_port, request_json, wait_for_server
from run_demo_candidate_coverage import ROOT, checksum, official_products, write_json
from transfer_review import assign_sides, publish, summarize

from styleos.bonsai_expansion import (
    artifact_paths,
    completion_text,
    load_bonsai_config,
    server_command,
    strip_empty_thinking_wrapper,
    verify_artifacts,
)
from styleos.embeddings.config import load_embedding_job_config, load_encoder_config
from styleos.embeddings.contracts import (
    DeterministicFakeEncoder,
    validate_embedding_batch,
)
from styleos.query_expansion import require_memory_headroom
from styleos.retrieval.local_generation import configure_generation_command
from styleos.retrieval.product_search import (
    explicit_color_groups,
    resolve_product_types,
    search_product_types,
)

OUT = ROOT / "data/derived/evaluation/general-retrieval-transfer-r1"
QUERIES = ROOT / "configs/evaluation/studies/transfer-queries-r1.json"
PROMPT = ROOT / "configs/evaluation/general-retrieval-planner-r1.txt"
TEMPLATE = ROOT / "scripts/templates/transfer-review.html"
CATALOG = ROOT / "data/derived/hm-menswear/catalog-r1/catalog.jsonl"
JOB = ROOT / "configs/model-setup/qwen3-vl-full-catalog-embeddings-r2.json"
ENCODER = ROOT / "configs/model-setup/qwen3-vl-embedding-2b-r3.json"
BONSAI = ROOT / "configs/evaluation/bonsai2-query-expansion-r13.json"
STAGE_SECONDS = 480


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    types: list[str] = Field(min_length=1, max_length=2)
    description: str = Field(min_length=12, max_length=240)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    interpretation: str = Field(min_length=20, max_length=1000)
    searches: list[Search] = Field(min_length=4, max_length=6)


class SourceSearch(Search):
    description: str = Field(min_length=1, max_length=240)


class SourcePlan(Plan):
    searches: list[SourceSearch] = Field(min_length=4, max_length=6)


def read(path):
    return json.loads(path.read_text())


def validate_plan(raw, vocab, *, source_descriptions=False):
    schema = SourcePlan if source_descriptions else Plan
    plan = schema.model_validate_json(strip_empty_thinking_wrapper(raw))
    if any(not s.description.strip() for s in plan.searches):
        raise ValueError("empty description")
    if any(t not in vocab for s in plan.searches for t in s.types):
        raise ValueError("unavailable product type")
    if len({s.description for s in plan.searches}) != len(plan.searches):
        raise ValueError("duplicate description")
    return plan.model_dump()


def protocol():
    pins = {
        QUERIES: "447975803e2543f04db521bdcaa93696fa95b76d7a2da48232b2e8ee1f8ac124",
        PROMPT: "69300c27c34b59d528d924c342f563baa3490bb46d25f6cee527d88f4419d329",
        CATALOG: "19157a4a2a8601e81255a53697f32d510144cf46e150484a30d23819edeb9466",
    }
    for path, expected in pins.items():
        if checksum(path) != "sha256:" + expected:
            raise ValueError(f"frozen input differs: {path.name}")
    job = load_embedding_job_config(JOB)
    encoder = load_encoder_config(ENCODER)
    bonsai = load_bonsai_config(BONSAI, ROOT)
    if (
        job.content_checksum
        != "sha256:5dcdbe3935af8c4454798e245ab0b560253cff00ae35202b9b96518f0e63a3f0"
        or encoder.content_checksum != job.encoder_config_checksum
        or bonsai.content_checksum
        != "sha256:44d8a11d2c345f1c00530cc0f48351997bb6572007c2a7084784561bdae59635"
    ):
        raise ValueError("model or product lineage differs")
    files = [
        *pins,
        JOB,
        ENCODER,
        BONSAI,
        TEMPLATE,
        Path(__file__),
        ROOT / "scripts/transfer_review.py",
        ROOT / "src/styleos/retrieval/product_search.py",
    ]
    return {str(p.resolve().relative_to(ROOT)): checksum(p) for p in files}


@contextmanager
def planner(
    directory,
    fake,
    runtime,
    *,
    local_model=None,
    parallel_slots=None,
    generation_profile=None,
):
    if parallel_slots is not None and (
        type(parallel_slots) is not int or parallel_slots not in {1, 4}
    ):
        raise ValueError("unsupported parallel slot count")
    if fake:

        def generate(_text):
            return json.dumps(
                {
                    "interpretation": "Synthetic plan for testing the comparison pipeline.",
                    "searches": [
                        {
                            "description": f"Black {kind.lower()} with simple detailing.",
                            "types": [kind],
                        }
                        for kind in ("Shirt", "Trousers", "Sweater", "Jacket")
                    ],
                }
            )

        yield generate
        return

    minimum_gib = 10.5
    if local_model:
        config = read(Path(local_model))
        paths = {name: ROOT / config[name + "_path"] for name in ("binary", "model")}
        for name, path in paths.items():
            with path.open("rb") as handle:
                signature = (
                    "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
                )
            if signature != config[name + "_sha256"]:
                raise ValueError("unverified local " + name)
        minimum_gib = float(config.get("minimum_available_gib", 10.5))
        if (
            not np.isfinite(minimum_gib)
            or minimum_gib < paths["model"].stat().st_size / 2**30 + 2
        ):
            raise ValueError("insufficient configured memory margin")
        verified = config
    else:
        config = load_bonsai_config(BONSAI, ROOT)
        verified = verify_artifacts(config, ROOT)
        if not verified["ready"]:
            raise ValueError(verified)
        paths = artifact_paths(config, ROOT)
    runtime["artifacts"] = verified
    if generation_profile:
        minimum_gib = max(minimum_gib, generation_profile.minimum_available_gib)
        runtime["generation_profile"] = generation_profile.model_dump()
    runtime["available_gib_before_load"] = require_memory_headroom(minimum_gib)
    port = free_loopback_port()
    url = f"http://127.0.0.1:{port}"
    command = server_command(
        paths["binary"],
        paths["model"],
        port,
        generation_profile.context_tokens if generation_profile else 4096,
        generation_profile.seed if generation_profile else 42,
        "product-search",
    )
    if generation_profile:
        command = configure_generation_command(command, generation_profile)
    if parallel_slots is not None:
        command.extend(["--parallel", str(parallel_slots)])
    runtime["server_command"] = command
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(paths["binary"].parent))
    with (directory / "server.log").open("w") as log:
        start = time.monotonic()
        server = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            wait_for_server(server, url, 90, "product-search")
            runtime["load_seconds"] = time.monotonic() - start
            prompt = PROMPT.read_text().removesuffix("\n")

            def generate(text, system=None, *, response_format=None):
                extra = (
                    {"response_format": response_format, "reasoning_format": "deepseek"}
                    if response_format
                    else {}
                )
                if generation_profile:
                    extra |= {
                        "top_p": generation_profile.top_p,
                        "top_k": generation_profile.top_k,
                        "min_p": 0.0,
                        "presence_penalty": generation_profile.presence_penalty,
                        "reasoning_format": "deepseek",
                    }
                response = request_json(
                    url + "/v1/chat/completions",
                    {
                        "model": "product-search",
                        "messages": [
                            {"role": "system", "content": system or prompt},
                            {"role": "user", "content": text},
                        ],
                        "temperature": generation_profile.temperature
                        if generation_profile
                        else 0,
                        "seed": generation_profile.seed if generation_profile else 42,
                        "max_tokens": generation_profile.max_tokens
                        if generation_profile
                        else 1000,
                        "stream": False,
                        **extra,
                    },
                    generation_profile.request_timeout_seconds
                    if generation_profile
                    else 80,
                )
                content = completion_text(response)[0]
                runtime.setdefault("calls", []).append(
                    {
                        "usage": response.get("usage"),
                        "timings": response.get("timings"),
                        "finish_reason": response["choices"][0].get("finish_reason"),
                        "reasoning_characters": len(
                            response["choices"][0]["message"].get("reasoning_content")
                            or ""
                        ),
                    }
                )
                return content

            yield generate
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def plan_stage(directory, fake, queries, runtime):
    vocab = {
        json.loads(line)["product_type_name"]
        for line in CATALOG.read_text().splitlines()
    }
    rows = []
    with planner(directory, fake, runtime) as generate:
        for q in queries:
            start = time.monotonic()
            row = {"id": q["id"]}
            try:
                row["raw"] = generate(q["text"])
                row["plan"] = validate_plan(row["raw"], vocab)
            except (ValueError, TypeError, TimeoutError) as error:
                row["error"] = str(error)
            row["seconds"] = time.monotonic() - start
            rows.append(row)
            write_json(directory / "plans.json", rows)
            write_json(
                directory / "progress.json",
                {"stage": "plan", "completed": len(rows), "total": len(queries)},
            )


def direct_ids(matrices, vector):
    ids = np.asarray(matrices.canonical_ids)
    text, image = matrices.text @ vector, matrices.image @ vector
    pool = np.union1d(np.lexsort((ids, -text))[:100], np.lexsort((ids, -image))[:100])

    def standard(values):
        return (values - values.mean()) / max(float(values.std()), 1e-6)

    scores = 0.5 * (standard(text) + standard(image))
    return ids[pool[np.lexsort((ids[pool], -scores[pool]))[:5]]].tolist()


def round_robin(branches):
    selected = []
    for level in zip_longest(*branches):
        for article in level:
            if article is not None and article not in selected:
                selected.append(article)
                if len(selected) == 5:
                    return selected
    return selected


def rank_stage(directory, fake, queries, runtime):
    job = load_embedding_job_config(JOB)
    matrices = official_products(job)
    paths = job.resolve_paths(ROOT)
    catalog = {
        p["canonical_id"]: p for p in map(json.loads, CATALOG.read_text().splitlines())
    }
    types = [catalog[i]["product_type_name"] for i in matrices.canonical_ids]
    colors = np.array([catalog[i]["colour_group_name"] for i in matrices.canonical_ids])
    runtime["product_generation_signature"] = matrices.generation_signature
    start = time.monotonic()
    if fake:
        adapter = DeterministicFakeEncoder()
    else:
        from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

        runtime["available_gib_before_load"] = require_memory_headroom(8)
        adapter = Qwen3VLEmbeddingAdapter(
            load_encoder_config(ENCODER),
            batch_size=1,
            project_root=ROOT,
            visual_token_budget=256,
        )
    runtime["load_seconds"] = time.monotonic() - start
    runtime["encoder"] = adapter.describe_runtime()
    vectors, inputs = [], []

    def encode(text):
        v = np.asarray(
            validate_embedding_batch(adapter.encode_queries((text,)), 1)[0],
            dtype=np.float32,
        )
        inputs.append(text)
        vectors.append(v)
        return v

    def product(article):
        p = catalog[article]
        image = paths["image_dir"] / (p["article_id"] + ".jpg")
        if not image.is_file():
            raise ValueError(f"missing photo: {article}")
        return {
            "id": article,
            "name": p["product_name"],
            "type": p["product_type_name"],
            "color": p["colour_group_name"],
            "image": os.path.relpath(image, directory),
        }

    rows = []
    for q, planned in zip(queries, read(directory / "plans.json"), strict=True):
        if q["id"] != planned["id"]:
            raise ValueError("plan order differs")
        start = time.monotonic()
        direct = direct_ids(matrices, encode(q["text"]))
        direct_seconds = time.monotonic() - start
        start = time.monotonic()
        branches = []
        for search in planned.get("plan", {}).get("searches", []):
            description = search["description"]
            allowed = resolve_product_types(description, search["types"])
            palette = explicit_color_groups(description)
            hits = search_product_types(
                identifiers=matrices.canonical_ids,
                product_types=types,
                allowed_types=allowed,
                eligibility=np.isin(colors, palette) if palette else None,
                query=encode(description),
                text=matrices.text,
                image=matrices.image,
            )
            branches.append([hit.canonical_id for hit in hits])
        rows.append(
            {
                "id": q["id"],
                "direct": [product(i) for i in direct],
                "planned": [product(i) for i in round_robin(branches)],
                "branches": branches,
                "invalid_plan": "error" in planned,
                "direct_seconds": direct_seconds,
                "planned_retrieval_seconds": time.monotonic() - start,
            }
        )
        write_json(directory / "rankings.json", rows)
        write_json(
            directory / "progress.json",
            {"stage": "rank", "completed": len(rows), "total": len(queries)},
        )
        if not fake:
            import torch

            allocation = torch.mps.driver_allocated_memory()
            runtime["max_sampled_mps_driver_bytes"] = max(
                runtime.get("max_sampled_mps_driver_bytes", 0), allocation
            )
    np.save(directory / "vectors.npy", np.asarray(vectors), allow_pickle=False)
    write_json(directory / "vector-texts.json", inputs)


def worker(stage, directory, fake, queries):
    os.setsid()
    runtime = {"mode": "fake" if fake else "official", "pid": os.getpid()}
    start = time.monotonic()
    try:
        (plan_stage if stage == "plan" else rank_stage)(
            directory, fake, queries, runtime
        )
    finally:
        runtime["elapsed_seconds"] = time.monotonic() - start
        # macOS reports ru_maxrss in bytes, including a separate figure for waited children.
        runtime["worker_peak_rss_bytes"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        runtime["child_peak_rss_bytes"] = resource.getrusage(
            resource.RUSAGE_CHILDREN
        ).ru_maxrss
        write_json(directory / (stage + "-runtime.json"), runtime)


def isolated(stage, directory, fake, queries):
    proc = multiprocessing.get_context("spawn").Process(
        target=worker, args=(stage, directory, fake, queries)
    )
    proc.start()
    try:
        proc.join(STAGE_SECONDS)
        if proc.is_alive():
            raise TimeoutError(f"{stage} exceeded {STAGE_SECONDS}s")
        if proc.exitcode:
            raise RuntimeError(f"{stage} worker failed ({proc.exitcode})")
    finally:
        # Also clear descendants if a worker exited abnormally with a live server.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            if proc.is_alive():
                proc.kill()
        proc.join()


def verified(directory, mode, inputs):
    manifest = read(directory / "manifest.json")
    if manifest["mode"] != mode or manifest["inputs"] != inputs:
        raise ValueError("completed run belongs to another mode or revision")
    for name, expected in manifest["artifacts"].items():
        if checksum(directory / name) != expected:
            raise ValueError(f"completed artifact differs: {name}")
    return manifest


def run(mode):
    inputs = protocol()
    queries = read(QUERIES)["queries"]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (mode + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = OUT / mode
        if final.exists():
            return verified(final, mode, inputs)["batch"]
        if mode == "official":
            verified(OUT / "fake", "fake", inputs)
        directory = Path(tempfile.mkdtemp(dir=OUT, prefix=mode + "-attempt-"))
        seed = secrets.randbits(128)
        key = assign_sides(queries, seed)
        assignment = {"seed": seed, "direct_side": key}
        write_json(directory / "assignment.json", assignment)
        try:
            for stage in ("plan", "rank"):
                isolated(stage, directory, mode == "fake", queries)
            batch = publish(
                directory,
                mode,
                queries,
                read(directory / "rankings.json"),
                assignment,
                TEMPLATE,
            )
            write_json(
                directory / "progress.json",
                {"stage": "complete", "queries": len(queries)},
            )
            artifacts = {
                p.name: checksum(p) for p in directory.iterdir() if p.is_file()
            }
            write_json(
                directory / "manifest.json",
                {
                    "mode": mode,
                    "inputs": inputs,
                    "batch": batch,
                    "artifacts": artifacts,
                },
            )
            directory.rename(final)
            return batch
        except BaseException as error:
            write_json(directory / "failure.json", {"error": repr(error)})
            raise


def main():
    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("run", "evaluate"))
    cli.add_argument("--mode", choices=("fake", "official"), required=True)
    cli.add_argument("--review", type=Path)
    args = cli.parse_args()
    if args.command == "run":
        if args.review:
            cli.error("--review belongs to evaluate")
        batch = run(args.mode)
        print(
            json.dumps({"batch": batch, "review": str(OUT / args.mode / "review.html")})
        )
    else:
        if not args.review:
            cli.error("evaluate requires --review")
        directory = OUT / args.mode
        manifest = verified(directory, args.mode, protocol())
        report = summarize(
            read(args.review),
            manifest["batch"],
            args.mode,
            read(QUERIES)["queries"],
            read(directory / "assignment.json")["direct_side"],
            read(directory / "rankings.json"),
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
