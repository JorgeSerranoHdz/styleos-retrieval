"""Compare local readers on identical Development passages and neutral fixture IDs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import serve_retrieval as demo
from audit_cultural_reader import reader_cases
from run_query_expansion import write_json

from styleos.retrieval.cultural_routing import (
    READER_PROMPT,
    reader_schema,
    supported_plan,
)
from styleos.retrieval.local_generation import load_generation_profile


def cases():
    rows = [
        {
            "id": name,
            "query": query,
            "passages": [
                {"id": "p0", "title": "Source", "published": None, "text": text}
            ],
            "expected": expected,
        }
        for name, query, text, expected in reader_cases()
    ]
    root = demo.ROOT / "data/derived/evaluation/cultural-routing-r2/transfer-ca5a329"
    for identifier in ("r2-per-1", "r2-per-2", "r2-per-3", "r2-sty-2"):
        plan = json.loads((root / identifier / "completed/plans.json").read_text())
        capture = json.loads((root / identifier / "assisted-capture.json").read_text())
        rows.append(
            {
                "id": identifier,
                "query": plan["query"],
                "route": plan["route"],
                "passages": capture["passages"],
                "expected": None,
            }
        )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model-config", type=Path)
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--schema", action="store_true")
    cli.add_argument("--parallel-slots", type=int, choices=(1, 4))
    cli.add_argument("--prompt", type=Path)
    cli.add_argument("--generation-profile", type=Path)
    args = cli.parse_args()
    generation_profile = load_generation_profile(args.generation_profile)
    prompt = args.prompt.read_text() if args.prompt else READER_PROMPT
    if not prompt.strip():
        cli.error("reader prompt must not be empty")
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    vocabulary = {p["product_type_name"] for p in demo.catalog().values()}
    rows = cases()
    inputs = {
        "prompt": prompt,
        "cases": rows,
        "fake": args.fake,
        "model_config": json.loads(args.model_config.read_text())
        if args.model_config
        else "Bonsai",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "core_sha256": hashlib.sha256(
            (demo.ROOT / "src/styleos/retrieval/cultural_routing.py").read_bytes()
        ).hexdigest(),
        "types": sorted(vocabulary),
        "runtime_controls": {"parallel_slots": args.parallel_slots},
        "runner_sha256": hashlib.sha256(
            (demo.ROOT / "scripts/run_transfer_comparison.py").read_bytes()
        ).hexdigest(),
    }
    if args.prompt:
        inputs["prompt_file"] = str(args.prompt)
        inputs["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    if generation_profile:
        inputs["runtime_controls"]["generation_profile"] = (
            generation_profile.model_dump()
        )
    if args.schema:
        inputs["response_schemas"] = [
            reader_schema(row["passages"], vocabulary) for row in rows
        ]
    input_path = directory / "inputs.json"
    if input_path.exists() and json.loads(input_path.read_text()) != inputs:
        raise ValueError("different inputs already published")
    write_json(input_path, inputs)
    results_path = directory / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    if [r["id"] for r in results] != [r["id"] for r in rows[: len(results)]]:
        raise ValueError("saved prefix differs")
    if len(results) == len(rows):
        print("complete", directory)
        return
    runtime = {}

    def validate(raw, vocabulary):
        return demo.validate_plan(raw, vocabulary, source_descriptions=True)

    def execute(generate):
        for row in rows[len(results) :]:
            start = time.monotonic()
            payload = {k: row[k] for k in ("query", "passages", "route") if k in row}
            payload["product_types"] = sorted(vocabulary)
            result = {"id": row["id"], "expected": row["expected"]}
            try:
                extra = {}
                if args.schema:
                    extra["response_format"] = {
                        "type": "json_object",
                        "schema": reader_schema(row["passages"], vocabulary),
                    }
                raw = generate(
                    json.dumps(payload, ensure_ascii=False),
                    system=prompt,
                    **extra,
                )
                result["raw"] = raw
                admitted = supported_plan(raw, row["passages"], vocabulary, validate)
                result["accepted"] = bool(admitted)
                result["admitted"] = admitted
            except (ValueError, KeyError, TypeError, OSError, TimeoutError) as error:
                result["accepted"] = False
                result["error"] = str(error)
            result["seconds"] = time.monotonic() - start
            results.append(result)
            write_json(results_path, results)
            write_json(
                directory / "progress.json",
                {"completed": len(results), "total": len(rows)},
            )
            print(
                row["id"], result["accepted"], result.get("error", "")[:100], flush=True
            )

    with demo.model_lock():
        try:
            if args.fake:
                execute(lambda *_, **__: '{"observations": [], "plan": null}')
            else:
                with demo.planner(
                    directory,
                    False,
                    runtime,
                    local_model=args.model_config,
                    parallel_slots=args.parallel_slots,
                    generation_profile=generation_profile,
                ) as generate:
                    execute(generate)
        finally:
            write_json(directory / "runtime.json", runtime)


if __name__ == "__main__":
    main()
