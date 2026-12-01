"""Audit a minimal evidence-to-garment-query compiler on spent Development inputs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import serve_retrieval as demo
from compare_cultural_readers import cases
from run_query_expansion import write_json

from styleos.retrieval.evidence_applicability import PROMPT as APPLICABILITY_PROMPT
from styleos.retrieval.evidence_applicability import select_applicable
from styleos.retrieval.evidence_queries import PROMPT, compile_queries, evidence_packet
from styleos.retrieval.local_generation import load_generation_profile
from styleos.retrieval.scoped_queries import PROMPT as SCOPED_PROMPT
from styleos.retrieval.scoped_queries import compile_scoped


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fake", action="store_true")
    cli.add_argument("--generation-profile", type=Path)
    cli.add_argument("--case-file", type=Path)
    variant = cli.add_mutually_exclusive_group()
    variant.add_argument("--applicability-filter", action="store_true")
    variant.add_argument("--scoped", action="store_true")
    cli.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/evaluation/qwen3-14b-cultural-reader-r2.json"),
    )
    args = cli.parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    profile = load_generation_profile(args.generation_profile)
    if args.case_file:
        supplied = json.loads(args.case_file.read_text())
        if supplied.get("fake") and not args.fake:
            raise ValueError("synthetic source metadata cannot support a real run")
        rows = supplied["cases"]
    else:
        rows = cases()
    inputs = {
        "prompt": SCOPED_PROMPT if args.scoped else PROMPT,
        "cases": rows,
        "fake": args.fake,
        "applicability_prompt": APPLICABILITY_PROMPT
        if args.applicability_filter
        else None,
        "model_config": json.loads(args.model_config.read_text()),
        "generation_profile": profile.model_dump() if profile else None,
        "evidence_packets": [evidence_packet(row["passages"]) for row in rows],
        "sources": {
            str(p.relative_to(demo.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__).resolve(),
                demo.ROOT / "src/styleos/retrieval/evidence_queries.py",
                demo.ROOT / "src/styleos/retrieval/evidence_applicability.py",
                demo.ROOT / "src/styleos/retrieval/scoped_queries.py",
                demo.ROOT / "scripts/run_transfer_comparison.py",
            )
        },
    }
    if args.case_file:
        inputs["case_file_sha256"] = hashlib.sha256(
            args.case_file.read_bytes()
        ).hexdigest()
    path = directory / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != inputs:
        raise ValueError("different compiler inputs already saved")
    write_json(path, inputs)
    results_path = directory / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    if [r["id"] for r in results] != [r["id"] for r in rows[: len(results)]]:
        raise ValueError("different saved prefix")
    if len(results) == len(rows):
        print("complete", directory)
        return
    runtime = {}

    def run(generate):
        for row in rows[len(results) :]:
            start = time.monotonic()
            result = {"id": row["id"], "expected": row["expected"]}
            try:

                def logged(*args, _result=result, **kwargs):
                    raw = generate(*args, **kwargs)
                    _result["raw"] = raw
                    return raw

                passages = row["passages"]
                documents = row.get("documents")
                if args.applicability_filter:
                    selection = select_applicable(
                        row["query"], passages, generate, documents=documents
                    )
                    result["selection"] = selection
                    passages = selection["passages"]
                    urls = {p.get("url") for p in passages}
                    documents = [d for d in documents or [] if d.get("url") in urls]
                if args.scoped:
                    if documents:
                        raise ValueError("scoped audit uses passage metadata only")
                    compiled = compile_scoped(row["query"], passages, logged)
                else:
                    compiled = compile_queries(
                        row["query"], passages, logged, documents=documents
                    )
                result.update(compiled, accepted=bool(compiled["queries"]))
            except (ValueError, KeyError, TypeError, OSError, TimeoutError) as exc:
                result.update(accepted=False, error=str(exc))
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

                def fake_generate(text, system=None, **_):
                    if system == SCOPED_PROMPT:
                        return json.dumps(
                            {
                                "assessment": {
                                    "requested_scope": "fake",
                                    "source_scope": "fake",
                                    "usable": False,
                                },
                                "queries": [],
                            }
                        )
                    if system == APPLICABILITY_PROMPT:
                        return json.dumps(
                            {
                                "decisions": [
                                    {
                                        "evidence_id": p["id"],
                                        "applicable": False,
                                        "reason": "fake-only",
                                    }
                                    for p in json.loads(text)["evidence"]
                                ]
                            }
                        )
                    return '{"queries": []}'

                run(fake_generate)
            else:
                with demo.planner(
                    directory,
                    False,
                    runtime,
                    local_model=args.model_config,
                    parallel_slots=1,
                    generation_profile=profile,
                ) as generate:
                    run(generate)
        finally:
            write_json(directory / "runtime.json", runtime)


if __name__ == "__main__":
    main()
