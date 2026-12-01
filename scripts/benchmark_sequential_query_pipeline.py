"""Measure parser then encoder as separate processes; never co-resident models."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import TypedDict


class RunResult(TypedDict):
    elapsed_seconds: float
    stdout: str


def _run(command: list[str], *, root: Path) -> RunResult:
    started = time.monotonic()
    completed = subprocess.run(command, cwd=root, check=False, capture_output=True, text=True)
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout.strip() or completed.stderr.strip() or "child process failed")
    return {"elapsed_seconds": elapsed, "stdout": completed.stdout.strip()}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument(
        "--parser-config",
        type=Path,
        default=Path("configs/evaluation/qwen35-query-parser-benchmark-r5.json"),
    )
    parser.add_argument(
        "--encoder-config",
        type=Path,
        default=Path("configs/model-setup/qwen3-vl-embedding-2b-r3.json"),
    )
    parser.add_argument(
        "--parser-runtime-project",
        type=Path,
        default=Path("runtime/query-parser"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/derived/evaluation/sequential-query-pipeline-smoke-r5"),
    )
    args = parser.parse_args()
    parser_command = [
        "uv",
        "run",
        "--project",
        str(args.parser_runtime_project),
        "python",
        "scripts/run_query_parser_benchmark.py",
    ]
    parser_preflight = _run(
        [*parser_command, "preflight", "--config", str(args.parser_config)],
        root=root,
    )
    parser_status = json.loads(str(parser_preflight["stdout"]))
    if args.command == "preflight":
        print(json.dumps({"status": "ready" if parser_status["checkpoint_present"] else "checkpoint_setup_required", "qwen_loaded": False, "parser": parser_status, "execution_model_policy": "separate_processes_only"}, sort_keys=True))
        return 0
    if not parser_status["checkpoint_present"]:
        raise RuntimeError("parser checkpoint is absent; do not run the pipeline smoke")
    output_dir = root / args.output_dir
    parser_run = _run(
        [*parser_command, "official", "--config", str(args.parser_config)],
        root=root,
    )
    parses = json.loads((root / "data/derived/evaluation/qwen35-query-parser-benchmark-r5/parses.json").read_text(encoding="utf-8"))
    first = parses["rows"][0]
    structured_text = json.dumps(first["parse"], ensure_ascii=False, sort_keys=True)
    embedding_report = output_dir / "embedding-report.json"
    encoder_run = _run(
        [sys.executable, "scripts/embed_single_query.py", "--encoder-config", str(args.encoder_config), "--text", structured_text, "--output", str(embedding_report.relative_to(root))],
        root=root,
    )
    encoder_report = json.loads(embedding_report.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "artifact_kind": "sequential_query_pipeline_smoke",
        "status": "complete",
        "execution_model_policy": "parser process exits before encoder process starts",
        "parser_elapsed_seconds": parser_run["elapsed_seconds"],
        "encoder_elapsed_seconds": encoder_run["elapsed_seconds"],
        "total_elapsed_seconds": float(parser_run["elapsed_seconds"]) + float(encoder_run["elapsed_seconds"]),
        "encoder_peak_rss_bytes": encoder_report["peak_rss_bytes"],
        "parser_peak_rss_bytes": parses["peak_rss_bytes"],
        "parser_output_query_id": first["query_id"],
        "qwen_models_loaded_simultaneously": False,
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "qwen_loaded": True, "report": str(output_dir / "report.json")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
