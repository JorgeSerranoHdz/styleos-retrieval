"""Run one isolated, recoverable local-encoder feasibility candidate at a time."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    args = _parser().parse_args()
    if args.mode == "candidate":
        return _run_candidate(root, args)
    return _run_supervisor(root, args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder-config", type=Path, required=True)
    parser.add_argument("--feasibility-config", type=Path, required=True)
    parser.add_argument("--workload-config", type=Path, required=True)
    parser.add_argument("--mode", choices=("supervisor", "candidate"), default="supervisor")
    parser.add_argument(
        "--execution-stage", choices=("single", "preflight", "final"), default="single"
    )
    parser.add_argument("--visual-token-budget", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--report-path", type=Path)
    return parser


def _load_contracts(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from styleos.embeddings.config import (
        load_encoder_config,
        load_feasibility_config,
        load_feasibility_workload_config,
    )

    encoder_config = load_encoder_config(args.encoder_config)
    encoder_config.require_approved()
    feasibility_config = load_feasibility_config(args.feasibility_config)
    workload = load_feasibility_workload_config(args.workload_config)
    if feasibility_config.revision != "r3":
        raise ValueError("safe runner requires an r3 feasibility config")
    if feasibility_config.encoder_config_id != encoder_config.config_id:
        raise ValueError("feasibility config references a different encoder config ID")
    if feasibility_config.encoder_config_checksum != encoder_config.content_checksum:
        raise ValueError("feasibility config references a different encoder checksum")
    if tuple(encoder_config.allowed_visual_token_budgets) != (
        feasibility_config.visual_token_candidates
    ):
        raise ValueError("encoder and feasibility visual budgets differ")
    return encoder_config, feasibility_config, workload


def _run_candidate(root: Path, args: argparse.Namespace) -> int:
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.feasibility import (
        failed_feasibility_report,
        load_feasibility_samples,
        run_feasibility,
        write_feasibility_report,
    )

    encoder_config, feasibility_config, workload = _load_contracts(args)
    candidate = _candidate_from_args(args)
    paths = workload.resolve_paths(root)
    report_path = args.report_path or _candidate_report_path(
        paths["output_dir"], candidate, feasibility_config
    )
    write_feasibility_report(
        {
            "schema_version": "1",
            "status": "running",
            "candidate": _candidate_payload(candidate, feasibility_config),
        },
        report_path,
    )
    try:
        import psutil
        import torch

        if not torch.backends.mps.is_available():
            raise RuntimeError("approved MPS device is unavailable")
        torch.mps.set_per_process_memory_fraction(feasibility_config.mps_memory_fraction)
        process = psutil.Process()

        def memory_reader() -> dict[str, float]:
            torch.mps.synchronize()
            return {
                "process_rss_bytes": float(process.memory_info().rss),
                "mps_recommended_max_memory_bytes": float(
                    torch.mps.recommended_max_memory()
                ),
                "mps_current_allocated_bytes": float(torch.mps.current_allocated_memory()),
                "mps_driver_allocated_bytes": float(torch.mps.driver_allocated_memory()),
            }

        samples = load_feasibility_samples(workload=workload, paths=paths)
        load_started = time.perf_counter()
        encoder = Qwen3VLEmbeddingAdapter(
            encoder_config,
            batch_size=candidate.batch_size,
            project_root=root,
            visual_token_budget=candidate.visual_token_budget,
        )
        model_load_seconds = time.perf_counter() - load_started
        report = run_feasibility(
            config=feasibility_config,
            workload=workload,
            samples=samples,
            encoder_factory=lambda _: encoder,
            memory_reader=memory_reader,
            require_real_encoder=True,
            candidate=candidate,
        )
        report["model_load_seconds"] = model_load_seconds
    except KeyboardInterrupt as error:
        report = failed_feasibility_report(
            config=feasibility_config,
            workload=workload,
            candidate=candidate,
            error=error,
        )
    except Exception as error:  # noqa: BLE001 - terminal child must publish failure evidence
        report = failed_feasibility_report(
            config=feasibility_config,
            workload=workload,
            candidate=candidate,
            error=error,
        )
    write_feasibility_report(report, report_path)
    print(json.dumps({"status": report["status"], "report_path": str(report_path)}))
    return 0 if report["status"] == "passed" else 2


def _run_supervisor(root: Path, args: argparse.Namespace) -> int:
    from styleos.embeddings.feasibility import (
        failed_feasibility_report,
        write_feasibility_report,
    )

    _, feasibility_config, workload = _load_contracts(args)
    paths = workload.resolve_paths(root)
    supervisor_path = paths["output_dir"] / "report.json"
    candidates = _planned_candidates(args.execution_stage, feasibility_config, args)
    outcomes: list[dict[str, object]] = []
    write_feasibility_report(
        {
            "schema_version": "1",
            "status": "running",
            "stage": args.execution_stage,
            "outcomes": outcomes,
        },
        supervisor_path,
    )
    for candidate in candidates:
        candidate_path = _candidate_report_path(
            paths["output_dir"], candidate, feasibility_config
        )
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "candidate",
            "--encoder-config",
            str(args.encoder_config.resolve()),
            "--feasibility-config",
            str(args.feasibility_config.resolve()),
            "--workload-config",
            str(args.workload_config.resolve()),
            "--execution-stage",
            candidate.stage,
            "--visual-token-budget",
            str(candidate.visual_token_budget),
            "--batch-size",
            str(candidate.batch_size),
            "--sample-count",
            str(candidate.sample_count),
            "--report-path",
            str(candidate_path),
        ]
        try:
            completed = subprocess.run(
                command,
                check=False,
                timeout=feasibility_config.candidate_timeout_seconds,
            )
            if candidate_path.is_file():
                outcome = json.loads(candidate_path.read_text(encoding="utf-8"))
            else:
                outcome = failed_feasibility_report(
                    config=feasibility_config,
                    workload=workload,
                    candidate=candidate,
                    error=RuntimeError("candidate exited without a report"),
                )
            if completed.returncode != 0:
                outcome["subprocess_returncode"] = completed.returncode
        except subprocess.TimeoutExpired as error:
            outcome = failed_feasibility_report(
                config=feasibility_config,
                workload=workload,
                candidate=candidate,
                error=TimeoutError(str(error)),
            )
            write_feasibility_report(outcome, candidate_path)
        outcomes.append(outcome)
        status = "failed" if outcome["status"] != "passed" else "running"
        write_feasibility_report(
            {
                "schema_version": "1",
                "status": status,
                "stage": args.execution_stage,
                "outcomes": outcomes,
            },
            supervisor_path,
        )
        if status == "failed":
            return 2
    write_feasibility_report(
        {
            "schema_version": "1",
            "status": "passed",
            "stage": args.execution_stage,
            "outcomes": outcomes,
        },
        supervisor_path,
    )
    print(json.dumps({"status": "passed", "report_path": str(supervisor_path)}))
    return 0


def _candidate_from_args(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from styleos.embeddings.feasibility import FeasibilityCandidate

    if None in (args.visual_token_budget, args.batch_size, args.sample_count):
        raise ValueError("candidate mode requires budget, batch size and sample count")
    return FeasibilityCandidate(
        stage=args.execution_stage,
        visual_token_budget=args.visual_token_budget,
        batch_size=args.batch_size,
        sample_count=args.sample_count,
    )


def _planned_candidates(stage: str, config, args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from styleos.embeddings.feasibility import FeasibilityCandidate

    if stage == "single":
        return (FeasibilityCandidate("single", 256, 1, 1),)
    if stage == "preflight":
        return tuple(
            FeasibilityCandidate("preflight", tokens, 1, 8)
            for tokens in config.visual_token_candidates
        )
    if args.visual_token_budget is None or args.batch_size is None:
        raise ValueError("final stage requires --visual-token-budget and --batch-size")
    return (
        FeasibilityCandidate(
            "final", args.visual_token_budget, args.batch_size, config.image_count
        ),
    )


def _candidate_report_path(output_dir: Path, candidate, config) -> Path:  # type: ignore[no-untyped-def]
    prefix = candidate.identity(config).removeprefix("sha256:")[:12]
    return output_dir / "candidates" / f"{candidate.stage}-{prefix}.json"


def _candidate_payload(candidate, config) -> dict[str, object]:  # type: ignore[no-untyped-def]
    return {
        "id": candidate.identity(config),
        "stage": candidate.stage,
        "visual_token_budget": candidate.visual_token_budget,
        "batch_size": candidate.batch_size,
        "sample_count": candidate.sample_count,
    }


if __name__ == "__main__":
    raise SystemExit(_main())
