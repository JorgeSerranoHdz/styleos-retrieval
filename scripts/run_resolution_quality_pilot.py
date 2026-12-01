"""Prepare, execute and inspect the approved visual-resolution quality pilot."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    args = _parser().parse_args()
    if args.command == "prepare":
        return _prepare(root, args)
    if args.command == "status":
        return _status(root, args)
    if args.command == "pool":
        return _pool(root, args)
    if args.command == "evaluate":
        return _evaluate(root, args)
    if args.command in {"worker-query", "worker-image"}:
        return _worker(root, args)
    return _execute(root, args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    _pilot_argument(prepare)

    execute = subparsers.add_parser("execute")
    _runtime_arguments(execute)

    status = subparsers.add_parser("status")
    _pilot_argument(status)

    pool = subparsers.add_parser("pool")
    _pilot_argument(pool)

    evaluate = subparsers.add_parser("evaluate")
    _pilot_argument(evaluate)
    evaluate.add_argument("--judgments", type=Path, required=True)

    worker_query = subparsers.add_parser("worker-query", help=argparse.SUPPRESS)
    _runtime_arguments(worker_query)
    worker_query.add_argument("--report-path", type=Path, required=True)

    worker_image = subparsers.add_parser("worker-image", help=argparse.SUPPRESS)
    _runtime_arguments(worker_image)
    worker_image.add_argument("--visual-token-budget", type=int, required=True)
    worker_image.add_argument("--report-path", type=Path, required=True)
    return parser


def _pilot_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pilot-config", type=Path, required=True)


def _runtime_arguments(parser: argparse.ArgumentParser) -> None:
    _pilot_argument(parser)
    parser.add_argument("--encoder-config", type=Path, required=True)
    parser.add_argument("--feasibility-config", type=Path, required=True)


def _load_pilot(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from styleos.embeddings.config import load_resolution_quality_pilot_config

    return load_resolution_quality_pilot_config(args.pilot_config)


def _load_runtime(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from styleos.embeddings.config import (
        load_encoder_config,
        load_feasibility_config,
        load_resolution_quality_pilot_config,
    )

    pilot = load_resolution_quality_pilot_config(args.pilot_config)
    encoder = load_encoder_config(args.encoder_config)
    feasibility = load_feasibility_config(args.feasibility_config)
    encoder.require_approved()
    if pilot.encoder_config_id != encoder.config_id:
        raise ValueError("pilot references a different encoder config ID")
    if pilot.encoder_config_checksum != encoder.content_checksum:
        raise ValueError("pilot references a different encoder checksum")
    if feasibility.encoder_config_id != encoder.config_id:
        raise ValueError("feasibility references a different encoder config ID")
    if feasibility.encoder_config_checksum != encoder.content_checksum:
        raise ValueError("feasibility references a different encoder checksum")
    if pilot.visual_token_budgets != encoder.allowed_visual_token_budgets:
        raise ValueError("pilot and encoder visual budgets differ")
    return pilot, encoder, feasibility


def _prepare(root: Path, args: argparse.Namespace) -> int:
    from styleos.embeddings.resolution_pilot import (
        select_resolution_pilot_products,
        write_sample_manifest,
    )

    pilot = _load_pilot(args)
    paths = pilot.resolve_paths(root)
    products = select_resolution_pilot_products(config=pilot, paths=paths)
    output_path = paths["output_dir"] / "sample.json"
    manifest = write_sample_manifest(
        config=pilot,
        products=products,
        project_root=root,
        output_path=output_path,
    )
    print(
        json.dumps(
            {
                "status": "prepared",
                "product_count": manifest["product_count"],
                "sample_checksum": manifest["sample_checksum"],
                "sample_path": str(output_path),
            },
            sort_keys=True,
        )
    )
    return 0


def _execute(root: Path, args: argparse.Namespace) -> int:
    from styleos.embeddings.resolution_pilot import (
        ResolutionPilotPoolLimitExceeded,
        build_blinded_pool,
        load_matrix_artifact,
        load_sample_manifest,
    )

    pilot, _, feasibility = _load_runtime(args)
    paths = pilot.resolve_paths(root)
    output_dir = paths["output_dir"]
    sample_path = output_dir / "sample.json"
    products = load_sample_manifest(config=pilot, project_root=root, path=sample_path)
    sample_manifest = json.loads(sample_path.read_text(encoding="utf-8"))
    sample_checksum = str(sample_manifest["sample_checksum"])
    report_path = output_dir / "execution-report.json"
    outcomes: list[dict[str, object]] = []
    _write_report(report_path, "running", outcomes)
    jobs: list[tuple[str, int | None]] = [("worker-query", None)]
    jobs.extend(("worker-image", budget) for budget in pilot.visual_token_budgets)
    for command_name, budget in jobs:
        artifact_id = "queries" if budget is None else f"images-{budget}"
        outcome: dict[str, object]
        expected_lineage: dict[str, object] = {
            "pilot_config_id": pilot.config_id,
            "pilot_config_checksum": pilot.content_checksum,
            "modality": "query" if budget is None else "product_image",
        }
        if budget is not None:
            expected_lineage.update(
                {
                    "sample_checksum": sample_checksum,
                    "visual_token_budget": budget,
                }
            )
        try:
            load_matrix_artifact(
                output_dir=output_dir,
                artifact_id=artifact_id,
                expected_lineage=expected_lineage,
            )
            outcome = {"status": "reused", "artifact_id": artifact_id}
        except (FileNotFoundError, RuntimeError, ValueError):
            candidate_report = output_dir / "workers" / f"{artifact_id}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                command_name,
                "--pilot-config",
                str(args.pilot_config.resolve()),
                "--encoder-config",
                str(args.encoder_config.resolve()),
                "--feasibility-config",
                str(args.feasibility_config.resolve()),
                "--report-path",
                str(candidate_report),
            ]
            if budget is not None:
                command.extend(("--visual-token-budget", str(budget)))
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    timeout=feasibility.candidate_timeout_seconds,
                )
                if candidate_report.is_file():
                    outcome = json.loads(candidate_report.read_text(encoding="utf-8"))
                else:
                    outcome = {
                        "status": "failed",
                        "artifact_id": artifact_id,
                        "failure": "worker exited without a report",
                    }
                outcome["returncode"] = completed.returncode
            except subprocess.TimeoutExpired as error:
                outcome = {
                    "status": "failed",
                    "artifact_id": artifact_id,
                    "failure": f"timeout: {error}",
                }
                _write_json(candidate_report, outcome)
        outcomes.append(outcome)
        if outcome["status"] not in {"passed", "reused"}:
            _write_report(report_path, "failed", outcomes)
            return 2
        _write_report(report_path, "running", outcomes)
    try:
        pool = build_blinded_pool(
            config=pilot, products=products, project_root=root, output_dir=output_dir
        )
    except ResolutionPilotPoolLimitExceeded as error:
        _write_report(
            report_path,
            "pool_limit_exceeded",
            outcomes,
            failure=str(error),
        )
        print(json.dumps({"status": "pool_limit_exceeded", "failure": str(error)}))
        return 2
    _write_report(
        report_path,
        "awaiting_human_judgments",
        outcomes,
        pool_pair_count=pool["pool_pair_count"],
    )
    print(
        json.dumps(
            {
                "status": "awaiting_human_judgments",
                "pool_pair_count": pool["pool_pair_count"],
                "report_path": str(report_path),
            },
            sort_keys=True,
        )
    )
    return 0


def _worker(root: Path, args: argparse.Namespace) -> int:
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.resolution_pilot import (
        generate_image_matrix,
        generate_query_matrix,
        load_sample_manifest,
    )

    pilot, encoder_config, feasibility = _load_runtime(args)
    paths = pilot.resolve_paths(root)
    output_dir = paths["output_dir"]
    report = {
        "schema_version": "1",
        "status": "running",
        "worker": args.command,
        "visual_token_budget": getattr(args, "visual_token_budget", None),
    }
    _write_json(args.report_path, report)
    try:
        import torch

        if not torch.backends.mps.is_available():
            raise RuntimeError("approved MPS device is unavailable")
        torch.mps.set_per_process_memory_fraction(feasibility.mps_memory_fraction)
        raw_budget = getattr(args, "visual_token_budget", None)
        if raw_budget is not None and not isinstance(raw_budget, int):
            raise ValueError("visual token budget must be an integer")
        budget: int | None = raw_budget
        adapter_budget = budget if budget is not None else pilot.visual_token_budgets[0]
        load_started = time.perf_counter()
        encoder = Qwen3VLEmbeddingAdapter(
            encoder_config,
            batch_size=pilot.batch_size,
            project_root=root,
            visual_token_budget=adapter_budget,
        )
        load_seconds = time.perf_counter() - load_started
        generation_started = time.perf_counter()
        if args.command == "worker-query":
            manifest = generate_query_matrix(
                config=pilot, encoder=encoder, output_dir=output_dir
            )
        else:
            if budget is None:
                raise ValueError("image worker requires a visual token budget")
            sample_manifest = json.loads(
                (output_dir / "sample.json").read_text(encoding="utf-8")
            )
            products = load_sample_manifest(
                config=pilot,
                project_root=root,
                path=output_dir / "sample.json",
            )
            manifest = generate_image_matrix(
                config=pilot,
                products=products,
                encoder=encoder,
                visual_token_budget=budget,
                sample_checksum=str(sample_manifest["sample_checksum"]),
                output_dir=output_dir,
            )
        torch.mps.synchronize()
        report = {
            "schema_version": "1",
            "status": "passed",
            "worker": args.command,
            "visual_token_budget": budget,
            "artifact_id": manifest["artifact_id"],
            "model_load_seconds": load_seconds,
            "generation_seconds": time.perf_counter() - generation_started,
            "mps_driver_allocated_gib": torch.mps.driver_allocated_memory() / 1024**3,
            "mps_current_allocated_gib": torch.mps.current_allocated_memory() / 1024**3,
        }
    except KeyboardInterrupt:
        report = {**report, "status": "failed", "failure": "cancelled"}
    except Exception as error:  # noqa: BLE001 - worker must persist terminal evidence
        report = {
            **report,
            "status": "failed",
            "failure": f"{type(error).__name__}: {error}",
        }
    _write_json(args.report_path, report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 2


def _pool(root: Path, args: argparse.Namespace) -> int:
    from styleos.embeddings.resolution_pilot import (
        build_blinded_pool,
        load_sample_manifest,
    )

    pilot = _load_pilot(args)
    output_dir = pilot.resolve_paths(root)["output_dir"]
    products = load_sample_manifest(
        config=pilot, project_root=root, path=output_dir / "sample.json"
    )
    pool = build_blinded_pool(
        config=pilot, products=products, project_root=root, output_dir=output_dir
    )
    print(json.dumps({"status": "pooled", "pairs": pool["pool_pair_count"]}))
    return 0


def _evaluate(root: Path, args: argparse.Namespace) -> int:
    from styleos.embeddings.resolution_pilot import (
        evaluate_resolution_pilot,
        load_complete_judgments,
    )

    pilot = _load_pilot(args)
    output_dir = pilot.resolve_paths(root)["output_dir"]
    judgments = load_complete_judgments(
        config=pilot,
        pool_path=output_dir / "blinded-pool.json",
        judgments_path=args.judgments,
    )
    report = evaluate_resolution_pilot(
        config=pilot,
        hidden_rankings_path=output_dir / "hidden-rankings.json",
        judgments=judgments,
    )
    report_path = output_dir / "quality-report.json"
    _write_json(report_path, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "selected_visual_token_budget": report["selected_visual_token_budget"],
                "report_path": str(report_path),
            },
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "selected" else 2


def _status(root: Path, args: argparse.Namespace) -> int:
    pilot = _load_pilot(args)
    output_dir = pilot.resolve_paths(root)["output_dir"]
    names = (
        "sample.json",
        "execution-report.json",
        "hidden-rankings.json",
        "blinded-pool.json",
        "judgments-template.jsonl",
        "annotation.html",
        "quality-report.json",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "artifacts": {name: (output_dir / name).is_file() for name in names},
            },
            sort_keys=True,
        )
    )
    return 0


def _write_report(
    path: Path,
    status: str,
    outcomes: list[dict[str, object]],
    *,
    pool_pair_count: object | None = None,
    failure: str | None = None,
) -> None:
    value: dict[str, object] = {
        "schema_version": "1",
        "status": status,
        "outcomes": outcomes,
    }
    if pool_pair_count is not None:
        value["pool_pair_count"] = pool_pair_count
    if failure is not None:
        value["failure"] = failure
    _write_json(path, value)


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


if __name__ == "__main__":
    raise SystemExit(_main())
