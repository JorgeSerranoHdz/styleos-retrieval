"""Derive a catalog-corrected resolution pilot without executing the encoder."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.configuration import load_frozen_config
    from styleos.embeddings.config import load_resolution_quality_pilot_config
    from styleos.embeddings.resolution_correction import derive_catalog_corrected_pilot

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    derive = subparsers.add_parser("derive")
    derive.add_argument("--correction-config", type=Path, required=True)
    derive.add_argument("--source-judgments", type=Path, required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--correction-config", type=Path, required=True)
    evaluate.add_argument("--judgments", type=Path, required=True)
    args = parser.parse_args()

    correction = load_frozen_config(args.correction_config)
    if correction.state != "frozen":
        raise ValueError("correction config must be frozen")
    payload = correction.payload
    pilot_path = root / _path(payload, "pilot_config_path")
    pilot = load_resolution_quality_pilot_config(pilot_path)
    if payload.get("pilot_config_id") != pilot.config_id:
        raise ValueError("correction references a different pilot config ID")
    if payload.get("pilot_config_checksum") != pilot.content_checksum:
        raise ValueError("correction references a different pilot checksum")

    admitted_path = root / _path(payload, "retrieval_admitted_set_path")
    admitted = json.loads(admitted_path.read_text(encoding="utf-8"))
    if (
        not isinstance(admitted, dict)
        or admitted.get("schema_version") != "1"
        or admitted.get("set_kind") != "retrieval_admitted_products"
        or admitted.get("policy_id") != payload.get("admission_policy_id")
        or admitted.get("policy_checksum") != payload.get("admission_policy_checksum")
        or not isinstance(admitted.get("canonical_ids"), list)
        or not all(isinstance(value, str) for value in admitted["canonical_ids"])
    ):
        raise ValueError("retrieval-admitted set does not match correction config")
    output_dir = root / _path(payload, "output_dir")
    if args.command == "evaluate":
        from styleos.embeddings.resolution_pilot import (
            evaluate_resolution_pilot,
            load_complete_judgments,
        )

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
        _write_json(output_dir / "quality-report.json", report)
        print(json.dumps(report, sort_keys=True))
        return 0 if report["status"] == "selected" else 2

    report = derive_catalog_corrected_pilot(
        config=pilot,
        project_root=root,
        source_output_dir=root / _path(payload, "source_output_dir"),
        target_output_dir=output_dir,
        admitted_ids=admitted["canonical_ids"],
        source_judgments_path=args.source_judgments,
        correction_lineage={
            "correction_config_id": correction.config_id,
            "correction_config_checksum": correction.content_checksum,
        },
    )
    print(json.dumps(report, sort_keys=True))
    return 0


def _path(payload: Mapping[str, object], key: str) -> Path:
    value = payload.get(key)
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a path string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{key} must be a safe relative path")
    return path


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


if __name__ == "__main__":
    raise SystemExit(_main())
