"""Prepare or score the frozen query-only fusion Development evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.retrieval.fusion_evaluation import (
        evaluate_query_fusion_judgments,
        load_fusion_evaluation_config,
        prepare_query_fusion_evaluation,
        write_query_fusion_evaluation,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--judgments", type=Path, required=True)
    args = parser.parse_args()
    config = load_fusion_evaluation_config(args.evaluation_config)
    config.require_frozen()
    output_dir = config.resolve_paths(root)["output_dir"]
    if args.command == "prepare":
        manifest = prepare_query_fusion_evaluation(config=config, root=root)
        print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
        return 0
    report, history = evaluate_query_fusion_judgments(
        config=config,
        root=root,
        supplemental_judgments_path=args.judgments,
    )
    report_path, history_path = write_query_fusion_evaluation(
        output_dir=output_dir, report=report, history=history
    )
    selection = report["selection"]
    if not isinstance(selection, dict):
        raise TypeError("evaluation selection is malformed")
    print(
        json.dumps(
            {
                "status": "complete",
                "selected_condition_id": selection["selected_condition_id"],
                "evidence_classification": selection["evidence_classification"],
                "report": str(report_path),
                "judgments": str(history_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
