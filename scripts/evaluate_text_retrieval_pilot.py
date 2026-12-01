"""Evaluate completed human relevance judgments for the text retrieval pilot."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.text_retrieval_pilot import (
        evaluate_text_pilot_judgments,
        load_text_retrieval_pilot_config,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-config", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    args = parser.parse_args()
    config = load_text_retrieval_pilot_config(args.pilot_config)
    config.require_frozen()
    paths = config.resolve_paths(root)
    rankings = json.loads(
        (paths["output_dir"] / "rankings.json").read_text(encoding="utf-8")
    )
    if not isinstance(rankings, dict):
        raise TypeError("rankings artifact is malformed")
    report = evaluate_text_pilot_judgments(
        config=config, rankings=rankings, judgments_path=args.judgments
    )
    destination = paths["output_dir"] / "human-judgments.jsonl"
    shutil.copyfile(args.judgments, destination)
    _atomic_write(paths["output_dir"] / "human-report.json", report)
    print(json.dumps(report["aggregate"], sort_keys=True))
    return 0


def _atomic_write(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(_main())
