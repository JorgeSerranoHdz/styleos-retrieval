"""Measure the Development annotation workload without loading Qwen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.retrieval.full_catalog_fusion import (
        build_development_pool_inventory,
        write_development_pool_inventory,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--human-ceiling", type=int, default=800)
    args = parser.parse_args()
    rankings = json.loads(args.rankings.read_text(encoding="utf-8"))
    if not isinstance(rankings, dict):
        raise TypeError("rankings must contain a JSON object")
    inventory = build_development_pool_inventory(
        rankings=rankings, human_ceiling=args.human_ceiling
    )
    destination = write_development_pool_inventory(
        output_dir=args.output_dir, inventory=inventory, rankings_path=args.rankings
    )
    print(json.dumps({"status": "complete", "qwen_loaded": False, "inventory": str(destination), **inventory}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
