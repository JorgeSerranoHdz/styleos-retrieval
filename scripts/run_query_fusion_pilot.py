"""Run matrix-only query fusion over the approved 600-product H&M pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.retrieval.fusion_pilot import (
        evaluate_query_fusion_pilot,
        load_fusion_pilot_config,
        load_fusion_pilot_inputs,
        write_fusion_pilot_rankings,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion-config", type=Path, required=True)
    args = parser.parse_args()
    config = load_fusion_pilot_config(args.fusion_config)
    config.require_frozen()
    image, text, queries = load_fusion_pilot_inputs(config=config, root=root)
    rankings = evaluate_query_fusion_pilot(
        config=config, image=image, text=text, queries=queries
    )
    ranking_rows = rankings["rankings"]
    if not isinstance(ranking_rows, list):
        raise TypeError("fusion rankings are malformed")
    destination = write_fusion_pilot_rankings(
        output_dir=config.resolve_paths(root)["output_dir"], rankings=rankings
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "query_count": rankings["query_count"],
                "condition_count": len(ranking_rows),
                "rankings": str(destination),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
