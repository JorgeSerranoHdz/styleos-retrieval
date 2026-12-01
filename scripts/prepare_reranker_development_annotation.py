"""Build a blind Development annotation page from an official reranker output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.reranking.config import load_reranking_experiment_config
    from styleos.reranking.pipeline import (
        prepare_reranking_annotation_bundle,
        resolve_reranking_inputs,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--presentation-seed", default="hm-menswear-reranker-development-r1")
    args = parser.parse_args()
    experiment = load_reranking_experiment_config(args.experiment_config)
    _matrices, query_texts, _vectors, _signature, products = resolve_reranking_inputs(
        config=experiment, root=root
    )
    rankings = json.loads(args.rankings.read_text(encoding="utf-8"))
    if not isinstance(rankings, dict):
        raise TypeError("rankings must contain an object")
    manifest = prepare_reranking_annotation_bundle(
        rankings=rankings,
        rankings_path=args.rankings,
        query_texts=query_texts,
        products=products,
        output_dir=args.output_dir,
        presentation_seed=args.presentation_seed,
        human_ceiling=experiment.human_ceiling,
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "qwen_loaded": False,
                "pair_count": manifest["pair_count"],
                "annotation": str(args.output_dir / "annotation.html"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
