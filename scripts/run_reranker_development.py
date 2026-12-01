"""Prepare or execute the bounded local reranker Development experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.reranking.config import (
        load_reranker_config,
        load_reranking_experiment_config,
    )
    from styleos.reranking.contracts import DeterministicFakeReranker
    from styleos.reranking.pipeline import (
        build_candidate_bundle,
        preflight_reranking_experiment,
        resolve_reranking_inputs,
        run_reranking,
        write_reranking_artifact,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "fake", "official"))
    parser.add_argument("--experiment-config", type=Path, required=True)
    args = parser.parse_args()
    experiment = load_reranking_experiment_config(args.experiment_config)
    if args.mode == "preflight":
        print(json.dumps(preflight_reranking_experiment(config=experiment, root=root), sort_keys=True))
        return 0

    matrices, query_texts, query_vectors, query_signature, products = resolve_reranking_inputs(
        config=experiment, root=root
    )
    candidates = build_candidate_bundle(
        matrices=matrices,
        query_ids=tuple(query_texts),
        query_texts=query_texts,
        query_vectors=query_vectors,
        conditions=experiment.candidate_conditions,
        product_generation_signature=matrices.generation_signature,
        query_generation_signature=query_signature,
    )
    if args.mode == "fake":
        adapter = DeterministicFakeReranker()
    else:
        from styleos.reranking.adapters import Qwen3VLRerankerAdapter

        reranker = load_reranker_config(
            experiment.resolve_paths(root)["reranker_config_path"]
        )
        _require_passing_smoke(
            experiment.resolve_paths(root)["output_dir"] / "smoke-r1" / "report.json",
            experiment_checksum=experiment.content_checksum,
            reranker_checksum=reranker.content_checksum,
        )
        adapter = Qwen3VLRerankerAdapter(reranker, project_root=root)
    artifact = run_reranking(
        candidates=candidates,
        query_texts=query_texts,
        products=products,
        adapter=adapter,
        top_k=experiment.top_k,
        experiment_config_checksum=experiment.content_checksum,
        reranker_config_checksum=experiment.reranker_config_checksum,
    )
    output = write_reranking_artifact(
        output_dir=experiment.resolve_paths(root)["output_dir"], artifact=artifact
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "artifact_mode": artifact["artifact_mode"],
                "qwen_loaded": args.mode == "official",
                "rankings": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


def _require_passing_smoke(
    path: Path, *, experiment_checksum: str, reranker_checksum: str
) -> None:
    if not path.is_file():
        raise RuntimeError("official reranking requires a completed eight-pair smoke report")
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or report.get("artifact_kind") != "reranker_mps_smoke_r1"
        or report.get("status") != "complete"
        or report.get("pair_count") != 8
        or report.get("experiment_config_checksum") != experiment_checksum
        or report.get("reranker_config_checksum") != reranker_checksum
    ):
        raise RuntimeError("reranker smoke report does not match the frozen contract")


if __name__ == "__main__":
    raise SystemExit(main())
