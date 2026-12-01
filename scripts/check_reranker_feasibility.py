"""Run the single approved eight-pair local reranker smoke test."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.reranking.adapters import Qwen3VLRerankerAdapter
    from styleos.reranking.config import (
        load_reranker_config,
        load_reranking_experiment_config,
    )
    from styleos.reranking.pipeline import (
        build_candidate_bundle,
        resolve_reranking_inputs,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", type=Path, required=True)
    args = parser.parse_args()
    experiment = load_reranking_experiment_config(args.experiment_config)
    reranker = load_reranker_config(
        experiment.resolve_paths(root)["reranker_config_path"]
    )
    output_dir = experiment.resolve_paths(root)["output_dir"] / "smoke-r1"
    report_path = output_dir / "report.json"
    started = time.monotonic()
    process = _process()
    before_rss = process.memory_info().rss
    try:
        matrices, query_texts, query_vectors, query_signature, products = (
            resolve_reranking_inputs(config=experiment, root=root)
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
        query_id = next(iter(query_texts))
        row = next(
            item
            for item in candidates["rows"]
            if item["query_id"] == query_id
            and item["condition_id"] == "text-50-image-50"
        )
        raw_candidates = sorted(
            row["candidates"],
            key=lambda item: (
                min(
                    rank
                    for rank in (item["text_rank"], item["image_rank"])
                    if rank is not None
                ),
                item["canonical_id"],
            ),
        )[: reranker.smoke_pair_count]
        selected = tuple(products[item["canonical_id"]] for item in raw_candidates)
        adapter = Qwen3VLRerankerAdapter(reranker, project_root=root)
        score_started = time.monotonic()
        scores = adapter.score_pairs(query_texts[query_id], selected)
        score_seconds = time.monotonic() - score_started
        elapsed = time.monotonic() - started
        after_rss = process.memory_info().rss
        report = {
            "artifact_kind": "reranker_mps_smoke_r1",
            "status": "complete",
            "qwen_loaded": True,
            "experiment_config_checksum": experiment.content_checksum,
            "reranker_config_checksum": reranker.content_checksum,
            "query_id": query_id,
            "pair_count": len(selected),
            "canonical_ids": [product.canonical_id for product in selected],
            "scores": list(scores),
            "elapsed_seconds": elapsed,
            "score_seconds": score_seconds,
            "rss_before_gib": before_rss / 1024**3,
            "rss_after_gib": after_rss / 1024**3,
            "rss_limit_gib": reranker.max_process_memory_gib,
            "time_limit_seconds": reranker.maximum_smoke_seconds,
            "runtime": adapter.describe_runtime(),
        }
        if elapsed > reranker.maximum_smoke_seconds:
            raise RuntimeError("reranker smoke exceeded its frozen time limit")
        if after_rss / 1024**3 > reranker.max_process_memory_gib:
            raise RuntimeError("reranker smoke exceeded its frozen process-memory ceiling")
        _write_report(report_path, report)
        print(json.dumps(report, sort_keys=True))
        return 0
    except Exception as error:
        _write_report(
            report_path,
            {
                "artifact_kind": "reranker_mps_smoke_r1",
                "status": "failed",
                "qwen_loaded": True,
                "elapsed_seconds": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def _process():  # type: ignore[no-untyped-def]
    try:
        import psutil
    except ModuleNotFoundError as error:
        raise RuntimeError("psutil is required for the frozen reranker smoke report") from error
    return psutil.Process()


def _write_report(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.incomplete")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
