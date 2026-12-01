"""Measure local Qwen reranker batch throughput without publishing retrieval evidence."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.reranking.adapters import Qwen3VLRerankerAdapter
    from styleos.reranking.config import (
        load_reranker_config,
        load_reranking_experiment_config,
    )
    from styleos.reranking.contracts import RerankerOutputError
    from styleos.reranking.pipeline import (
        build_candidate_bundle,
        resolve_reranking_inputs,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--sample-size", type=int, default=16)
    args = parser.parse_args()
    batch_sizes = _parse_batch_sizes(args.batch_sizes)
    if args.sample_size != 16:
        raise ValueError("latency benchmark fixes a 16-product sample")

    experiment = load_reranking_experiment_config(args.experiment_config)
    reranker = load_reranker_config(experiment.resolve_paths(root)["reranker_config_path"])
    output_dir = experiment.resolve_paths(root)["output_dir"] / "latency-benchmark-r1"
    process = _process()
    started = time.monotonic()
    try:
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
        query_id = next(iter(query_texts))
        rows = cast(list[Mapping[str, object]], candidates["rows"])
        row = next(
            item
            for item in rows
            if item["query_id"] == query_id and item["condition_id"] == "text-50-image-50"
        )
        raw_candidates = cast(list[Mapping[str, object]], row["candidates"])
        ranked_candidates = sorted(
            raw_candidates,
            key=_candidate_sort_key,
        )[: args.sample_size]
        selected = tuple(
            products[cast(str, item["canonical_id"])] for item in ranked_candidates
        )
        rss_before = process.memory_info().rss
        adapter = Qwen3VLRerankerAdapter(reranker, project_root=root)
        runs: list[dict[str, object]] = []
        reference_scores: tuple[float, ...] | None = None
        batch_limit: dict[str, object] | None = None
        for batch_size in batch_sizes:
            try:
                # One unrecorded batch warms the model at each tensor shape.
                adapter.score_pairs(query_texts[query_id], selected[:batch_size], batch_size=batch_size)
                score_started = time.monotonic()
                scores = adapter.score_pairs(query_texts[query_id], selected, batch_size=batch_size)
                score_seconds = time.monotonic() - score_started
                if reference_scores is None:
                    reference_scores = scores
                    max_delta = 0.0
                    same_order = True
                else:
                    max_delta = float(np.max(np.abs(np.asarray(scores) - np.asarray(reference_scores))))
                    canonical_ids = tuple(product.canonical_id for product in selected)
                    same_order = _ranking(scores, canonical_ids) == _ranking(
                        reference_scores, canonical_ids
                    )
                runs.append(
                    {
                        "batch_size": batch_size,
                        "status": "complete",
                        "pair_count": len(selected),
                        "score_seconds": score_seconds,
                        "seconds_per_pair": score_seconds / len(selected),
                        "pairs_per_second": len(selected) / score_seconds,
                        "max_absolute_score_delta_vs_batch_1": max_delta,
                        "same_ranking_as_batch_1": same_order,
                    }
                )
            except (RerankerOutputError, RuntimeError) as error:
                batch_limit = {
                    "batch_size": batch_size,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                runs.append({"batch_size": batch_size, "status": "failed", **batch_limit})
                break
        report = {
            "artifact_kind": "reranker_latency_benchmark_r1",
            "status": "complete" if batch_limit is None else "complete_with_batch_limit",
            "purpose": "runtime feasibility only; not retrieval-quality evidence",
            "qwen_loaded": True,
            "experiment_config_checksum": experiment.content_checksum,
            "reranker_config_checksum": reranker.content_checksum,
            "query_id": query_id,
            "canonical_ids": [product.canonical_id for product in selected],
            "sample_size": len(selected),
            "batch_sizes": batch_sizes,
            "elapsed_seconds": time.monotonic() - started,
            "rss_before_gib": rss_before / 1024**3,
            "rss_after_gib": process.memory_info().rss / 1024**3,
            "runs": runs,
            "batch_limit": batch_limit,
            "runtime": adapter.describe_runtime(),
        }
        _write_report(output_dir / "report.json", report)
        print(json.dumps(report, sort_keys=True))
        return 0
    except Exception as error:
        _write_report(
            output_dir / "report.json",
            {
                "artifact_kind": "reranker_latency_benchmark_r1",
                "status": "failed",
                "qwen_loaded": True,
                "elapsed_seconds": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def _parse_batch_sizes(value: str) -> list[int]:
    result = [int(item) for item in value.split(",")]
    if result != [1, 2, 4, 8]:
        raise ValueError("latency benchmark fixes batch sizes 1,2,4,8")
    return result


def _ranking(scores: tuple[float, ...], identifiers: tuple[str, ...]) -> list[str]:
    return [
        identifier
        for _, identifier in sorted(zip(scores, identifiers, strict=True), key=lambda item: (-item[0], item[1]))
    ]


def _candidate_sort_key(item: Mapping[str, object]) -> tuple[int, str]:
    ranks = [
        cast(int, rank)
        for rank in (item["text_rank"], item["image_rank"])
        if rank is not None
    ]
    return (min(ranks), cast(str, item["canonical_id"]))


def _process():  # type: ignore[no-untyped-def]
    import psutil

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
