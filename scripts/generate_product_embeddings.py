"""Run or inspect the resumable local product-embedding stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.config import (
        load_embedding_job_config,
        load_encoder_config,
    )
    from styleos.embeddings.generation import (
        embedding_generation_status,
        load_embedding_inputs,
        run_embedding_generation,
    )

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--encoder-config", type=Path, required=True)
    run_parser.add_argument("--job-config", type=Path, required=True)
    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--encoder-config", type=Path, required=True)
    preflight_parser.add_argument("--job-config", type=Path, required=True)
    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "status":
        print(json.dumps(embedding_generation_status(args.output_dir), sort_keys=True))
        return 0

    encoder_config = load_encoder_config(args.encoder_config)
    encoder_config.require_approved()
    job_config = load_embedding_job_config(args.job_config)
    if job_config.encoder_config_id != encoder_config.config_id:
        raise ValueError("job references a different encoder config ID")
    if job_config.encoder_config_checksum != encoder_config.content_checksum:
        raise ValueError("job references a different encoder config checksum")
    if job_config.artifact_mode == "official" and job_config.revision != "r2":
        raise ValueError("legacy official jobs are not executable")
    if job_config.visual_token_budget not in encoder_config.allowed_visual_token_budgets:
        raise ValueError("job visual token budget is not allowed by the encoder")
    paths = job_config.resolve_paths(root)
    inputs = load_embedding_inputs(
        eligible_set_path=paths["eligible_set_path"],
        metadata_documents_path=paths["metadata_documents_path"],
        image_outcomes_path=paths["image_outcomes_path"],
        image_dir=paths["image_dir"],
    )
    if inputs.content_checksum != job_config.expected_input_checksum:
        raise ValueError("job input checksum differs from resolved inputs")
    if args.command == "preflight":
        print(
            json.dumps(
                {
                    "status": "ready",
                    "qwen_loaded": False,
                    "run_id": job_config.run_id,
                    "row_count": len(inputs.records),
                    "input_checksum": inputs.content_checksum,
                    "metadata_variant": job_config.metadata_variant,
                    "visual_token_budget": job_config.visual_token_budget,
                    "output_dir": str(paths["output_dir"]),
                },
                sort_keys=True,
            )
        )
        return 0
    encoder = Qwen3VLEmbeddingAdapter(
        encoder_config,
        batch_size=job_config.batch_size,
        project_root=root,
        visual_token_budget=job_config.visual_token_budget,
    )
    result = run_embedding_generation(
        inputs=inputs,
        encoder=encoder,
        config=job_config,
        output_dir=paths["output_dir"],
    )
    print(
        json.dumps(
            {
                "status": result.status,
                "completed_chunks": result.completed_chunks,
                "total_chunks": result.total_chunks,
                "output_dir": str(result.output_dir),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
