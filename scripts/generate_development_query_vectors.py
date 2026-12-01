"""Preflight, run or inspect the full-catalog Development query vector stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.config import load_encoder_config
    from styleos.embeddings.development_queries import (
        development_query_status,
        generate_development_queries,
        load_completed_development_queries,
        load_development_query_config,
        pending_generated_query_ids,
        preflight_development_queries,
    )

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        command = commands.add_parser(name)
        command.add_argument("--encoder-config", type=Path, required=True)
        command.add_argument("--query-config", type=Path, required=True)
    status = commands.add_parser("status")
    status.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "status":
        print(json.dumps(development_query_status(args.output_dir), sort_keys=True))
        return 0

    config = load_development_query_config(args.query_config)
    encoder_config = load_encoder_config(args.encoder_config)
    if config.encoder_config_id != encoder_config.config_id:
        raise ValueError("query config references a different encoder ID")
    if config.encoder_config_checksum != encoder_config.content_checksum:
        raise ValueError("query config references a different encoder checksum")
    preflight = preflight_development_queries(config=config, root=root)
    if args.command == "preflight":
        print(json.dumps(preflight, sort_keys=True))
        return 0

    output_dir = config.resolve_paths(root)["output_dir"]
    pending = pending_generated_query_ids(config=config, output_dir=output_dir)
    if not pending:
        completed = load_completed_development_queries(config=config, output_dir=output_dir)
        print(
            json.dumps(
                {
                    "status": "complete",
                    "qwen_loaded": False,
                    "development_query_count": len(completed.query_ids),
                    "output_dir": str(output_dir),
                },
                sort_keys=True,
            )
        )
        return 0
    encoder = Qwen3VLEmbeddingAdapter(
        encoder_config, batch_size=1, project_root=root, visual_token_budget=256
    )
    result = generate_development_queries(
        config=config, encoder=encoder, root=root, output_dir=output_dir
    )
    print(
        json.dumps(
            {
                "status": result.status,
                "completed_generated_queries": result.completed_generated_queries,
                "total_generated_queries": result.total_generated_queries,
                "output_dir": str(result.output_dir),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
