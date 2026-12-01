"""Download the pinned query-parser checkpoint in an explicit, separate step."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.query_parsing import (
        checkpoint_is_complete,
        checkpoint_path,
        load_benchmark_config,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evaluation/qwen35-query-parser-benchmark-r5.json"),
    )
    args = parser.parse_args()
    config = load_benchmark_config(root / args.config)
    snapshot = checkpoint_path(config, root)
    if checkpoint_is_complete(config, root):
        print(json.dumps({"status": "already_present", "checkpoint_path": str(snapshot)}, sort_keys=True))
        return 0
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(json.dumps({"status": "blocked", "error": "huggingface-hub is not installed"}))
        return 2
    downloaded = snapshot_download(
        repo_id=str(config.payload["model_id"]),
        revision=str(config.payload["model_revision"]),
        cache_dir=str(root / str(config.payload["checkpoint_cache_dir"])),
        force_download=snapshot.is_dir(),
    )
    if Path(downloaded).resolve() != snapshot.resolve() or not checkpoint_is_complete(config, root):
        print(json.dumps({"status": "blocked", "error": "download path differs from pinned snapshot"}))
        return 2
    print(json.dumps({"status": "complete", "checkpoint_path": str(snapshot)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
