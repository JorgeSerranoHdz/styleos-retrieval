"""Download exactly one approved reranker checkpoint without loading it."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.reranking.config import load_reranker_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker-config", type=Path, required=True)
    args = parser.parse_args()
    config = load_reranker_config(args.reranker_config)
    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError as error:
        raise RuntimeError("huggingface-hub is required for checkpoint setup") from error
    snapshot = Path(
        snapshot_download(
            repo_id=config.model_id,
            revision=config.model_revision,
            cache_dir=str(root / Path(config.checkpoint_cache_dir)),
            local_files_only=False,
        )
    )
    if snapshot != config.checkpoint_path(root) or not (snapshot / "config.json").is_file():
        raise RuntimeError("downloaded reranker checkpoint does not match the frozen revision")
    readiness = {
        "artifact_kind": "reranker_checkpoint_setup_r1",
        "status": "complete",
        "qwen_loaded": False,
        "reranker_config_checksum": config.content_checksum,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "checkpoint_path": str(snapshot),
    }
    _write_json(
        root / Path(config.checkpoint_cache_dir) / "reranker-checkpoint-setup-r1.json",
        readiness,
    )
    print(json.dumps(readiness, sort_keys=True))
    return 0


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.incomplete")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
