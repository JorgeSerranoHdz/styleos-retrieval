"""Encode one already-resolved query in its own short-lived local process."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.config import load_encoder_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder-config", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_encoder_config(root / args.encoder_config)
    started = time.monotonic()
    encoder = Qwen3VLEmbeddingAdapter(
        config, batch_size=1, project_root=root, visual_token_budget=256
    )
    vector = encoder.encode_queries((args.text,))[0]
    elapsed_seconds = time.monotonic() - started
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "artifact_kind": "single_query_embedding_smoke",
        "encoder_config_checksum": config.content_checksum,
        "text_checksum": "sha256:" + hashlib.sha256(args.text.encode("utf-8")).hexdigest(),
        "dimension": len(vector),
        "elapsed_seconds": elapsed_seconds,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "runtime": encoder.describe_runtime(),
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "qwen_loaded": True, "output": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
