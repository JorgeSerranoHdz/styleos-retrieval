"""Generate the twelve frozen held-out Test query vectors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.config import load_encoder_config
    from styleos.embeddings.contracts import validate_embedding_batch

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--encoder-config", type=Path, required=True)
    parser.add_argument("--test-config", type=Path, required=True)
    args = parser.parse_args()
    contract = json.loads(args.test_config.read_text(encoding="utf-8"))
    encoder_config = load_encoder_config(args.encoder_config)
    queries = contract.get("queries")
    if not isinstance(queries, list) or len(queries) != 12:
        raise ValueError("Test requires twelve frozen queries")
    if contract.get("encoder_config_id") != encoder_config.config_id or contract.get("encoder_config_checksum") != encoder_config.content_checksum:
        raise ValueError("Test and encoder contracts differ")
    ids = [row["query_id"] for row in queries]
    texts = [row["text"] for row in queries]
    output = root / contract["output_dir"]
    if args.command == "preflight":
        print(json.dumps({"status":"ready","qwen_loaded":False,"query_count":12,"output_dir":str(output)}, sort_keys=True))
        return
    encoder = Qwen3VLEmbeddingAdapter(encoder_config, batch_size=1, project_root=root, visual_token_budget=256)
    vectors = validate_embedding_batch(encoder.encode_queries(tuple(texts)), 12)
    output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    np.save(output / "test-queries.f32.npy", np.asarray(vectors, dtype=np.float32))
    (output / "query-ids.json").write_text(json.dumps({"query_ids": ids}, indent=2) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({"status":"complete","query_count":12,"dimension":2048,"encoder_config_checksum":encoder_config.content_checksum,"test_config":contract["config_id"]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status":"complete","query_count":12,"output_dir":str(output)}, sort_keys=True))

if __name__ == "__main__":
    main()
