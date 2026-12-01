"""Verify the immutable held-out Test surface before any model load."""
from __future__ import annotations

import json
from pathlib import Path

CONFIG = Path("configs/evaluation/hm-menswear-heldout-test-r1.json")
EXPECTED_SYSTEMS = ["text_only", "image_only", "weighted_rrf_alpha_0_80"]

def main() -> None:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    if value.get("state") != "frozen" or value.get("selected_systems") != EXPECTED_SYSTEMS:
        raise ValueError("held-out Test contract is not frozen")
    queries = value.get("queries")
    if not isinstance(queries, list) or len(queries) != 12 or any(
        not isinstance(item, dict)
        or not isinstance(item.get("query_id"), str)
        or not item["query_id"].startswith("test-")
        or not isinstance(item.get("text"), str)
        or not item["text"].strip()
        for item in queries
    ):
        raise ValueError("held-out Test query contract is invalid")
    if len({item["query_id"] for item in queries}) != 12:
        raise ValueError("held-out Test queries are duplicated")
    if value.get("encoder_config_id") != "qwen3-vl-embedding-2b-r3" or value.get("query_instruction") != "Retrieve fashion products relevant to the user's request.":
        raise ValueError("held-out Test encoder contract changed")
    print(json.dumps({"status":"ready","qwen_loaded":False,"query_count":12,"systems":EXPECTED_SYSTEMS}, sort_keys=True))

if __name__ == "__main__":
    main()
