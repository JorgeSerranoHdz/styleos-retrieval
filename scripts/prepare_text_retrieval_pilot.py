"""Prepare the frozen-input artifacts for the H&M text retrieval pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _main() -> int:
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "src"))
    from styleos.embeddings.text_retrieval_pilot import (
        load_text_retrieval_pilot_config,
        select_text_pilot_products,
        write_text_pilot_sample,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-config", type=Path, required=True)
    args = parser.parse_args()
    config = load_text_retrieval_pilot_config(args.pilot_config)
    paths = config.resolve_paths(root)
    products = select_text_pilot_products(config=config, paths=paths)
    manifest = write_text_pilot_sample(
        config=config, products=products, output_dir=paths["output_dir"]
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
