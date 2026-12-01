"""Generate 256-token product-image vectors for the fixed fusion-pilot sample."""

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
    from styleos.embeddings.text_retrieval_pilot import (
        load_text_pilot_sample,
        load_text_retrieval_pilot_config,
        write_text_pilot_matrix,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-config", type=Path, required=True)
    parser.add_argument("--encoder-config", type=Path, required=True)
    args = parser.parse_args()
    pilot = load_text_retrieval_pilot_config(args.pilot_config)
    pilot.require_frozen()
    encoder_config = load_encoder_config(args.encoder_config)
    encoder_config.require_approved()
    if (
        pilot.encoder_config_id != encoder_config.config_id
        or pilot.encoder_config_checksum != encoder_config.content_checksum
    ):
        raise ValueError("pilot references a different encoder contract")
    paths = pilot.resolve_paths(root)
    rows = load_text_pilot_sample(config=pilot, output_dir=paths["output_dir"])
    row_ids = [str(row["canonical_id"]) for row in rows]
    image_paths = [
        root
        / "data/raw/hm-menswear/catalog-r1/images"
        / f"{canonical_id.removeprefix('hm:')}.jpg"
        for canonical_id in row_ids
    ]
    if not all(path.is_file() for path in image_paths):
        raise FileNotFoundError("fixed fusion sample has a missing image")
    encoder = Qwen3VLEmbeddingAdapter(
        encoder_config, batch_size=1, project_root=root, visual_token_budget=256
    )
    vectors = encoder.encode_product_images(image_paths)
    matrix = write_text_pilot_matrix(
        output_dir=paths["output_dir"],
        artifact_id="product-image-256",
        row_ids=row_ids,
        vectors=vectors,
        lineage={
            "pilot_config_id": pilot.config_id,
            "pilot_config_checksum": pilot.content_checksum,
            "encoder_config_id": encoder_config.config_id,
            "encoder_config_checksum": encoder_config.content_checksum,
            "modality": "product_image",
            "visual_token_budget": 256,
        },
    )
    print(
        json.dumps(
            {"status": "complete", "matrix": matrix["matrix_path"]}, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
