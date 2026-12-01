"""Run the approved bounded product-text retrieval pilot on local Qwen."""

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
        build_text_pilot_judgment_pool,
        encode_text_pilot_inputs,
        evaluate_text_pilot_vectors,
        load_text_pilot_sample,
        load_text_retrieval_pilot_config,
        write_text_pilot_annotation_html,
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
    encoder = Qwen3VLEmbeddingAdapter(encoder_config, batch_size=1, project_root=root)
    product_vectors, query_vectors = encode_text_pilot_inputs(
        config=pilot, rows=rows, encoder=encoder
    )
    rankings, report = evaluate_text_pilot_vectors(
        config=pilot,
        rows=rows,
        product_vectors=product_vectors,
        query_vectors=query_vectors,
    )
    lineage = {
        "pilot_config_id": pilot.config_id,
        "pilot_config_checksum": pilot.content_checksum,
        "condition": "product_text_to_query_text",
        "encoder_config_id": encoder_config.config_id,
        "encoder_config_checksum": encoder_config.content_checksum,
    }
    write_text_pilot_matrix(
        output_dir=paths["output_dir"],
        artifact_id="product-text",
        row_ids=[str(row["canonical_id"]) for row in rows],
        vectors=product_vectors,
        lineage=lineage | {"modality": "product_text"},
    )
    write_text_pilot_matrix(
        output_dir=paths["output_dir"],
        artifact_id="queries",
        row_ids=[query.query_id for query in pilot.queries],
        vectors=query_vectors,
        lineage=lineage | {"modality": "query"},
    )
    pool = build_text_pilot_judgment_pool(config=pilot, rows=rows, rankings=rankings)
    _atomic_write(paths["output_dir"] / "rankings.json", rankings)
    _atomic_write(paths["output_dir"] / "structural-report.json", report)
    _atomic_write(paths["output_dir"] / "judgment-pool.json", pool)
    write_text_pilot_annotation_html(paths["output_dir"] / "annotation.html", pool)
    print(
        json.dumps(
            {
                "status": "complete",
                "product_text_count": len(rows),
                "query_count": len(pilot.queries),
                "structural_report": str(
                    paths["output_dir"] / "structural-report.json"
                ),
            },
            sort_keys=True,
        )
    )
    return 0


def _atomic_write(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(_main())
