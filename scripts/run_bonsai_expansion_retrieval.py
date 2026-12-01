"""Compare source-bound Bonsai expansion text with raw cultural queries.

The experiment intentionally runs only on the parser's already-spent Development
queries.  It is a transparent qualitative diagnostic: it does not select a
retrieval baseline or reuse the held-out relevance labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np


class ExpansionRetrievalError(ValueError):
    """Raised when the diagnostic's source lineage is not reproducible."""


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


def _load_object(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExpansionRetrievalError(f"cannot read {path.name}") from error
    if not isinstance(payload, dict):
        raise ExpansionRetrievalError(f"{path.name} must contain one object")
    return payload


def _string(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ExpansionRetrievalError(f"{key} is required")
    return value


def _contract(config_path: Path, root: Path) -> tuple[Mapping[str, object], dict[str, Path]]:
    from styleos.configuration import load_frozen_config
    from styleos.embeddings.config import load_embedding_job_config, load_encoder_config

    frozen = load_frozen_config(config_path)
    payload = frozen.payload
    if frozen.config_id != "bonsai2-query-expansion-retrieval-r1" or frozen.state != "frozen":
        raise ExpansionRetrievalError("retrieval diagnostic contract must be frozen r1")
    if payload.get("variants") != ["original", "expanded_r13"]:
        raise ExpansionRetrievalError("comparison variants differ")
    if payload.get("systems") != ["text_only", "image_only", "weighted_rrf_alpha_0_80"]:
        raise ExpansionRetrievalError("retrieval systems differ")
    if payload.get("top_k") != 10 or payload.get("rrf_constant") != 60 or payload.get("image_weight") != 0.8:
        raise ExpansionRetrievalError("ranking bounds differ")
    paths = {
        "expansion_config": root / _string(payload, "expansion_config_path"),
        "expansion_results": root / _string(payload, "expansion_results_path"),
        "job": root / _string(payload, "product_job_config_path"),
        "encoder": root / _string(payload, "encoder_config_path"),
        "output": root / _string(payload, "output_dir"),
    }
    expansion = load_frozen_config(paths["expansion_config"])
    if expansion.content_checksum != payload.get("expansion_config_checksum"):
        raise ExpansionRetrievalError("expansion config lineage differs")
    job = load_embedding_job_config(paths["job"])
    if job.content_checksum != payload.get("product_job_config_checksum"):
        raise ExpansionRetrievalError("product job lineage differs")
    encoder = load_encoder_config(paths["encoder"])
    if encoder.content_checksum != payload.get("encoder_config_checksum"):
        raise ExpansionRetrievalError("encoder lineage differs")
    if job.encoder_config_id != encoder.config_id or job.encoder_config_checksum != encoder.content_checksum:
        raise ExpansionRetrievalError("product and query encoder contracts differ")
    return payload, paths


def _rows(paths: Mapping[str, Path], contract: Mapping[str, object]) -> tuple[dict[str, str], ...]:
    result = _load_object(paths["expansion_results"])
    if result.get("status") != "complete" or result.get("config_checksum") != contract.get("expansion_config_checksum"):
        raise ExpansionRetrievalError("r13 result lineage differs")
    values = result.get("rows")
    if not isinstance(values, list) or len(values) != 14:
        raise ExpansionRetrievalError("r13 result must contain fourteen Development rows")
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, Mapping):
            raise ExpansionRetrievalError("r13 row is malformed")
        query_id = _string(value, "query_id")
        original = _string(value, "text")
        brief = _string(value, "brief")
        expanded = _string(value, "retrieval_text")
        if value.get("validation_error") is not None or query_id in seen:
            raise ExpansionRetrievalError("r13 row is invalid or duplicated")
        if expanded != f"{original}\n{brief}":
            raise ExpansionRetrievalError("expanded query does not retain its original text")
        seen.add(query_id)
        rows.append({"query_id": query_id, "original": original, "brief": brief, "expanded": expanded})
    return tuple(rows)


def _preflight(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices

    rows = _rows(paths, contract)
    job = load_embedding_job_config(paths["job"])
    matrices = load_completed_product_matrices(job.resolve_paths(root)["output_dir"], job_config=job)
    return {
        "status": "ready",
        "qwen_loaded": False,
        "query_count": len(rows),
        "vector_count": len(rows) * 2,
        "product_count": len(matrices.canonical_ids),
        "systems": contract["systems"],
        "output_dir": str(paths["output"]),
    }


def _vectorize(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter
    from styleos.embeddings.config import load_encoder_config
    from styleos.embeddings.contracts import validate_embedding_batch

    output = paths["output"]
    if (output / "query-vectors.f32.npy").exists() or (output / "query-manifest.json").exists():
        raise ExpansionRetrievalError("query-vector evidence already exists; refusing to overwrite")
    rows = _rows(paths, contract)
    encoder = load_encoder_config(paths["encoder"])
    texts = tuple(row["original"] for row in rows) + tuple(row["expanded"] for row in rows)
    adapter = Qwen3VLEmbeddingAdapter(encoder, batch_size=1, project_root=root, visual_token_budget=256)
    vectors = np.asarray(validate_embedding_batch(adapter.encode_queries(texts), len(texts)), dtype=np.float32)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "query-vectors.f32.npy", vectors)
    _write_json(output / "query-manifest.json", {
        "artifact_kind": "bonsai_expansion_retrieval_query_vectors",
        "status": "complete",
        "diagnostic_config_checksum": _checksum(Path(__file__).resolve().parents[1] / "configs/evaluation/bonsai2-query-expansion-retrieval-r1.json"),
        "expansion_config_checksum": contract["expansion_config_checksum"],
        "encoder_config_checksum": encoder.content_checksum,
        "query_count": len(rows),
        "vector_count": len(texts),
        "dimension": int(vectors.shape[1]),
        "variants": ["original", "expanded_r13"],
        "row_order": [row["query_id"] for row in rows],
        "runtime": adapter.describe_runtime(),
        "artifacts": {"query-vectors.f32.npy": _checksum(output / "query-vectors.f32.npy")},
    })
    return {"status": "complete", "qwen_loaded": True, "vector_count": len(texts), "output_dir": str(output)}


def _stable_order(scores: np.ndarray, identifiers: tuple[str, ...]) -> np.ndarray:
    if not bool(np.isfinite(scores).all()):
        raise ExpansionRetrievalError("scores contain non-finite values")
    return np.lexsort((np.asarray(identifiers, dtype=str), -scores))


def _rank(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.retrieval.full_catalog_fusion import load_completed_product_matrices

    output = paths["output"]
    vectors_path = output / "query-vectors.f32.npy"
    manifest_path = output / "query-manifest.json"
    if not vectors_path.is_file() or not manifest_path.is_file():
        raise ExpansionRetrievalError("query vectors are incomplete")
    manifest = _load_object(manifest_path)
    rows = _rows(paths, contract)
    if manifest.get("status") != "complete" or manifest.get("query_count") != len(rows) or manifest.get("vector_count") != len(rows) * 2:
        raise ExpansionRetrievalError("query-vector manifest differs")
    vectors = np.load(vectors_path)
    if vectors.shape != (len(rows) * 2, 2048) or vectors.dtype != np.dtype("float32") or not bool(np.isfinite(vectors).all()):
        raise ExpansionRetrievalError("query vectors differ")
    norms = np.linalg.vector_norm(vectors, axis=1)
    if not bool(np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4)):
        raise ExpansionRetrievalError("query vectors are not L2-normalized")
    job = load_embedding_job_config(paths["job"])
    matrices = load_completed_product_matrices(job.resolve_paths(root)["output_dir"], job_config=job)
    identifiers = matrices.canonical_ids
    rankings: list[dict[str, object]] = []
    top_k = cast(int, contract["top_k"])
    image_weight = cast(float, contract["image_weight"])
    rrf_constant = cast(int, contract["rrf_constant"])
    for variant, offset in (("original", 0), ("expanded_r13", len(rows))):
        for index, row in enumerate(rows):
            vector = vectors[offset + index]
            text_scores = np.asarray(matrices.text @ vector, dtype=np.float64)
            image_scores = np.asarray(matrices.image @ vector, dtype=np.float64)
            text_order = _stable_order(text_scores, identifiers)
            image_order = _stable_order(image_scores, identifiers)
            text_ranks = np.empty(len(identifiers), dtype=np.int64)
            image_ranks = np.empty(len(identifiers), dtype=np.int64)
            text_ranks[text_order] = np.arange(1, len(identifiers) + 1, dtype=np.int64)
            image_ranks[image_order] = np.arange(1, len(identifiers) + 1, dtype=np.int64)
            rrf_scores = image_weight / (rrf_constant + image_ranks) + (1.0 - image_weight) / (rrf_constant + text_ranks)
            systems = {
                "text_only": text_order,
                "image_only": image_order,
                "weighted_rrf_alpha_0_80": _stable_order(rrf_scores, identifiers),
            }
            for system, order in systems.items():
                rankings.append({"query_id": row["query_id"], "variant": variant, "system": system, "canonical_ids": [identifiers[int(position)] for position in order[:top_k]]})
    artifact = {
        "artifact_kind": "bonsai_expansion_retrieval_rankings",
        "status": "complete",
        "diagnostic_config_checksum": _checksum(Path(__file__).resolve().parents[1] / "configs/evaluation/bonsai2-query-expansion-retrieval-r1.json"),
        "query_vector_manifest_checksum": _checksum(manifest_path),
        "product_generation_signature": matrices.generation_signature,
        "product_count": len(identifiers),
        "query_count": len(rows),
        "variants": contract["variants"],
        "systems": contract["systems"],
        "top_k": top_k,
        "rankings": rankings,
    }
    _write_json(output / "rankings.json", artifact)
    return {"status": "complete", "qwen_loaded": False, "ranking_count": len(rankings), "ranking_path": str(output / "rankings.json")}


def _inspection(contract: Mapping[str, object], paths: Mapping[str, Path], root: Path) -> dict[str, object]:
    from styleos.embeddings.config import load_embedding_job_config
    from styleos.embeddings.generation import load_embedding_inputs

    rankings = _load_object(paths["output"] / "rankings.json")
    rows = _rows(paths, contract)
    ranking_rows = rankings.get("rankings")
    if rankings.get("status") != "complete" or not isinstance(ranking_rows, list) or len(ranking_rows) != len(rows) * 2 * 3:
        raise ExpansionRetrievalError("ranking artifact differs")
    job = load_embedding_job_config(paths["job"])
    inputs = load_embedding_inputs(
        eligible_set_path=job.resolve_paths(root)["eligible_set_path"],
        metadata_documents_path=job.resolve_paths(root)["metadata_documents_path"],
        image_outcomes_path=job.resolve_paths(root)["image_outcomes_path"],
        image_dir=job.resolve_paths(root)["image_dir"],
    )
    image_paths = {record.canonical_id: record.image_path for record in inputs.records}
    if len(image_paths) != 12109:
        raise ExpansionRetrievalError("catalog input count differs")
    ranking_by_key: dict[tuple[str, str, str], list[str]] = {}
    for value in ranking_rows:
        if not isinstance(value, Mapping):
            raise ExpansionRetrievalError("ranking row is malformed")
        key = (_string(value, "query_id"), _string(value, "variant"), _string(value, "system"))
        ids = value.get("canonical_ids")
        if key in ranking_by_key or not isinstance(ids, list) or len(ids) != 10 or not all(isinstance(item, str) for item in ids):
            raise ExpansionRetrievalError("ranking row differs")
        ranking_by_key[key] = cast(list[str], ids)
    rendered_rows: list[dict[str, object]] = []
    for row in rows:
        variants: dict[str, object] = {}
        for variant in cast(list[str], contract["variants"]):
            systems: dict[str, object] = {}
            for system in cast(list[str], contract["systems"]):
                ids = ranking_by_key[(row["query_id"], variant, system)]
                systems[system] = [
                    {"canonical_id": identifier, "image_path": os.path.relpath(image_paths[identifier], paths["output"])}
                    for identifier in ids
                ]
            variants[variant] = systems
        rendered_rows.append({**row, "variants": variants})
    rendered = json.dumps(rendered_rows, ensure_ascii=False).replace("</", "<\\/")
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>StyleOS · expanded-query retrieval diagnostic</title><style>:root{{font-family:ui-sans-serif,system-ui,sans-serif;color:#171713;background:#f5f5f0}}body{{margin:0}}main{{max-width:1440px;margin:auto;padding:32px 20px 64px}}h1{{margin:0 0 8px}}p{{line-height:1.45}}.muted{{color:#62625c}}.card{{background:#fff;border-radius:18px;padding:20px;margin-top:20px;box-shadow:0 5px 24px #00000012}}select{{font:inherit;padding:9px;border:1px solid #bbb;border-radius:9px;background:#fff}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:18px}}.query{{font-weight:650;font-size:18px}}.brief{{background:#f3f3ee;padding:12px;border-radius:10px}}.products{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}}figure{{margin:0}}img{{width:100%;aspect-ratio:3/4;object-fit:cover;background:#e8e8e2;border-radius:9px}}figcaption{{font-size:11px;overflow-wrap:anywhere;margin-top:4px;color:#61615b}}@media(max-width:800px){{.grid{{grid-template-columns:1fr}}.products{{grid-template-columns:repeat(3,minmax(0,1fr))}}}}</style></head><body><main><h1>Expanded-query retrieval diagnostic</h1><p class="muted">Same catalogue, encoder and ranking system. Left is the raw user query; right adds Bonsai r13's exact brief. This is an unblinded Development inspection, not relevance evidence or a baseline decision.</p><section class="card"><label>Query <select id="query"></select></label> <label>Retrieval view <select id="system"><option value="text_only">Text only · current strongest Test endpoint</option><option value="image_only">Image only</option><option value="weighted_rrf_alpha_0_80">Historical weighted RRF · 80% image</option></select></label><p class="query" id="raw"></p><p class="brief" id="brief"></p><div class="grid"><section><h2>Original query</h2><div class="products" id="original"></div></section><section><h2>Original + r13 brief</h2><div class="products" id="expanded"></div></section></div></section></main><script>const rows={rendered};const q=document.querySelector('#query'),s=document.querySelector('#system');rows.forEach((r,i)=>q.add(new Option(`${{i+1}} · ${{r.query_id}}`,i)));function cards(id,items){{const target=document.querySelector(id);target.replaceChildren(...items.map(item=>{{const f=document.createElement('figure'),im=document.createElement('img'),c=document.createElement('figcaption');im.src=item.image_path;im.alt='H&M product';im.loading='eager';c.textContent=item.canonical_id;f.append(im,c);return f;}}));}}function render(){{const row=rows[Number(q.value)],system=s.value;document.querySelector('#raw').textContent=row.original;document.querySelector('#brief').textContent=`Bonsai r13 brief: ${{row.brief}}`;cards('#original',row.variants.original[system]);cards('#expanded',row.variants.expanded_r13[system]);}}q.onchange=render;s.onchange=render;render();</script></body></html>'''
    destination = paths["output"] / "inspection.html"
    destination.write_text(page, encoding="utf-8")
    _write_json(paths["output"] / "inspection-manifest.json", {
        "artifact_kind": "bonsai_expansion_retrieval_inspection",
        "status": "complete",
        "ranking_checksum": _checksum(paths["output"] / "rankings.json"),
        "query_count": len(rows),
        "default_system": "text_only",
        "inspection": str(destination),
    })
    return {"status": "complete", "qwen_loaded": False, "inspection": str(destination)}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "vectorize", "rank", "prepare-inspection"))
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation/bonsai2-query-expansion-retrieval-r1.json"))
    args = parser.parse_args()
    contract, paths = _contract(root / args.config, root)
    if args.command == "preflight":
        result = _preflight(contract, paths, root)
    elif args.command == "vectorize":
        result = _vectorize(contract, paths, root)
    elif args.command == "rank":
        result = _rank(contract, paths, root)
    else:
        result = _inspection(contract, paths, root)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
