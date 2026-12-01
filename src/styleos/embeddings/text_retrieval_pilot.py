"""Frozen-input preparation for the bounded H&M product-text retrieval pilot."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from array import array
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import cast

from styleos.catalog.contracts import CanonicalProduct
from styleos.catalog.metadata import render_metadata_variant
from styleos.configuration import FrozenConfig, load_frozen_config
from styleos.embeddings.contracts import EncoderAdapter, validate_embedding_batch

_FLOAT_SIZE = 4


class TextRetrievalPilotError(ValueError):
    """Raised when the text-only pilot could not remain reproducible."""


@dataclass(frozen=True, slots=True)
class TextPilotQuery:
    """One query and, when possible, source-metadata relevance constraints."""

    query_id: str
    evaluation_kind: str
    text: str
    constraints: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not self.query_id.strip() or not self.text.strip():
            raise TextRetrievalPilotError("query identity and text must be non-empty")
        if self.evaluation_kind not in {"structural", "judged"}:
            raise TextRetrievalPilotError("query evaluation_kind is invalid")
        if self.evaluation_kind == "structural" and not self.constraints:
            raise TextRetrievalPilotError("structural query requires constraints")
        if self.evaluation_kind == "judged" and self.constraints:
            raise TextRetrievalPilotError("judged query cannot contain constraints")
        object.__setattr__(
            self, "constraints", MappingProxyType(dict(self.constraints))
        )


@dataclass(frozen=True, slots=True)
class TextRetrievalPilotConfig:
    """Draft or frozen contract for one text-only retrieval characterization."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    encoder_config_id: str
    encoder_config_checksum: str
    catalog_path: PurePosixPath
    retrieval_set_path: PurePosixPath
    output_dir: PurePosixPath
    metadata_variant: str
    sample_quotas: Mapping[str, int]
    sample_seed: str
    queries: tuple[TextPilotQuery, ...]
    top_k: int
    maximum_judgment_pairs: int
    bootstrap_resamples: int
    bootstrap_seed: int

    def __post_init__(self) -> None:
        if self.schema_version != "1" or self.revision != "r1":
            raise TextRetrievalPilotError("pilot schema or revision is invalid")
        if self.state not in {"draft", "frozen"}:
            raise TextRetrievalPilotError("pilot state is invalid")
        if self.metadata_variant != "compact_core":
            raise TextRetrievalPilotError(
                "pilot must use the approved compact_core document"
            )
        if not self.encoder_config_id.strip() or not self.sample_seed.strip():
            raise TextRetrievalPilotError("pilot identity is incomplete")
        if sum(self.sample_quotas.values()) != 600 or any(
            value < 1 for value in self.sample_quotas.values()
        ):
            raise TextRetrievalPilotError(
                "pilot requires exactly 600 positive sample quotas"
            )
        if len(self.queries) != 16:
            raise TextRetrievalPilotError("pilot requires sixteen fixed queries")
        if len({query.query_id for query in self.queries}) != len(self.queries):
            raise TextRetrievalPilotError("pilot query IDs must be unique")
        if sum(query.evaluation_kind == "structural" for query in self.queries) != 8:
            raise TextRetrievalPilotError("pilot requires eight structural queries")
        if sum(query.evaluation_kind == "judged" for query in self.queries) != 8:
            raise TextRetrievalPilotError("pilot requires eight judged queries")
        if self.top_k != 10 or self.maximum_judgment_pairs != 80:
            raise TextRetrievalPilotError("pilot ranking and human-load bounds changed")
        if self.bootstrap_resamples != 10_000:
            raise TextRetrievalPilotError("pilot bootstrap contract changed")
        object.__setattr__(
            self, "sample_quotas", MappingProxyType(dict(self.sample_quotas))
        )

    def require_frozen(self) -> None:
        if self.state != "frozen":
            raise TextRetrievalPilotError("execution requires an approved frozen pilot")

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                "catalog_path": root / Path(str(self.catalog_path)),
                "retrieval_set_path": root / Path(str(self.retrieval_set_path)),
                "output_dir": root / Path(str(self.output_dir)),
            }
        )

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> TextRetrievalPilotConfig:
        payload = config.payload
        raw_quotas = _mapping(payload, "sample_quotas")
        quotas = {key: _integer_value(value, key) for key, value in raw_quotas.items()}
        raw_queries = payload.get("queries")
        if not isinstance(raw_queries, Sequence) or isinstance(
            raw_queries, (str, bytes)
        ):
            raise TextRetrievalPilotError("queries must be a list")
        queries: list[TextPilotQuery] = []
        for raw in raw_queries:
            if not isinstance(raw, Mapping):
                raise TextRetrievalPilotError("query must be an object")
            raw_constraints = raw.get("constraints", {})
            if not isinstance(raw_constraints, Mapping):
                raise TextRetrievalPilotError("query constraints must be an object")
            constraints: dict[str, tuple[str, ...]] = {}
            for field, values in raw_constraints.items():
                if (
                    not isinstance(field, str)
                    or not isinstance(values, Sequence)
                    or isinstance(values, (str, bytes))
                ):
                    raise TextRetrievalPilotError("query constraint is malformed")
                if not all(isinstance(value, str) and value for value in values):
                    raise TextRetrievalPilotError(
                        "query constraint values are malformed"
                    )
                constraints[field] = tuple(values)
            queries.append(
                TextPilotQuery(
                    query_id=_string(raw, "query_id"),
                    evaluation_kind=_string(raw, "evaluation_kind"),
                    text=_string(raw, "text"),
                    constraints=constraints,
                )
            )
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            encoder_config_id=_string(payload, "encoder_config_id"),
            encoder_config_checksum=_string(payload, "encoder_config_checksum"),
            catalog_path=PurePosixPath(_string(payload, "catalog_path")),
            retrieval_set_path=PurePosixPath(_string(payload, "retrieval_set_path")),
            output_dir=PurePosixPath(_string(payload, "output_dir")),
            metadata_variant=_string(payload, "metadata_variant"),
            sample_quotas=quotas,
            sample_seed=_string(payload, "sample_seed"),
            queries=tuple(queries),
            top_k=_integer(payload, "top_k"),
            maximum_judgment_pairs=_integer(payload, "maximum_judgment_pairs"),
            bootstrap_resamples=_integer(payload, "bootstrap_resamples"),
            bootstrap_seed=_integer(payload, "bootstrap_seed"),
        )


def load_text_retrieval_pilot_config(path: Path) -> TextRetrievalPilotConfig:
    """Load the checksum-protected text pilot contract."""

    return TextRetrievalPilotConfig.from_frozen(load_frozen_config(path))


def select_text_pilot_products(
    *, config: TextRetrievalPilotConfig, paths: Mapping[str, Path]
) -> tuple[CanonicalProduct, ...]:
    """Select one representative colorway per product code under fixed quotas."""

    admitted_ids = _load_retrieval_ids(paths["retrieval_set_path"])
    products = tuple(
        CanonicalProduct(**json.loads(line))
        for line in paths["catalog_path"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    by_stratum_code: dict[str, dict[str, CanonicalProduct]] = defaultdict(dict)
    for product in products:
        if product.canonical_id not in admitted_ids:
            continue
        stratum = _stratum_for(product)
        if stratum not in config.sample_quotas:
            continue
        previous = by_stratum_code[stratum].get(product.product_code)
        if previous is None or _sample_key(config.sample_seed, product) < _sample_key(
            config.sample_seed, previous
        ):
            by_stratum_code[stratum][product.product_code] = product

    selected: list[CanonicalProduct] = []
    selected_codes: set[str] = set()
    for stratum, quota in config.sample_quotas.items():
        candidates = sorted(
            by_stratum_code[stratum].values(),
            key=lambda product: _sample_key(config.sample_seed, product),
        )
        available = [
            product
            for product in candidates
            if product.product_code not in selected_codes
        ]
        if len(available) < quota:
            raise TextRetrievalPilotError(
                f"stratum {stratum} cannot supply the requested {quota} products"
            )
        selected.extend(available[:quota])
        selected_codes.update(product.product_code for product in available[:quota])
    if (
        len(selected) != 600
        or len({product.canonical_id for product in selected}) != 600
        or len(selected_codes) != 600
    ):
        raise TextRetrievalPilotError(
            "pilot sample must contain 600 unique products and product codes"
        )
    return tuple(selected)


def write_text_pilot_sample(
    *,
    config: TextRetrievalPilotConfig,
    products: Sequence[CanonicalProduct],
    output_dir: Path,
) -> dict[str, object]:
    """Write the exact source-derived text inputs without loading the encoder."""

    rows = []
    for product in products:
        document = render_metadata_variant(product, config.metadata_variant)
        rows.append(
            {
                "canonical_id": product.canonical_id,
                "product_code": product.product_code,
                "stratum": _stratum_for(product),
                "source_attributes": {
                    "product_type_name": product.product_type_name,
                    "product_group_name": product.product_group_name,
                    "colour_group_name": product.colour_group_name,
                    "perceived_colour_value_name": product.perceived_colour_value_name,
                    "perceived_colour_master_name": product.perceived_colour_master_name,
                },
                "document": document.document,
                "document_checksum": document.checksum,
            }
        )
    content = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    )
    manifest = {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_sample",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "metadata_variant": config.metadata_variant,
        "product_count": len(rows),
        "sample_checksum": _checksum(content),
        "stratum_counts": {
            stratum: sum(row["stratum"] == stratum for row in rows)
            for stratum in config.sample_quotas
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(output_dir / "sample.jsonl", content)
    _atomic_write(
        output_dir / "sample-manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return manifest


def load_text_pilot_sample(
    *, config: TextRetrievalPilotConfig, output_dir: Path
) -> tuple[Mapping[str, object], ...]:
    """Load the prepared input artifact and reject stale or malformed rows."""

    manifest = json.loads(
        (output_dir / "sample-manifest.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(manifest, dict)
        or manifest.get("pilot_config_id") != config.config_id
        or manifest.get("pilot_config_checksum") != config.content_checksum
        or manifest.get("metadata_variant") != config.metadata_variant
        or manifest.get("product_count") != 600
    ):
        raise TextRetrievalPilotError("prepared text pilot sample has wrong lineage")
    content = (output_dir / "sample.jsonl").read_text(encoding="utf-8")
    if manifest.get("sample_checksum") != _checksum(content):
        raise TextRetrievalPilotError("prepared text pilot sample checksum differs")
    rows: list[Mapping[str, object]] = []
    seen_ids: set[str] = set()
    for line in content.splitlines():
        raw = json.loads(line)
        if not isinstance(raw, Mapping):
            raise TextRetrievalPilotError("prepared sample row is malformed")
        canonical_id = raw.get("canonical_id")
        document = raw.get("document")
        attributes = raw.get("source_attributes")
        if (
            not isinstance(canonical_id, str)
            or not canonical_id
            or canonical_id in seen_ids
            or not isinstance(document, str)
            or not document
            or "Department:" in document
            or not isinstance(attributes, Mapping)
        ):
            raise TextRetrievalPilotError("prepared sample row is invalid")
        seen_ids.add(canonical_id)
        rows.append(raw)
    if len(rows) != 600:
        raise TextRetrievalPilotError("prepared sample must contain 600 rows")
    return tuple(rows)


def run_text_retrieval_pilot(
    *,
    config: TextRetrievalPilotConfig,
    rows: Sequence[Mapping[str, object]],
    encoder: EncoderAdapter,
) -> tuple[dict[str, object], dict[str, object]]:
    """Encode and rank the approved text-only input with source-scored metrics.

    Human use-case queries are returned as rankings but intentionally not converted
    into pseudo-labels.  Their quality is assessed later from the bounded top-10
    human judgments.
    """

    config.require_frozen()
    if len(rows) != 600:
        raise TextRetrievalPilotError("text pilot requires the complete 600-row sample")
    product_vectors, query_vectors = encode_text_pilot_inputs(
        config=config, rows=rows, encoder=encoder
    )
    return evaluate_text_pilot_vectors(
        config=config,
        rows=rows,
        product_vectors=product_vectors,
        query_vectors=query_vectors,
    )


def encode_text_pilot_inputs(
    *,
    config: TextRetrievalPilotConfig,
    rows: Sequence[Mapping[str, object]],
    encoder: EncoderAdapter,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Encode the fixed product documents and queries, retaining validated vectors."""

    config.require_frozen()
    if len(rows) != 600:
        raise TextRetrievalPilotError("text pilot requires the complete 600-row sample")
    documents = tuple(_row_string(row, "document") for row in rows)
    query_texts = tuple(query.text for query in config.queries)
    product_vectors = validate_embedding_batch(
        encoder.encode_product_texts(documents), len(documents)
    )
    query_vectors = validate_embedding_batch(
        encoder.encode_queries(query_texts), len(query_texts)
    )
    return product_vectors, query_vectors


def evaluate_text_pilot_vectors(
    *,
    config: TextRetrievalPilotConfig,
    rows: Sequence[Mapping[str, object]],
    product_vectors: Sequence[Sequence[float]],
    query_vectors: Sequence[Sequence[float]],
) -> tuple[dict[str, object], dict[str, object]]:
    """Rank previously encoded text vectors and calculate source-only metrics."""

    config.require_frozen()
    if len(rows) != 600:
        raise TextRetrievalPilotError("text pilot requires the complete 600-row sample")
    product_vectors = validate_embedding_batch(product_vectors, len(rows))
    query_vectors = validate_embedding_batch(query_vectors, len(config.queries))
    product_ids = tuple(_row_string(row, "canonical_id") for row in rows)
    rankings: list[dict[str, object]] = []
    structural_metrics: dict[str, dict[str, float]] = {}
    for query, vector in zip(config.queries, query_vectors, strict=True):
        ranked_positions = sorted(
            range(len(product_ids)),
            key=lambda position: _cosine(vector, product_vectors[position]),
            reverse=True,
        )[: config.top_k]
        ranked_ids = [product_ids[position] for position in ranked_positions]
        rankings.append(
            {
                "query_id": query.query_id,
                "evaluation_kind": query.evaluation_kind,
                "query_text": query.text,
                "canonical_ids": ranked_ids,
            }
        )
        if query.evaluation_kind == "structural":
            relevant = [
                _matches_constraints(rows[position], query.constraints)
                for position in ranked_positions
            ]
            total_relevant = sum(
                _matches_constraints(row, query.constraints) for row in rows
            )
            structural_metrics[query.query_id] = {
                "precision_at_10": sum(relevant) / config.top_k,
                "recall_at_10": sum(relevant) / total_relevant
                if total_relevant
                else 0.0,
                "ndcg_at_10": _binary_ndcg(relevant, total_relevant, config.top_k),
            }
    report = {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_structural_report",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "condition": "product_text_to_query_text",
        "structural_query_count": len(structural_metrics),
        "aggregate": {
            metric: sum(values[metric] for values in structural_metrics.values())
            / len(structural_metrics)
            for metric in ("precision_at_10", "recall_at_10", "ndcg_at_10")
        },
        "per_query": structural_metrics,
        "human_judgment_pairs_required": config.maximum_judgment_pairs,
    }
    rankings_artifact = {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_rankings",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "condition": "product_text_to_query_text",
        "top_k": config.top_k,
        "rankings": rankings,
    }
    return rankings_artifact, report


def write_text_pilot_matrix(
    *,
    output_dir: Path,
    artifact_id: str,
    row_ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    lineage: Mapping[str, object],
) -> dict[str, object]:
    """Publish one checksummed little-endian matrix for pilot fusion reuse."""

    validated = validate_embedding_batch(vectors, len(row_ids))
    if not row_ids or len(set(row_ids)) != len(row_ids):
        raise TextRetrievalPilotError("matrix row IDs must be non-empty and unique")
    matrix_dir = output_dir / "matrices"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = matrix_dir / f"{artifact_id}.f32"
    temporary = matrix_path.with_suffix(matrix_path.suffix + ".incomplete")
    values = array("f", (value for vector in validated for value in vector))
    if sys.byteorder != "little":
        values.byteswap()
    with temporary.open("wb") as handle:
        values.tofile(handle)
        handle.flush()
        os.fsync(handle.fileno())
    matrix_checksum = _file_checksum(temporary)
    expected_bytes = len(row_ids) * len(validated[0]) * _FLOAT_SIZE
    if temporary.stat().st_size != expected_bytes:
        raise TextRetrievalPilotError("matrix byte size is inconsistent")
    temporary.replace(matrix_path)
    manifest = {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_matrix",
        "artifact_id": artifact_id,
        "row_ids": list(row_ids),
        "row_count": len(row_ids),
        "dimension": len(validated[0]),
        "dtype": "float32-le",
        "matrix_path": matrix_path.name,
        "matrix_checksum": matrix_checksum,
        "lineage": dict(lineage),
    }
    _atomic_write(
        matrix_dir / f"{artifact_id}.json",
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return manifest


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def build_text_pilot_judgment_pool(
    *,
    config: TextRetrievalPilotConfig,
    rows: Sequence[Mapping[str, object]],
    rankings: Mapping[str, object],
) -> dict[str, object]:
    """Expose only the judged-query top-10 results for blinded human grading."""

    raw_rankings = rankings.get("rankings")
    if not isinstance(raw_rankings, Sequence) or isinstance(raw_rankings, (str, bytes)):
        raise TextRetrievalPilotError("pilot rankings are malformed")
    by_id = {_row_string(row, "canonical_id"): row for row in rows}
    judged_ids = {
        query.query_id for query in config.queries if query.evaluation_kind == "judged"
    }
    pool_rows: list[dict[str, object]] = []
    for ranking in raw_rankings:
        if not isinstance(ranking, Mapping):
            raise TextRetrievalPilotError("pilot ranking row is malformed")
        query_id = ranking.get("query_id")
        query_text = ranking.get("query_text")
        canonical_ids = ranking.get("canonical_ids")
        if query_id not in judged_ids:
            continue
        if (
            not isinstance(query_text, str)
            or not isinstance(canonical_ids, Sequence)
            or isinstance(canonical_ids, (str, bytes))
            or len(canonical_ids) != config.top_k
            or not all(isinstance(value, str) for value in canonical_ids)
        ):
            raise TextRetrievalPilotError("judged ranking is malformed")
        for canonical_id in canonical_ids:
            if canonical_id not in by_id:
                raise TextRetrievalPilotError(
                    "judged ranking references unknown product"
                )
            article_id = canonical_id.removeprefix("hm:")
            pool_rows.append(
                {
                    "query_id": query_id,
                    "query_text": query_text,
                    "canonical_id": canonical_id,
                    "image_path": f"../../../raw/hm-menswear/catalog-r1/images/{article_id}.jpg",
                }
            )
    if len(pool_rows) != config.maximum_judgment_pairs:
        raise TextRetrievalPilotError(
            "judgment pool exceeds or misses the approved bound"
        )
    content = json.dumps(pool_rows, ensure_ascii=False, separators=(",", ":"))
    return {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_judgment_pool",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "pool_checksum": _checksum(content),
        "rows": pool_rows,
    }


def write_text_pilot_annotation_html(path: Path, pool: Mapping[str, object]) -> None:
    """Write the local, append-only human relevance annotation UI."""

    rows = pool.get("rows")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise TextRetrievalPilotError("cannot render annotation without pool rows")
    encoded_rows = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    storage_key = f"styleos-text-pilot:{pool.get('pool_checksum', 'unknown')}"
    page = f"""<!doctype html><html lang=\"es\"><head><meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>StyleOS · evaluación textual</title><style>
:root{{font-family:ui-sans-serif,system-ui,sans-serif;color:#171714;background:#f5f5f2}}body{{margin:0}}main{{max-width:900px;margin:auto;padding:28px 20px 60px}}h1{{margin:0 0 7px}}.muted{{color:#66665f}}.card{{margin-top:20px;background:white;border-radius:18px;padding:20px;box-shadow:0 5px 24px #00000012}}.query{{font-size:21px;line-height:1.35;margin:0 0 18px}}img{{display:block;width:100%;max-height:560px;object-fit:contain;background:#fafafa}}.grades{{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:20px}}button{{border:1px solid #c9c9bf;background:#fff;border-radius:10px;padding:11px 8px;cursor:pointer;font-weight:650}}button:hover{{border-color:#171714}}.cannot{{color:#8a3b2d}}.toolbar{{display:flex;gap:10px;align-items:center;margin-top:16px}}input{{padding:9px 11px;border:1px solid #c9c9bf;border-radius:9px}}#export{{margin-left:auto;background:#171714;color:white}}@media(max-width:620px){{.grades{{grid-template-columns:repeat(2,1fr)}}}}</style></head><body><main><header><h1>Evaluación de relevancia</h1><div class=\"muted\">Valora el encaje visual con la query. El sistema de origen no se muestra.</div><strong id=\"progress\"></strong></header><section class=\"card\"><p class=\"query\" id=\"query\"></p><img id=\"image\" alt=\"Producto H&M\"><div class=\"grades\"><button data-grade=\"0\">0 · no encaja</button><button data-grade=\"1\">1 · débil</button><button data-grade=\"2\">2 · razonable</button><button data-grade=\"3\">3 · claro</button><button class=\"cannot\" data-cannot=\"true\">no puedo juzgar</button></div></section><div class=\"toolbar\"><label>Reviewer <input id=\"reviewer\" placeholder=\"reviewer ID\"></label><button id=\"previous\">Anterior</button><button id=\"export\">Exportar JSONL</button></div></main><script>
const rows={encoded_rows};const key=r=>r.query_id+'|'+r.canonical_id;const storageKey={json.dumps(storage_key)};const saved=JSON.parse(localStorage.getItem(storageKey)||'{{}}');const judgments=saved.judgments||{{}};const history=saved.history||[];let index=Math.min(Number(saved.index??0),rows.length-1);const reviewer=document.getElementById('reviewer');reviewer.value=saved.reviewer||'';function persist(){{localStorage.setItem(storageKey,JSON.stringify({{index,judgments,history,reviewer:reviewer.value}}));}}function render(){{const r=rows[index];document.getElementById('query').textContent=r.query_text;document.getElementById('image').src=r.image_path;document.getElementById('progress').textContent=`${{Object.keys(judgments).length}} / ${{rows.length}}`;}}function record(value,cannot){{if(!reviewer.value.trim()){{alert('Indica el reviewer antes de valorar.');return;}}const r=rows[index],previous=judgments[key(r)],timestamp=new Date().toISOString(),suffix=crypto.randomUUID?.()||Math.random().toString(36).slice(2);const judgment={{judgment_id:`${{r.query_id}}|${{r.canonical_id}}|${{timestamp}}|${{suffix}}`,query_id:r.query_id,canonical_id:r.canonical_id,query_fit:value,cannot_judge:cannot,reviewer_id:reviewer.value.trim(),created_at:timestamp,supersedes:previous?.judgment_id||null,confidence:null,comment:null}};judgments[key(r)]=judgment;history.push(judgment);const next=rows.findIndex((candidate,position)=>position>index&&!judgments[key(candidate)]);index=next>=0?next:Math.min(index+1,rows.length-1);persist();render();}}document.querySelectorAll('[data-grade]').forEach(button=>button.onclick=()=>record(Number(button.dataset.grade),false));document.querySelector('[data-cannot]').onclick=()=>record(null,true);document.getElementById('previous').onclick=()=>{{index=Math.max(0,index-1);persist();render();}};reviewer.onchange=persist;document.getElementById('export').onclick=()=>{{if(Object.keys(judgments).length!==rows.length){{alert('Completa todos los pares antes de exportar.');return;}}const body=history.map(j=>JSON.stringify(j)).join('\\n')+'\\n';const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([body],{{type:'application/jsonl'}}));link.download='text-pilot-judgments.jsonl';link.click();URL.revokeObjectURL(link.href);}};render();</script></body></html>"""
    _atomic_write(path, page)


def evaluate_text_pilot_judgments(
    *,
    config: TextRetrievalPilotConfig,
    rankings: Mapping[str, object],
    judgments_path: Path,
) -> dict[str, object]:
    """Apply append-only human judgments to the eight judged-query rankings."""

    expected_rankings = _judged_rankings(config=config, rankings=rankings)
    expected_pairs = {
        (query_id, canonical_id)
        for query_id, ranking in expected_rankings.items()
        for canonical_id in ranking
    }
    latest: dict[tuple[str, str], Mapping[str, object]] = {}
    observed_ids: set[str] = set()
    history_count = 0
    for line in judgments_path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, Mapping):
            raise TextRetrievalPilotError("judgment row is malformed")
        history_count += 1
        judgment_id = _row_string(raw, "judgment_id")
        query_id = _row_string(raw, "query_id")
        canonical_id = _row_string(raw, "canonical_id")
        _row_string(raw, "reviewer_id")
        created_at = _row_string(raw, "created_at")
        try:
            parsed_time = datetime.fromisoformat(created_at)
        except ValueError as error:
            raise TextRetrievalPilotError("judgment timestamp is invalid") from error
        if parsed_time.tzinfo is None:
            raise TextRetrievalPilotError("judgment timestamp requires a timezone")
        cannot_judge = raw.get("cannot_judge")
        query_fit = raw.get("query_fit")
        supersedes = raw.get("supersedes")
        if (
            judgment_id in observed_ids
            or (query_id, canonical_id) not in expected_pairs
            or not isinstance(cannot_judge, bool)
            or (query_fit is not None and type(query_fit) is not int)
            or (supersedes is not None and not isinstance(supersedes, str))
        ):
            raise TextRetrievalPilotError("judgment row has invalid identity or values")
        if cannot_judge:
            if query_fit is not None:
                raise TextRetrievalPilotError("cannot_judge row cannot have a grade")
        elif query_fit not in {0, 1, 2, 3}:
            raise TextRetrievalPilotError("judgment grade must be from zero to three")
        pair = (query_id, canonical_id)
        previous = latest.get(pair)
        if previous is None and supersedes is not None:
            raise TextRetrievalPilotError("first judgment cannot supersede another")
        if previous is not None and supersedes != previous.get("judgment_id"):
            raise TextRetrievalPilotError(
                "judgment correction supersedes the wrong event"
            )
        observed_ids.add(judgment_id)
        latest[pair] = raw
    if set(latest) != expected_pairs:
        raise TextRetrievalPilotError(
            "human judgments are incomplete or contain unknown pairs"
        )
    if any(row.get("cannot_judge") for row in latest.values()):
        raise TextRetrievalPilotError(
            "cannot_judge rows require resolution before scoring"
        )

    per_query: dict[str, dict[str, float]] = {}
    all_grades: list[int] = []
    for query_id, ranking in expected_rankings.items():
        grades = [
            latest[(query_id, canonical_id)].get("query_fit")
            for canonical_id in ranking
        ]
        if not all(type(grade) is int for grade in grades):
            raise TextRetrievalPilotError("final human grades are malformed")
        numeric = [cast(int, grade) for grade in grades]
        all_grades.extend(numeric)
        per_query[query_id] = {
            "ndcg_at_10": _graded_ndcg(numeric),
            "precision_at_10": sum(grade >= 2 for grade in numeric) / config.top_k,
            "mrr_grade_3": next(
                (
                    1.0 / position
                    for position, grade in enumerate(numeric, start=1)
                    if grade == 3
                ),
                0.0,
            ),
        }
    metrics = ("ndcg_at_10", "precision_at_10", "mrr_grade_3")
    return {
        "schema_version": "1",
        "artifact_kind": "text_retrieval_pilot_human_report",
        "pilot_config_id": config.config_id,
        "pilot_config_checksum": config.content_checksum,
        "condition": "product_text_to_query_text",
        "history_event_count": history_count,
        "final_judgment_count": len(latest),
        "reviewers": sorted({str(row["reviewer_id"]) for row in latest.values()}),
        "aggregate": {
            metric: sum(values[metric] for values in per_query.values())
            / len(per_query)
            for metric in metrics
        },
        "grade_distribution": {
            str(grade): all_grades.count(grade) for grade in range(4)
        },
        "per_query": per_query,
    }


def _stratum_for(product: CanonicalProduct) -> str:
    return {
        "Garment Upper body": "upper_body",
        "Garment Lower body": "lower_body",
        "Accessories": "accessories",
        "Shoes": "footwear",
        "Socks & Tights": "socks",
        "Swimwear": "swimwear",
        "Nightwear": "nightwear",
    }.get(product.product_group_name or "", "other")


def _sample_key(seed: str, product: CanonicalProduct) -> str:
    return hashlib.sha256(f"{seed}\0{product.canonical_id}".encode()).hexdigest()


def _row_string(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise TextRetrievalPilotError(f"sample row {key} is malformed")
    return value


def _matches_constraints(
    row: Mapping[str, object], constraints: Mapping[str, tuple[str, ...]]
) -> bool:
    attributes = row.get("source_attributes")
    if not isinstance(attributes, Mapping):
        raise TextRetrievalPilotError("sample row has no source attributes")
    return all(attributes.get(field) in values for field, values in constraints.items())


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(first * second for first, second in zip(left, right, strict=True))


def _binary_ndcg(relevant: Sequence[bool], total_relevant: int, top_k: int) -> float:
    actual = sum(
        1.0 / math.log2(position + 2)
        for position, is_relevant in enumerate(relevant)
        if is_relevant
    )
    ideal = sum(
        1.0 / math.log2(position + 2) for position in range(min(total_relevant, top_k))
    )
    return actual / ideal if ideal else 0.0


def _judged_rankings(
    *, config: TextRetrievalPilotConfig, rankings: Mapping[str, object]
) -> dict[str, tuple[str, ...]]:
    raw_rankings = rankings.get("rankings")
    if not isinstance(raw_rankings, Sequence) or isinstance(raw_rankings, (str, bytes)):
        raise TextRetrievalPilotError("pilot rankings are malformed")
    expected_ids = {
        query.query_id for query in config.queries if query.evaluation_kind == "judged"
    }
    result: dict[str, tuple[str, ...]] = {}
    for raw in raw_rankings:
        if not isinstance(raw, Mapping) or raw.get("query_id") not in expected_ids:
            continue
        query_id = raw["query_id"]
        canonical_ids = raw.get("canonical_ids")
        if (
            not isinstance(query_id, str)
            or not isinstance(canonical_ids, Sequence)
            or isinstance(canonical_ids, (str, bytes))
            or len(canonical_ids) != config.top_k
            or not all(isinstance(item, str) for item in canonical_ids)
        ):
            raise TextRetrievalPilotError("judged ranking is malformed")
        result[query_id] = tuple(canonical_ids)
    if set(result) != expected_ids:
        raise TextRetrievalPilotError("judged ranking coverage is incomplete")
    return result


def _graded_ndcg(grades: Sequence[int]) -> float:
    def dcg(values: Sequence[int]) -> float:
        return sum(
            (2**grade - 1) / math.log2(position + 2)
            for position, grade in enumerate(values)
        )

    ideal = dcg(sorted(grades, reverse=True))
    return dcg(grades) / ideal if ideal else 0.0


def _load_retrieval_ids(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TextRetrievalPilotError("retrieval-admitted set is malformed")
    values = payload.get("canonical_ids")
    if payload.get("set_kind") != "retrieval_admitted_products" or not isinstance(
        values, list
    ):
        raise TextRetrievalPilotError("retrieval-admitted set is malformed")
    if not all(isinstance(value, str) for value in values):
        raise TextRetrievalPilotError("retrieval-admitted IDs are malformed")
    return set(values)


def _string(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TextRetrievalPilotError(f"{key} must be a non-empty string")
    return value


def _integer(payload: Mapping[str, object], key: str) -> int:
    return _integer_value(payload.get(key), key)


def _integer_value(value: object, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TextRetrievalPilotError(f"{key} must be an integer")
    return value


def _mapping(payload: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping) or not all(
        isinstance(name, str) for name in value
    ):
        raise TextRetrievalPilotError(f"{key} must be an object")
    return value


def _checksum(content: str) -> str:
    return f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
