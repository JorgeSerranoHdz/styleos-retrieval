"""Blinded Development evaluation for the fixed query-only fusion pilot."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import cast

import numpy as np

from styleos.configuration import FrozenConfig, load_frozen_config
from styleos.embeddings.text_retrieval_pilot import (
    TextPilotQuery,
    TextRetrievalPilotConfig,
    load_text_pilot_sample,
    load_text_retrieval_pilot_config,
)
from styleos.retrieval.fusion_pilot import (
    FusionPilotConfig,
    load_fusion_pilot_config,
)


class FusionEvaluationError(ValueError):
    """Raised when the fusion evaluation would cease to be reproducible."""


@dataclass(frozen=True, slots=True)
class FusionEvaluationConfig:
    """Frozen contract for pooled human and structural fusion evaluation."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    source_pilot_config_path: PurePosixPath
    fusion_pilot_config_path: PurePosixPath
    source_rankings_path: PurePosixPath
    source_rankings_checksum: str
    source_judgments_path: PurePosixPath
    source_judgments_checksum: str
    fusion_rankings_path: PurePosixPath
    fusion_rankings_checksum: str
    output_dir: PurePosixPath
    condition_count: int
    top_k: int
    expected_pool_pairs: int
    expected_reused_pairs: int
    expected_supplemental_pairs: int
    shuffle_seed: str
    bootstrap_resamples: int
    bootstrap_seed: int
    practical_tie_margin: float
    relevant_grade_threshold: int
    perfect_grade: int

    def __post_init__(self) -> None:
        if self.schema_version != "1" or self.revision != "r1":
            raise FusionEvaluationError("evaluation schema or revision is invalid")
        if self.state not in {"draft", "frozen"}:
            raise FusionEvaluationError("evaluation state is invalid")
        if (
            self.condition_count != 42
            or self.top_k != 10
            or self.expected_pool_pairs != 162
            or self.expected_reused_pairs != 80
            or self.expected_supplemental_pairs != 82
        ):
            raise FusionEvaluationError("approved evaluation bounds changed")
        if self.expected_reused_pairs + self.expected_supplemental_pairs != (
            self.expected_pool_pairs
        ):
            raise FusionEvaluationError("evaluation pool partition is inconsistent")
        if self.bootstrap_resamples != 10_000 or not self.shuffle_seed:
            raise FusionEvaluationError("evaluation sampling contract changed")
        if not math.isclose(self.practical_tie_margin, 0.005):
            raise FusionEvaluationError("practical tie margin changed")
        if self.relevant_grade_threshold != 2 or self.perfect_grade != 3:
            raise FusionEvaluationError("human relevance scale changed")
        for field_name in (
            "source_pilot_config_path",
            "fusion_pilot_config_path",
            "source_rankings_path",
            "source_judgments_path",
            "fusion_rankings_path",
            "output_dir",
        ):
            path = cast(PurePosixPath, getattr(self, field_name))
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise FusionEvaluationError(f"{field_name} must be a safe relative path")
        for checksum in (
            self.source_rankings_checksum,
            self.source_judgments_checksum,
            self.fusion_rankings_checksum,
        ):
            if not checksum.startswith("sha256:") or len(checksum) != 71:
                raise FusionEvaluationError("evaluation input checksum is malformed")

    def require_frozen(self) -> None:
        if self.state != "frozen":
            raise FusionEvaluationError("execution requires an approved evaluation")

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        values = {
            field_name: root / Path(str(getattr(self, field_name)))
            for field_name in (
                "source_pilot_config_path",
                "fusion_pilot_config_path",
                "source_rankings_path",
                "source_judgments_path",
                "fusion_rankings_path",
                "output_dir",
            )
        }
        return MappingProxyType(values)

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> FusionEvaluationConfig:
        payload = config.payload
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            source_pilot_config_path=_path(payload, "source_pilot_config_path"),
            fusion_pilot_config_path=_path(payload, "fusion_pilot_config_path"),
            source_rankings_path=_path(payload, "source_rankings_path"),
            source_rankings_checksum=_string(payload, "source_rankings_checksum"),
            source_judgments_path=_path(payload, "source_judgments_path"),
            source_judgments_checksum=_string(payload, "source_judgments_checksum"),
            fusion_rankings_path=_path(payload, "fusion_rankings_path"),
            fusion_rankings_checksum=_string(payload, "fusion_rankings_checksum"),
            output_dir=_path(payload, "output_dir"),
            condition_count=_integer(payload, "condition_count"),
            top_k=_integer(payload, "top_k"),
            expected_pool_pairs=_integer(payload, "expected_pool_pairs"),
            expected_reused_pairs=_integer(payload, "expected_reused_pairs"),
            expected_supplemental_pairs=_integer(
                payload, "expected_supplemental_pairs"
            ),
            shuffle_seed=_string(payload, "shuffle_seed"),
            bootstrap_resamples=_integer(payload, "bootstrap_resamples"),
            bootstrap_seed=_integer(payload, "bootstrap_seed"),
            practical_tie_margin=_number(payload, "practical_tie_margin"),
            relevant_grade_threshold=_integer(
                payload, "relevant_grade_threshold"
            ),
            perfect_grade=_integer(payload, "perfect_grade"),
        )


@dataclass(frozen=True, slots=True)
class _EvaluationInputs:
    source_config: TextRetrievalPilotConfig
    fusion_config: FusionPilotConfig
    sample_rows: tuple[Mapping[str, object], ...]
    rankings_by_condition: Mapping[str, Mapping[str, tuple[str, ...]]]
    condition_metadata: Mapping[str, tuple[str, float]]
    source_history: tuple[Mapping[str, object], ...]
    source_latest: Mapping[tuple[str, str], Mapping[str, object]]
    pool_pairs: frozenset[tuple[str, str]]


def load_fusion_evaluation_config(path: Path) -> FusionEvaluationConfig:
    """Load the checksum-protected human evaluation contract."""

    return FusionEvaluationConfig.from_frozen(load_frozen_config(path))


def prepare_query_fusion_evaluation(
    *, config: FusionEvaluationConfig, root: Path
) -> dict[str, object]:
    """Build the blind 82-pair page while preserving 80 prior judgments."""

    inputs = _load_inputs(config=config, root=root)
    paths = config.resolve_paths(root)
    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    query_text = {query.query_id: query.text for query in inputs.source_config.queries}
    judged_query_ids = {
        query.query_id
        for query in inputs.source_config.queries
        if query.evaluation_kind == "judged"
    }
    ordered_query_ids = sorted(
        judged_query_ids,
        key=lambda query_id: _shuffle_query_key(config.shuffle_seed, query_id),
    )
    ordered_pairs = [
        pair
        for query_id in ordered_query_ids
        for pair in sorted(
            (candidate for candidate in inputs.pool_pairs if candidate[0] == query_id),
            key=lambda candidate: _shuffle_key(config.shuffle_seed, candidate),
        )
    ]
    rows = [_pool_row(pair, query_text) for pair in ordered_pairs]
    missing_pairs = set(inputs.pool_pairs) - set(inputs.source_latest)
    supplemental_rows = [
        row
        for row in rows
        if (cast(str, row["query_id"]), cast(str, row["canonical_id"]))
        in missing_pairs
    ]
    if (
        len(rows) != config.expected_pool_pairs
        or len(inputs.source_latest) != config.expected_reused_pairs
        or len(supplemental_rows) != config.expected_supplemental_pairs
    ):
        raise FusionEvaluationError("observed pool does not match the frozen contract")
    pool = {
        "schema_version": "1",
        "artifact_kind": "query_fusion_evaluation_pool",
        "evaluation_config_id": config.config_id,
        "evaluation_config_checksum": config.content_checksum,
        "pool_checksum": _content_checksum(rows),
        "pair_count": len(rows),
        "reused_pair_count": len(inputs.source_latest),
        "supplemental_pair_count": len(supplemental_rows),
        "rows": rows,
    }
    supplemental_pool = {
        "schema_version": "1",
        "artifact_kind": "query_fusion_supplemental_judgment_pool",
        "evaluation_config_id": config.config_id,
        "evaluation_config_checksum": config.content_checksum,
        "parent_pool_checksum": pool["pool_checksum"],
        "pool_checksum": _content_checksum(supplemental_rows),
        "pair_count": len(supplemental_rows),
        "rows": supplemental_rows,
    }
    _atomic_write_json(output_dir / "judgment-pool.json", pool)
    _atomic_write_json(output_dir / "supplemental-judgment-pool.json", supplemental_pool)
    _atomic_write_jsonl(output_dir / "carried-judgments.jsonl", inputs.source_history)
    write_fusion_annotation_html(
        output_dir / "annotation.html", supplemental_pool
    )
    manifest = {
        "schema_version": "1",
        "artifact_kind": "query_fusion_evaluation_manifest",
        "evaluation_config_id": config.config_id,
        "evaluation_config_checksum": config.content_checksum,
        "status": "awaiting_supplemental_human_judgments",
        "condition_count": len(inputs.rankings_by_condition),
        "judged_query_count": 8,
        "structural_query_count": 8,
        "pool_pair_count": len(rows),
        "reused_final_judgments": len(inputs.source_latest),
        "supplemental_judgments_required": len(supplemental_rows),
        "pool_checksum": pool["pool_checksum"],
        "supplemental_pool_checksum": supplemental_pool["pool_checksum"],
        "annotation_path": "annotation.html",
        "source_judgments_checksum": config.source_judgments_checksum,
        "fusion_rankings_checksum": config.fusion_rankings_checksum,
    }
    _atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def write_blinded_annotation_html(
    path: Path,
    pool: Mapping[str, object],
    *,
    storage_namespace: str,
    export_filename: str,
) -> None:
    """Publish an origin-blind, append-only annotation page for any fixed pool."""

    rows = pool.get("rows")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise FusionEvaluationError("cannot render annotation without pool rows")
    encoded_rows = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    storage_key = f"{storage_namespace}:{pool.get('pool_checksum', 'unknown')}"
    page = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>StyleOS · evaluación de fusión</title><style>
:root{{font-family:ui-sans-serif,system-ui,sans-serif;color:#171714;background:#f5f5f2}}body{{margin:0}}main{{max-width:900px;margin:auto;padding:28px 20px 60px}}h1{{margin:0 0 7px}}.muted{{color:#66665f}}.card{{margin-top:20px;background:white;border-radius:18px;padding:20px;box-shadow:0 5px 24px #00000012}}.query{{font-size:21px;line-height:1.35;margin:0 0 18px}}img{{display:block;width:100%;max-height:560px;object-fit:contain;background:#fafafa}}.grades{{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:20px}}button{{border:1px solid #c9c9bf;background:#fff;border-radius:10px;padding:11px 8px;cursor:pointer;font-weight:650}}button:hover{{border-color:#171714}}.cannot{{color:#8a3b2d}}.toolbar{{display:flex;gap:10px;align-items:center;margin-top:16px}}input{{padding:9px 11px;border:1px solid #c9c9bf;border-radius:9px}}#export{{margin-left:auto;background:#171714;color:white}}@media(max-width:620px){{.grades{{grid-template-columns:repeat(2,1fr)}}}}</style></head><body><main><header><h1>Evaluación de relevancia</h1><div class="muted">Valora únicamente el encaje visual con la query. Método, alfa, ranking y scores permanecen ocultos.</div><strong id="progress"></strong></header><section class="card"><p class="query" id="query"></p><img id="image" alt="Producto H&M"><div class="grades"><button data-grade="0">0 · no encaja</button><button data-grade="1">1 · débil</button><button data-grade="2">2 · razonable</button><button data-grade="3">3 · claro</button><button class="cannot" data-cannot="true">no puedo juzgar</button></div></section><div class="toolbar"><label>Reviewer <input id="reviewer" placeholder="reviewer ID"></label><button id="previous">Anterior</button><button id="export">Exportar JSONL</button></div></main><script>
const rows={encoded_rows};const key=r=>r.query_id+'|'+r.canonical_id;const storageKey={json.dumps(storage_key)};const saved=JSON.parse(localStorage.getItem(storageKey)||'{{}}');const judgments=saved.judgments||{{}};const history=saved.history||[];let index=Math.min(Number(saved.index??0),rows.length-1);const reviewer=document.getElementById('reviewer');reviewer.value=saved.reviewer||'';function persist(){{localStorage.setItem(storageKey,JSON.stringify({{index,judgments,history,reviewer:reviewer.value}}));}}function render(){{const r=rows[index];document.getElementById('query').textContent=r.query_text;document.getElementById('image').src=r.image_path;document.getElementById('progress').textContent=`${{Object.keys(judgments).length}} / ${{rows.length}}`;}}function record(value,cannot){{if(!reviewer.value.trim()){{alert('Indica el reviewer antes de valorar.');return;}}const r=rows[index],previous=judgments[key(r)],timestamp=new Date().toISOString(),suffix=crypto.randomUUID?.()||Math.random().toString(36).slice(2);const judgment={{judgment_id:`${{r.query_id}}|${{r.canonical_id}}|${{timestamp}}|${{suffix}}`,query_id:r.query_id,canonical_id:r.canonical_id,query_fit:value,cannot_judge:cannot,reviewer_id:reviewer.value.trim(),created_at:timestamp,supersedes:previous?.judgment_id||null,confidence:null,comment:null}};judgments[key(r)]=judgment;history.push(judgment);const next=rows.findIndex((candidate,position)=>position>index&&!judgments[key(candidate)]);index=next>=0?next:Math.min(index+1,rows.length-1);persist();render();}}document.querySelectorAll('[data-grade]').forEach(button=>button.onclick=()=>record(Number(button.dataset.grade),false));document.querySelector('[data-cannot]').onclick=()=>record(null,true);document.getElementById('previous').onclick=()=>{{index=Math.max(0,index-1);persist();render();}};reviewer.onchange=persist;document.getElementById('export').onclick=()=>{{if(Object.keys(judgments).length!==rows.length){{alert('Completa todos los pares antes de exportar.');return;}}const body=history.map(j=>JSON.stringify(j)).join('\\n')+'\\n';const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([body],{{type:'application/jsonl'}}));link.download={json.dumps(export_filename)};link.click();URL.revokeObjectURL(link.href);}};render();</script></body></html>"""
    _atomic_write_text(path, page)


def write_fusion_annotation_html(path: Path, pool: Mapping[str, object]) -> None:
    """Publish the legacy fusion-pilot page with its stable browser identity."""

    write_blinded_annotation_html(
        path,
        pool,
        storage_namespace="styleos-fusion-eval",
        export_filename="fusion-pilot-judgments.jsonl",
    )


def evaluate_query_fusion_judgments(
    *, config: FusionEvaluationConfig, root: Path, supplemental_judgments_path: Path
) -> tuple[dict[str, object], tuple[Mapping[str, object], ...]]:
    """Score all 42 conditions after complete blind human annotation."""

    inputs = _load_inputs(config=config, root=root)
    supplemental_pairs = set(inputs.pool_pairs) - set(inputs.source_latest)
    supplemental_history, supplemental_latest = _load_judgment_history(
        supplemental_judgments_path,
        expected_pairs=supplemental_pairs,
        require_complete=True,
    )
    duplicated_ids = {
        _required_string(row, "judgment_id") for row in inputs.source_history
    } & {_required_string(row, "judgment_id") for row in supplemental_history}
    if duplicated_ids:
        raise FusionEvaluationError("supplemental judgment IDs collide with history")
    latest = {**inputs.source_latest, **supplemental_latest}
    if set(latest) != set(inputs.pool_pairs):
        raise FusionEvaluationError("combined human judgments do not cover the pool")
    if any(row.get("cannot_judge") for row in latest.values()):
        raise FusionEvaluationError(
            "cannot_judge rows require resolution before scoring"
        )
    query_by_id = {query.query_id: query for query in inputs.source_config.queries}
    judged_ids = tuple(
        query.query_id
        for query in inputs.source_config.queries
        if query.evaluation_kind == "judged"
    )
    structural_ids = tuple(
        query.query_id
        for query in inputs.source_config.queries
        if query.evaluation_kind == "structural"
    )
    grades = {
        pair: _judgment_grade(row) for pair, row in latest.items()
    }
    ideals = {
        query_id: _dcg(
            sorted(
                [
                    grade
                    for (candidate_query, _), grade in grades.items()
                    if candidate_query == query_id
                ],
                reverse=True,
            )[: config.top_k]
        )
        for query_id in judged_ids
    }
    sample_by_id = {
        _required_string(row, "canonical_id"): row for row in inputs.sample_rows
    }
    conditions: dict[str, dict[str, object]] = {}
    judged_score_matrix: dict[str, tuple[float, ...]] = {}
    for condition_id, rankings in inputs.rankings_by_condition.items():
        method, alpha = inputs.condition_metadata[condition_id]
        judged_per_query: dict[str, dict[str, float]] = {}
        for query_id in judged_ids:
            ranked_grades = [
                grades[(query_id, canonical_id)]
                for canonical_id in rankings[query_id][: config.top_k]
            ]
            judged_per_query[query_id] = {
                "ndcg_at_10": _dcg(ranked_grades) / ideals[query_id]
                if ideals[query_id]
                else 0.0,
                "precision_at_10": sum(
                    grade >= config.relevant_grade_threshold
                    for grade in ranked_grades
                )
                / config.top_k,
                "mrr_grade_3": next(
                    (
                        1.0 / position
                        for position, grade in enumerate(ranked_grades, start=1)
                        if grade == config.perfect_grade
                    ),
                    0.0,
                ),
            }
        structural_per_query = {
            query_id: _structural_metrics(
                query=query_by_id[query_id],
                ranked_ids=rankings[query_id][: config.top_k],
                sample_rows=inputs.sample_rows,
                sample_by_id=sample_by_id,
                top_k=config.top_k,
            )
            for query_id in structural_ids
        }
        judged_aggregate = _aggregate_metrics(judged_per_query)
        structural_aggregate = _aggregate_metrics(structural_per_query)
        judged_score_matrix[condition_id] = tuple(
            judged_per_query[query_id]["ndcg_at_10"] for query_id in judged_ids
        )
        conditions[condition_id] = {
            "condition_id": condition_id,
            "method": method,
            "alpha": alpha,
            "judged": {
                "aggregate": judged_aggregate,
                "per_query": judged_per_query,
            },
            "structural": {
                "aggregate": structural_aggregate,
                "per_query": structural_per_query,
            },
        }
    condition_scores = {
        condition_id: cast(dict[str, object], row["judged"])["aggregate"]
        for condition_id, row in conditions.items()
    }
    mean_ndcg = {
        condition_id: cast(dict[str, float], aggregate)["ndcg_at_10"]
        for condition_id, aggregate in condition_scores.items()
    }
    selected_id = _select_condition(
        scores=mean_ndcg,
        metadata=inputs.condition_metadata,
        margin=config.practical_tie_margin,
    )
    rng = np.random.default_rng(config.bootstrap_seed)
    resample_indices = rng.integers(
        0,
        len(judged_ids),
        size=(config.bootstrap_resamples, len(judged_ids)),
    )
    text_endpoint = "z-score-alpha-00"
    image_endpoint = "z-score-alpha-20"
    if text_endpoint not in conditions or image_endpoint not in conditions:
        raise FusionEvaluationError("canonical modality endpoints are missing")
    for condition_id, row in conditions.items():
        signal = np.asarray(judged_score_matrix[condition_id], dtype=np.float64)
        comparisons = {}
        for label, baseline_id in (
            ("text_only", text_endpoint),
            ("image_only", image_endpoint),
        ):
            baseline = np.asarray(judged_score_matrix[baseline_id], dtype=np.float64)
            comparisons[label] = _paired_interval(
                signal - baseline, resample_indices
            )
        row["ndcg_comparisons"] = comparisons
    leave_one_out = {}
    for omitted_index, query_id in enumerate(judged_ids):
        scores = {
            condition_id: float(
                np.delete(np.asarray(values, dtype=np.float64), omitted_index).mean()
            )
            for condition_id, values in judged_score_matrix.items()
        }
        leave_one_out[query_id] = _select_condition(
            scores=scores,
            metadata=inputs.condition_metadata,
            margin=config.practical_tie_margin,
        )
    selection_counts: Counter[str] = Counter()
    condition_ids = tuple(sorted(judged_score_matrix))
    score_array = np.asarray(
        [judged_score_matrix[condition_id] for condition_id in condition_ids],
        dtype=np.float64,
    )
    for indices in resample_indices:
        resampled_scores = score_array[:, indices].mean(axis=1)
        selection_counts[
            _select_condition(
                scores=dict(zip(condition_ids, resampled_scores, strict=True)),
                metadata=inputs.condition_metadata,
                margin=config.practical_tie_margin,
            )
        ] += 1
    selected_comparisons = cast(
        Mapping[str, Mapping[str, float]], conditions[selected_id]["ndcg_comparisons"]
    )
    text_delta = selected_comparisons["text_only"]
    image_delta = selected_comparisons["image_only"]
    if text_delta["ci_low"] > 0 and image_delta["ci_low"] > 0:
        evidence = "supported_improvement"
    elif text_delta["mean_delta"] > 0 and image_delta["mean_delta"] > 0:
        evidence = "promising_but_inconclusive"
    else:
        evidence = "no_observed_multimodal_improvement"
    combined_history = inputs.source_history + supplemental_history
    report = {
        "schema_version": "1",
        "artifact_kind": "query_fusion_development_evaluation_report",
        "evaluation_config_id": config.config_id,
        "evaluation_config_checksum": config.content_checksum,
        "evaluation_scope": "development_only",
        "condition_count": len(conditions),
        "pool_pair_count": len(inputs.pool_pairs),
        "reused_final_judgments": len(inputs.source_latest),
        "supplemental_final_judgments": len(supplemental_latest),
        "history_event_count": len(combined_history),
        "reviewers": sorted(
            {_required_string(row, "reviewer_id") for row in latest.values()}
        ),
        "shared_idcg_at_10": ideals,
        "conditions": [conditions[key] for key in sorted(conditions)],
        "selection": {
            "selected_condition_id": selected_id,
            "evidence_classification": evidence,
            "practical_tie_margin": config.practical_tie_margin,
            "text_endpoint_condition_id": text_endpoint,
            "image_endpoint_condition_id": image_endpoint,
            "leave_one_query_out_selected": leave_one_out,
            "bootstrap_selection_frequency": {
                condition_id: count / config.bootstrap_resamples
                for condition_id, count in sorted(
                    selection_counts.items(), key=lambda item: (-item[1], item[0])
                )
            },
        },
        "limitations": [
            "The method and alpha are tuned on eight judged Development queries.",
            "A separately frozen held-out query set is required for a final claim.",
        ],
    }
    return report, combined_history


def write_query_fusion_evaluation(
    *, output_dir: Path, report: Mapping[str, object], history: Sequence[Mapping[str, object]]
) -> tuple[Path, Path]:
    """Atomically publish the completed report and combined append-only history."""

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "development-report.json"
    history_path = output_dir / "human-judgments.jsonl"
    _atomic_write_json(report_path, report)
    _atomic_write_jsonl(history_path, history)
    return report_path, history_path


def _load_inputs(*, config: FusionEvaluationConfig, root: Path) -> _EvaluationInputs:
    config.require_frozen()
    paths = config.resolve_paths(root)
    _require_checksum(paths["source_rankings_path"], config.source_rankings_checksum)
    _require_checksum(paths["source_judgments_path"], config.source_judgments_checksum)
    _require_checksum(paths["fusion_rankings_path"], config.fusion_rankings_checksum)
    source_config = load_text_retrieval_pilot_config(
        paths["source_pilot_config_path"]
    )
    fusion_config = load_fusion_pilot_config(paths["fusion_pilot_config_path"])
    source_config.require_frozen()
    fusion_config.require_frozen()
    if (
        fusion_config.source_pilot_config_id != source_config.config_id
        or fusion_config.source_pilot_config_checksum != source_config.content_checksum
    ):
        raise FusionEvaluationError("source and fusion config lineage differs")
    sample_rows = load_text_pilot_sample(
        config=source_config,
        output_dir=source_config.resolve_paths(root)["output_dir"],
    )
    source_rankings = _load_json_object(paths["source_rankings_path"])
    fusion_rankings = _load_json_object(paths["fusion_rankings_path"])
    source_by_query = _load_source_rankings(source_config, source_rankings)
    rankings_by_condition, condition_metadata = _load_fusion_rankings(
        config=config,
        source_config=source_config,
        fusion_config=fusion_config,
        artifact=fusion_rankings,
    )
    for method_prefix in ("z-score", "rrf"):
        endpoint = rankings_by_condition[f"{method_prefix}-alpha-00"]
        if any(endpoint[query_id] != source_by_query[query_id] for query_id in source_by_query):
            raise FusionEvaluationError("alpha zero does not reproduce source rankings")
    judged_ids = {
        query.query_id
        for query in source_config.queries
        if query.evaluation_kind == "judged"
    }
    source_pairs = {
        (query_id, canonical_id)
        for query_id in judged_ids
        for canonical_id in source_by_query[query_id]
    }
    source_history, source_latest = _load_judgment_history(
        paths["source_judgments_path"],
        expected_pairs=source_pairs,
        require_complete=True,
    )
    pool_pairs = frozenset(
        (query_id, canonical_id)
        for rankings in rankings_by_condition.values()
        for query_id in judged_ids
        for canonical_id in rankings[query_id][: config.top_k]
    )
    if not set(source_latest).issubset(pool_pairs):
        raise FusionEvaluationError("source judgments are not contained in the pool")
    return _EvaluationInputs(
        source_config=source_config,
        fusion_config=fusion_config,
        sample_rows=sample_rows,
        rankings_by_condition=MappingProxyType(rankings_by_condition),
        condition_metadata=MappingProxyType(condition_metadata),
        source_history=source_history,
        source_latest=MappingProxyType(source_latest),
        pool_pairs=pool_pairs,
    )


def _load_source_rankings(
    config: TextRetrievalPilotConfig, artifact: Mapping[str, object]
) -> dict[str, tuple[str, ...]]:
    if (
        artifact.get("artifact_kind") != "text_retrieval_pilot_rankings"
        or artifact.get("pilot_config_id") != config.config_id
        or artifact.get("pilot_config_checksum") != config.content_checksum
    ):
        raise FusionEvaluationError("source ranking lineage is invalid")
    rows = _sequence(artifact, "rankings")
    result: dict[str, tuple[str, ...]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise FusionEvaluationError("source ranking row is malformed")
        query_id = _required_string(row, "query_id")
        canonical_ids = _string_tuple(row.get("canonical_ids"), "source ranking IDs")
        if query_id in result or len(canonical_ids) != config.top_k:
            raise FusionEvaluationError("source ranking coverage is invalid")
        result[query_id] = canonical_ids
    expected = {query.query_id for query in config.queries}
    if set(result) != expected:
        raise FusionEvaluationError("source ranking queries are incomplete")
    return result


def _load_fusion_rankings(
    *,
    config: FusionEvaluationConfig,
    source_config: TextRetrievalPilotConfig,
    fusion_config: FusionPilotConfig,
    artifact: Mapping[str, object],
) -> tuple[dict[str, dict[str, tuple[str, ...]]], dict[str, tuple[str, float]]]:
    if (
        artifact.get("artifact_kind") != "query_fusion_pilot_rankings"
        or artifact.get("fusion_pilot_config_id") != fusion_config.config_id
        or artifact.get("fusion_pilot_config_checksum") != fusion_config.content_checksum
        or artifact.get("source_pilot_config_id") != source_config.config_id
        or artifact.get("source_pilot_config_checksum") != source_config.content_checksum
    ):
        raise FusionEvaluationError("fusion ranking lineage is invalid")
    expected_queries = {query.query_id for query in source_config.queries}
    by_condition: dict[str, dict[str, tuple[str, ...]]] = {}
    metadata: dict[str, tuple[str, float]] = {}
    for raw in _sequence(artifact, "rankings"):
        if not isinstance(raw, Mapping):
            raise FusionEvaluationError("fusion ranking row is malformed")
        condition_id = _required_string(raw, "condition_id")
        method = _required_string(raw, "method")
        query_id = _required_string(raw, "query_id")
        alpha = _number_value(raw.get("alpha"), "ranking alpha")
        canonical_ids = _string_tuple(
            raw.get("top_10_canonical_ids"), "fusion top-10 IDs"
        )
        if query_id not in expected_queries or len(canonical_ids) != config.top_k:
            raise FusionEvaluationError("fusion ranking row has invalid coverage")
        if len(set(canonical_ids)) != len(canonical_ids):
            raise FusionEvaluationError("fusion top ten contains duplicate products")
        previous = metadata.setdefault(condition_id, (method, alpha))
        if previous != (method, alpha):
            raise FusionEvaluationError("condition metadata changes between queries")
        condition = by_condition.setdefault(condition_id, {})
        if query_id in condition:
            raise FusionEvaluationError("condition repeats a query")
        condition[query_id] = canonical_ids
    if len(by_condition) != config.condition_count or set(metadata) != set(by_condition):
        raise FusionEvaluationError("fusion condition count differs from contract")
    if any(set(rankings) != expected_queries for rankings in by_condition.values()):
        raise FusionEvaluationError("fusion query coverage is incomplete")
    expected_alphas = {units / 20 for units in range(21)}
    for method in ("z_score_weighted", "weighted_rrf"):
        observed = {alpha for candidate_method, alpha in metadata.values() if candidate_method == method}
        if observed != expected_alphas:
            raise FusionEvaluationError("fusion alpha grid is incomplete")
    return by_condition, metadata


def _load_judgment_history(
    path: Path,
    *,
    expected_pairs: set[tuple[str, str]],
    require_complete: bool,
) -> tuple[
    tuple[Mapping[str, object], ...],
    dict[tuple[str, str], Mapping[str, object]],
]:
    history: list[Mapping[str, object]] = []
    latest: dict[tuple[str, str], Mapping[str, object]] = {}
    observed_ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, Mapping):
            raise FusionEvaluationError("judgment history row is not an object")
        judgment_id = _required_string(raw, "judgment_id")
        query_id = _required_string(raw, "query_id")
        canonical_id = _required_string(raw, "canonical_id")
        _required_string(raw, "reviewer_id")
        created_at = _required_string(raw, "created_at")
        try:
            timestamp = datetime.fromisoformat(created_at)
        except ValueError as error:
            raise FusionEvaluationError("judgment timestamp is invalid") from error
        pair = (query_id, canonical_id)
        cannot_judge = raw.get("cannot_judge")
        grade = raw.get("query_fit")
        supersedes = raw.get("supersedes")
        if (
            timestamp.tzinfo is None
            or pair not in expected_pairs
            or judgment_id in observed_ids
            or not isinstance(cannot_judge, bool)
            or (grade is not None and type(grade) is not int)
            or (supersedes is not None and not isinstance(supersedes, str))
        ):
            raise FusionEvaluationError("judgment identity or values are invalid")
        if cannot_judge and grade is not None:
            raise FusionEvaluationError("cannot_judge cannot carry a grade")
        if not cannot_judge and grade not in {0, 1, 2, 3}:
            raise FusionEvaluationError("judgment grade must be zero through three")
        previous = latest.get(pair)
        if previous is None and supersedes is not None:
            raise FusionEvaluationError("first judgment cannot supersede another")
        if previous is not None and supersedes != previous.get("judgment_id"):
            raise FusionEvaluationError("judgment correction chain is broken")
        observed_ids.add(judgment_id)
        latest[pair] = raw
        history.append(raw)
    if require_complete and set(latest) != expected_pairs:
        raise FusionEvaluationError("judgment history does not cover expected pairs")
    return tuple(history), latest


def _structural_metrics(
    *,
    query: TextPilotQuery,
    ranked_ids: Sequence[str],
    sample_rows: Sequence[Mapping[str, object]],
    sample_by_id: Mapping[str, Mapping[str, object]],
    top_k: int,
) -> dict[str, float]:
    relevance = [
        _matches_constraints(sample_by_id[canonical_id], query.constraints)
        for canonical_id in ranked_ids
    ]
    total_relevant = sum(
        _matches_constraints(row, query.constraints) for row in sample_rows
    )
    actual_dcg = sum(
        1.0 / math.log2(position + 1)
        for position, relevant in enumerate(relevance, start=1)
        if relevant
    )
    ideal_dcg = sum(
        1.0 / math.log2(position + 1)
        for position in range(1, min(total_relevant, top_k) + 1)
    )
    return {
        "precision_at_10": sum(relevance) / top_k,
        "recall_at_10": sum(relevance) / total_relevant if total_relevant else 0.0,
        "ndcg_at_10": actual_dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def _matches_constraints(
    row: Mapping[str, object], constraints: Mapping[str, tuple[str, ...]]
) -> bool:
    attributes = row.get("source_attributes")
    if not isinstance(attributes, Mapping):
        raise FusionEvaluationError("sample row lacks structural attributes")
    return all(attributes.get(field) in values for field, values in constraints.items())


def _aggregate_metrics(
    per_query: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    if not per_query:
        raise FusionEvaluationError("cannot aggregate an empty query family")
    metrics = tuple(next(iter(per_query.values())))
    return {
        metric: sum(row[metric] for row in per_query.values()) / len(per_query)
        for metric in metrics
    }


def _select_condition(
    *,
    scores: Mapping[str, float],
    metadata: Mapping[str, tuple[str, float]],
    margin: float,
) -> str:
    if set(scores) != set(metadata) or not scores:
        raise FusionEvaluationError("selection inputs have inconsistent conditions")
    best = max(scores.values())
    eligible = [condition_id for condition_id, score in scores.items() if best - score <= margin]

    def key(condition_id: str) -> tuple[float, int, str]:
        method, alpha = metadata[condition_id]
        adjacent_scores = [
            score
            for candidate_id, score in scores.items()
            if metadata[candidate_id][0] == method
            and math.isclose(abs(metadata[candidate_id][1] - alpha), 0.05, abs_tol=1e-9)
        ]
        if not adjacent_scores:
            raise FusionEvaluationError("condition has no adjacent alpha")
        instability = max(abs(scores[condition_id] - value) for value in adjacent_scores)
        endpoint_penalty = 0 if alpha in {0.0, 1.0} else 1
        return instability, endpoint_penalty, condition_id

    return min(eligible, key=key)


def _paired_interval(
    deltas: np.ndarray[tuple[int], np.dtype[np.float64]],
    resample_indices: np.ndarray[tuple[int, int], np.dtype[np.int64]],
) -> dict[str, float]:
    samples = deltas[resample_indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "mean_delta": float(deltas.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def _judgment_grade(row: Mapping[str, object]) -> int:
    value = row.get("query_fit")
    if type(value) is not int or value not in {0, 1, 2, 3}:
        raise FusionEvaluationError("final judgment grade is invalid")
    return value


def _dcg(grades: Sequence[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(position + 1)
        for position, grade in enumerate(grades, start=1)
    )


def _pool_row(
    pair: tuple[str, str], query_text: Mapping[str, str]
) -> dict[str, str]:
    query_id, canonical_id = pair
    article_id = canonical_id.removeprefix("hm:")
    return {
        "query_id": query_id,
        "query_text": query_text[query_id],
        "canonical_id": canonical_id,
        "image_path": f"../../../raw/hm-menswear/catalog-r1/images/{article_id}.jpg",
    }


def _shuffle_key(seed: str, pair: tuple[str, str]) -> str:
    return hashlib.sha256(f"{seed}\0{pair[0]}\0{pair[1]}".encode()).hexdigest()


def _shuffle_query_key(seed: str, query_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{query_id}".encode()).hexdigest()


def _content_checksum(value: object) -> str:
    content = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"


def _require_checksum(path: Path, expected: str) -> None:
    if not path.is_file() or _file_checksum(path) != expected:
        raise FusionEvaluationError(f"input checksum differs for {path.name}")


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _load_json_object(path: Path) -> Mapping[str, object]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise FusionEvaluationError(f"{path.name} must contain a JSON object")
    return raw


def _required_string(row: Mapping[str, object], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise FusionEvaluationError(f"{field} must be a non-empty string")
    return value


def _string(payload: Mapping[str, object], field: str) -> str:
    return _required_string(payload, field)


def _integer(payload: Mapping[str, object], field: str) -> int:
    value = payload.get(field)
    if type(value) is not int:
        raise FusionEvaluationError(f"{field} must be an integer")
    return value


def _number(payload: Mapping[str, object], field: str) -> float:
    return _number_value(payload.get(field), field)


def _number_value(value: object, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise FusionEvaluationError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise FusionEvaluationError(f"{field} must be finite")
    return result


def _path(payload: Mapping[str, object], field: str) -> PurePosixPath:
    return PurePosixPath(_string(payload, field))


def _sequence(payload: Mapping[str, object], field: str) -> Sequence[object]:
    value = payload.get(field)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FusionEvaluationError(f"{field} must be an array")
    return value


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FusionEvaluationError(f"{field} must be an array")
    if not all(isinstance(item, str) and item for item in value):
        raise FusionEvaluationError(f"{field} must contain strings")
    return tuple(value)


def _atomic_write_json(path: Path, value: Mapping[str, object]) -> None:
    _atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _atomic_write_jsonl(
    path: Path, rows: Sequence[Mapping[str, object]]
) -> None:
    _atomic_write_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
    )


def _atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.write_text(content, encoding="utf-8")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)
