"""Matrix-only query fusion pilot for the fixed H&M 600-product sample.

This module deliberately stops before human evaluation and parameter selection.
It proves that image and text signals can be read from independently published
artifacts, checked for row alignment, and fused without another encoder call.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from styleos.configuration import FrozenConfig, load_frozen_config

_FLOAT_SIZE = 4
_RRF_CONSTANT = 60
_SCORE_STD_EPSILON = 1e-8
_ALPHA_UNITS = tuple(range(21))


class FusionPilotError(ValueError):
    """Raised when the bounded fusion pilot cannot remain reproducible."""


@dataclass(frozen=True, slots=True)
class FusionPilotConfig:
    """Frozen contract for query-only image/text late-fusion characterization."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    source_pilot_config_id: str
    source_pilot_config_checksum: str
    input_dir: PurePosixPath
    output_dir: PurePosixPath
    image_matrix_id: str
    text_matrix_id: str
    query_matrix_id: str
    top_k: int
    auxiliary_top_k: int
    rrf_constant: int

    def __post_init__(self) -> None:
        if self.schema_version != "1" or self.revision != "r1":
            raise FusionPilotError("fusion pilot schema or revision is invalid")
        if self.state not in {"draft", "frozen"}:
            raise FusionPilotError("fusion pilot state is invalid")
        if not self.source_pilot_config_id or not self.source_pilot_config_checksum:
            raise FusionPilotError("fusion pilot source lineage is incomplete")
        if self.top_k != 10 or self.auxiliary_top_k != 50:
            raise FusionPilotError("fusion pilot ranking depths are fixed to 10 and 50")
        if self.rrf_constant != _RRF_CONSTANT:
            raise FusionPilotError("fusion pilot RRF constant must be 60")
        for path, name in ((self.input_dir, "input_dir"), (self.output_dir, "output_dir")):
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise FusionPilotError(f"{name} must be a normalized relative path")

    def require_frozen(self) -> None:
        if self.state != "frozen":
            raise FusionPilotError("execution requires an approved frozen fusion pilot")

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                "input_dir": root / Path(str(self.input_dir)),
                "output_dir": root / Path(str(self.output_dir)),
            }
        )

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> FusionPilotConfig:
        payload = config.payload
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            source_pilot_config_id=_string(payload, "source_pilot_config_id"),
            source_pilot_config_checksum=_string(payload, "source_pilot_config_checksum"),
            input_dir=PurePosixPath(_string(payload, "input_dir")),
            output_dir=PurePosixPath(_string(payload, "output_dir")),
            image_matrix_id=_string(payload, "image_matrix_id"),
            text_matrix_id=_string(payload, "text_matrix_id"),
            query_matrix_id=_string(payload, "query_matrix_id"),
            top_k=_integer(payload, "top_k"),
            auxiliary_top_k=_integer(payload, "auxiliary_top_k"),
            rrf_constant=_integer(payload, "rrf_constant"),
        )


@dataclass(frozen=True, slots=True)
class MatrixArtifact:
    """One validated matrix and the immutable order of its rows."""

    artifact_id: str
    row_ids: tuple[str, ...]
    values: NDArray[np.float32]
    dimension: int
    matrix_checksum: str
    lineage: Mapping[str, object]


def load_fusion_pilot_config(path: Path) -> FusionPilotConfig:
    """Load one checksum-protected matrix-only fusion contract."""

    return FusionPilotConfig.from_frozen(load_frozen_config(path))


def alpha_grid() -> tuple[float, ...]:
    """Return 0.00 through 1.00 without accumulated floating-point drift."""

    return tuple(units / 20 for units in _ALPHA_UNITS)


def load_fusion_pilot_inputs(
    *, config: FusionPilotConfig, root: Path
) -> tuple[MatrixArtifact, MatrixArtifact, MatrixArtifact]:
    """Read, checksum and align the published image, text and query matrices."""

    config.require_frozen()
    paths = config.resolve_paths(root)
    matrices_dir = paths["input_dir"] / "matrices"
    image = _load_matrix(matrices_dir, config.image_matrix_id)
    text = _load_matrix(matrices_dir, config.text_matrix_id)
    queries = _load_matrix(matrices_dir, config.query_matrix_id)
    _validate_common_product_space(config=config, image=image, text=text)
    _validate_query_space(config=config, image=image, text=text, queries=queries)
    _validate_sample_order(paths["input_dir"], image.row_ids)
    return image, text, queries


def evaluate_query_fusion_pilot(
    *,
    config: FusionPilotConfig,
    image: MatrixArtifact,
    text: MatrixArtifact,
    queries: MatrixArtifact,
) -> dict[str, object]:
    """Produce all alpha rankings for z-score fusion and weighted RRF.

    The function has no human labels and intentionally makes no claim about a
    preferred alpha.  It only materializes the conditions needed for later blind
    pooling and evaluation.
    """

    _validate_common_product_space(config=config, image=image, text=text)
    _validate_query_space(config=config, image=image, text=text, queries=queries)
    product_ids = image.row_ids
    rankings: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    for query_index, query_id in enumerate(queries.row_ids):
        image_scores = np.asarray(image.values @ queries.values[query_index], dtype=np.float64)
        text_scores = np.asarray(text.values @ queries.values[query_index], dtype=np.float64)
        image_z, image_diagnostic = _z_score(image_scores, "query_image")
        text_z, text_diagnostic = _z_score(text_scores, "query_text")
        diagnostics.append(
            {
                "query_id": query_id,
                "signals": {"query_image": image_diagnostic, "query_text": text_diagnostic},
            }
        )
        image_ranks = _one_based_ranks(image_scores, product_ids)
        text_ranks = _one_based_ranks(text_scores, product_ids)
        for alpha_units in _ALPHA_UNITS:
            alpha = alpha_units / 20
            condition_suffix = f"{alpha_units:02d}"
            z_scores = _weighted_z_scores(
                image_z=image_z,
                text_z=text_z,
                alpha=alpha,
                image_std=image_diagnostic["std"],
                text_std=text_diagnostic["std"],
            )
            rrf_scores = _weighted_rrf_scores(
                image_ranks=image_ranks, text_ranks=text_ranks, alpha=alpha
            )
            rankings.append(
                _ranking_row(
                    condition_id=f"z-score-alpha-{condition_suffix}",
                    method="z_score_weighted",
                    query_id=query_id,
                    alpha=alpha,
                    scores=z_scores,
                    product_ids=product_ids,
                    auxiliary_top_k=config.auxiliary_top_k,
                )
            )
            rankings.append(
                _ranking_row(
                    condition_id=f"rrf-alpha-{condition_suffix}",
                    method="weighted_rrf",
                    query_id=query_id,
                    alpha=alpha,
                    scores=rrf_scores,
                    product_ids=product_ids,
                    auxiliary_top_k=config.auxiliary_top_k,
                )
            )
    return {
        "schema_version": "1",
        "artifact_kind": "query_fusion_pilot_rankings",
        "fusion_pilot_config_id": config.config_id,
        "fusion_pilot_config_checksum": config.content_checksum,
        "source_pilot_config_id": config.source_pilot_config_id,
        "source_pilot_config_checksum": config.source_pilot_config_checksum,
        "product_count": len(product_ids),
        "query_count": len(queries.row_ids),
        "alpha_grid": list(alpha_grid()),
        "methods": ["z_score_weighted", "weighted_rrf"],
        "rrf_constant": config.rrf_constant,
        "ranking_depth": config.auxiliary_top_k,
        "diagnostics": diagnostics,
        "rankings": rankings,
    }


def write_fusion_pilot_rankings(*, output_dir: Path, rankings: Mapping[str, object]) -> Path:
    """Atomically publish the condition inventory for a later blinded evaluator."""

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "rankings.json"
    temporary = destination.with_suffix(".json.incomplete")
    temporary.write_text(
        json.dumps(rankings, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(destination)
    return destination


def _load_matrix(matrices_dir: Path, artifact_id: str) -> MatrixArtifact:
    manifest_path = matrices_dir / f"{artifact_id}.json"
    if not manifest_path.is_file():
        raise FusionPilotError(f"matrix manifest is missing for {artifact_id}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise FusionPilotError("matrix manifest must be an object")
    if raw.get("schema_version") != "1" or raw.get("artifact_id") != artifact_id:
        raise FusionPilotError("matrix manifest identity is invalid")
    if raw.get("artifact_kind") != "text_retrieval_pilot_matrix":
        raise FusionPilotError("matrix artifact kind is invalid")
    row_ids = _string_sequence(raw.get("row_ids"), "matrix row_ids")
    row_count = _positive_integer(raw.get("row_count"), "matrix row_count")
    dimension = _positive_integer(raw.get("dimension"), "matrix dimension")
    if row_count != len(row_ids) or len(set(row_ids)) != len(row_ids):
        raise FusionPilotError("matrix row IDs must be unique and match row_count")
    if raw.get("dtype") != "float32-le":
        raise FusionPilotError("matrix dtype must be float32-le")
    file_name = raw.get("matrix_path")
    checksum = raw.get("matrix_checksum")
    lineage = raw.get("lineage")
    if (
        not isinstance(file_name, str)
        or Path(file_name).name != file_name
        or not isinstance(checksum, str)
        or not isinstance(lineage, Mapping)
    ):
        raise FusionPilotError("matrix manifest fields are malformed")
    matrix_path = matrices_dir / file_name
    if not matrix_path.is_file():
        raise FusionPilotError(f"matrix payload is missing for {artifact_id}")
    expected_bytes = row_count * dimension * _FLOAT_SIZE
    if matrix_path.stat().st_size != expected_bytes:
        raise FusionPilotError("matrix byte size is inconsistent")
    if _file_checksum(matrix_path) != checksum:
        raise FusionPilotError("matrix checksum differs from manifest")
    values = np.memmap(matrix_path, dtype="<f4", mode="r", shape=(row_count, dimension))
    if not bool(np.isfinite(values).all()):
        raise FusionPilotError("matrix contains non-finite values")
    norms = np.linalg.vector_norm(values, axis=1)
    if not bool(np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4)):
        raise FusionPilotError("matrix rows are not L2-normalized")
    return MatrixArtifact(
        artifact_id=artifact_id,
        row_ids=row_ids,
        values=values,
        dimension=dimension,
        matrix_checksum=checksum,
        lineage=MappingProxyType(dict(lineage)),
    )


def _validate_common_product_space(
    *, config: FusionPilotConfig, image: MatrixArtifact, text: MatrixArtifact
) -> None:
    if image.row_ids != text.row_ids:
        raise FusionPilotError("image and text matrix row order differs")
    if image.dimension != text.dimension:
        raise FusionPilotError("image and text matrix dimensions differ")
    _validate_lineage(config, image)
    _validate_lineage(config, text)
    if image.lineage.get("modality") != "product_image":
        raise FusionPilotError("image matrix modality is invalid")
    if text.lineage.get("modality") != "product_text":
        raise FusionPilotError("text matrix modality is invalid")


def _validate_query_space(
    *,
    config: FusionPilotConfig,
    image: MatrixArtifact,
    text: MatrixArtifact,
    queries: MatrixArtifact,
) -> None:
    if queries.dimension != image.dimension or queries.dimension != text.dimension:
        raise FusionPilotError("query and product matrix dimensions differ")
    if queries.lineage.get("modality") != "query":
        raise FusionPilotError("query matrix modality is invalid")
    if len(queries.row_ids) != 16:
        raise FusionPilotError("fusion pilot requires the sixteen fixed query vectors")
    _validate_lineage(config, queries)
    encoder_identity = (
        image.lineage.get("encoder_config_id"),
        image.lineage.get("encoder_config_checksum"),
    )
    if encoder_identity != (
        text.lineage.get("encoder_config_id"),
        text.lineage.get("encoder_config_checksum"),
    ) or encoder_identity != (
        queries.lineage.get("encoder_config_id"),
        queries.lineage.get("encoder_config_checksum"),
    ):
        raise FusionPilotError("matrix encoder contracts differ")


def _validate_lineage(config: FusionPilotConfig, artifact: MatrixArtifact) -> None:
    if (
        artifact.lineage.get("pilot_config_id") != config.source_pilot_config_id
        or artifact.lineage.get("pilot_config_checksum")
        != config.source_pilot_config_checksum
    ):
        raise FusionPilotError("matrix does not belong to the frozen source pilot")


def _validate_sample_order(input_dir: Path, row_ids: tuple[str, ...]) -> None:
    sample_path = input_dir / "sample.jsonl"
    if not sample_path.is_file():
        raise FusionPilotError("source pilot sample is missing")
    sample_ids: list[str] = []
    for line in sample_path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, Mapping) or not isinstance(raw.get("canonical_id"), str):
            raise FusionPilotError("source pilot sample row is malformed")
        sample_ids.append(raw["canonical_id"])
    if tuple(sample_ids) != row_ids:
        raise FusionPilotError("matrix row order differs from frozen source sample")


def _z_score(
    scores: NDArray[np.float64], signal_name: str
) -> tuple[NDArray[np.float64], dict[str, float]]:
    mean = float(np.mean(scores))
    std = float(np.std(scores))
    if not math.isfinite(mean) or not math.isfinite(std):
        raise FusionPilotError(f"{signal_name} scores are non-finite")
    if std <= _SCORE_STD_EPSILON:
        return np.zeros_like(scores), {"mean": mean, "std": std, "valid": 0.0}
    return (scores - mean) / std, {"mean": mean, "std": std, "valid": 1.0}


def _weighted_z_scores(
    *,
    image_z: NDArray[np.float64],
    text_z: NDArray[np.float64],
    alpha: float,
    image_std: float,
    text_std: float,
) -> NDArray[np.float64]:
    if alpha > 0.0 and image_std <= _SCORE_STD_EPSILON:
        raise FusionPilotError("active query-image signal has near-zero std")
    if alpha < 1.0 and text_std <= _SCORE_STD_EPSILON:
        raise FusionPilotError("active query-text signal has near-zero std")
    return alpha * image_z + (1.0 - alpha) * text_z


def _one_based_ranks(scores: NDArray[np.float64], product_ids: Sequence[str]) -> NDArray[np.int64]:
    order = _stable_descending_order(scores, product_ids)
    ranks = np.empty(len(product_ids), dtype=np.int64)
    ranks[order] = np.arange(1, len(product_ids) + 1, dtype=np.int64)
    return ranks


def _weighted_rrf_scores(
    *, image_ranks: NDArray[np.int64], text_ranks: NDArray[np.int64], alpha: float
) -> NDArray[np.float64]:
    return alpha / (_RRF_CONSTANT + image_ranks) + (1.0 - alpha) / (
        _RRF_CONSTANT + text_ranks
    )


def _ranking_row(
    *,
    condition_id: str,
    method: str,
    query_id: str,
    alpha: float,
    scores: NDArray[np.float64],
    product_ids: Sequence[str],
    auxiliary_top_k: int,
) -> dict[str, object]:
    order = _stable_descending_order(scores, product_ids)[:auxiliary_top_k]
    ranked_ids = [product_ids[index] for index in order]
    ranked_scores = [float(scores[index]) for index in order]
    return {
        "condition_id": condition_id,
        "method": method,
        "query_id": query_id,
        "alpha": alpha,
        "canonical_ids": ranked_ids,
        "scores": ranked_scores,
        "top_10_canonical_ids": ranked_ids[:10],
    }


def _stable_descending_order(
    scores: NDArray[np.float64], product_ids: Sequence[str]
) -> NDArray[np.intp]:
    if len(scores) != len(product_ids) or not bool(np.isfinite(scores).all()):
        raise FusionPilotError("ranking scores are malformed")
    identifiers = np.asarray(product_ids, dtype=str)
    return np.lexsort((identifiers, -scores))


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _string(payload: Mapping[str, object], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise FusionPilotError(f"{field} must be a non-empty string")
    return value


def _integer(payload: Mapping[str, object], field: str) -> int:
    value = payload.get(field)
    if type(value) is not int:
        raise FusionPilotError(f"{field} must be an integer")
    return value


def _positive_integer(value: object, field: str) -> int:
    if type(value) is not int or value < 1:
        raise FusionPilotError(f"{field} must be a positive integer")
    return value


def _string_sequence(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FusionPilotError(f"{field} must be a sequence")
    if not all(isinstance(item, str) and item for item in value):
        raise FusionPilotError(f"{field} must contain non-empty strings")
    return tuple(value)
