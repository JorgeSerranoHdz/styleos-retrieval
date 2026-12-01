"""Frozen contracts for the local Qwen multimodal reranking experiment."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from styleos.configuration import FrozenConfig, load_frozen_config

_MODEL_REVISION = re.compile(r"^[0-9a-f]{40}$")
_CHECKSUM = re.compile(r"^sha256:[0-9a-f]{64}$")


class RerankingConfigError(ValueError):
    """Raised when reranking evidence would become mutable or ambiguous."""


@dataclass(frozen=True, slots=True)
class CandidateCondition:
    """One bounded split of the 100-product candidate budget."""

    condition_id: str
    text_depth: int
    image_depth: int

    def __post_init__(self) -> None:
        if not self.condition_id.strip():
            raise RerankingConfigError("candidate condition ID is required")
        if self.text_depth < 0 or self.image_depth < 0:
            raise RerankingConfigError("candidate depths cannot be negative")
        if self.text_depth + self.image_depth != 100:
            raise RerankingConfigError("candidate condition must allocate exactly 100 slots")


@dataclass(frozen=True, slots=True)
class RerankerConfig:
    """Exact runtime proposal for the Qwen cross-encoder reranker."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    model_id: str
    model_revision: str
    checkpoint_cache_dir: PurePosixPath
    adapter: str
    device: str
    dtype: str
    local_files_only: bool
    visual_token_budget: int
    max_sequence_length: int
    batch_size: int
    smoke_pair_count: int
    maximum_smoke_seconds: int
    max_process_memory_gib: float
    instruction: str
    dependency_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        _require_checksum(self.content_checksum, "reranker config checksum")
        if (
            self.schema_version != "1"
            or self.revision not in {"r1", "r2"}
            or self.state != "frozen"
        ):
            raise RerankingConfigError("reranker config must be a supported frozen revision")
        if self.model_id != "Qwen/Qwen3-VL-Reranker-2B":
            raise RerankingConfigError("only the approved 2B Qwen reranker is allowed")
        if not _MODEL_REVISION.fullmatch(self.model_revision):
            raise RerankingConfigError("reranker model revision must be a full commit")
        _require_relative_path(self.checkpoint_cache_dir, "checkpoint_cache_dir")
        if self.adapter != "qwen3_vl_official_local":
            raise RerankingConfigError("reranker adapter is not approved")
        if self.device != "mps" or self.dtype != "bfloat16":
            raise RerankingConfigError("reranker must explicitly target mps/bfloat16")
        if not self.local_files_only:
            raise RerankingConfigError("reranker runtime must load a pre-downloaded checkpoint")
        if self.visual_token_budget != 256:
            raise RerankingConfigError("reranker must retain the approved 256 visual-token budget")
        if self.max_sequence_length != 10240 or self.batch_size != 1:
            raise RerankingConfigError("reranker must use sequence 10240 and batch size 1")
        if self.smoke_pair_count != 8 or self.maximum_smoke_seconds != 600:
            raise RerankingConfigError("reranker smoke must be eight pairs and ten minutes")
        if self.max_process_memory_gib != 16.0:
            raise RerankingConfigError("reranker smoke memory ceiling must be 16 GiB")
        if not self.instruction.strip():
            raise RerankingConfigError("reranker instruction is required")
        if not self.dependency_versions or any(
            not name.strip() or not version.strip()
            for name, version in self.dependency_versions.items()
        ):
            raise RerankingConfigError("reranker dependency versions must be explicit")
        object.__setattr__(self, "dependency_versions", MappingProxyType(dict(self.dependency_versions)))

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> RerankerConfig:
        payload = config.payload
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            model_id=_string(payload, "model_id"),
            model_revision=_string(payload, "model_revision"),
            checkpoint_cache_dir=PurePosixPath(_string(payload, "checkpoint_cache_dir")),
            adapter=_string(payload, "adapter"),
            device=_string(payload, "device"),
            dtype=_string(payload, "dtype"),
            local_files_only=_boolean(payload, "local_files_only"),
            visual_token_budget=_integer(payload, "visual_token_budget"),
            max_sequence_length=_integer(payload, "max_sequence_length"),
            batch_size=_integer(payload, "batch_size"),
            smoke_pair_count=_integer(payload, "smoke_pair_count"),
            maximum_smoke_seconds=_integer(payload, "maximum_smoke_seconds"),
            max_process_memory_gib=_number(payload, "max_process_memory_gib"),
            instruction=_string(payload, "instruction"),
            dependency_versions=_string_mapping(payload, "dependency_versions"),
        )

    def checkpoint_path(self, root: Path) -> Path:
        return (
            root
            / Path(str(self.checkpoint_cache_dir))
            / "models--Qwen--Qwen3-VL-Reranker-2B"
            / "snapshots"
            / self.model_revision
        )


@dataclass(frozen=True, slots=True)
class RerankingExperimentConfig:
    """Bounded Development-only reranking comparison before a new Test exists."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    product_job_config_path: PurePosixPath
    product_job_config_checksum: str
    development_query_config_path: PurePosixPath
    development_query_config_checksum: str
    reranker_config_path: PurePosixPath
    reranker_config_checksum: str
    output_dir: PurePosixPath
    top_k: int
    human_ceiling: int
    candidate_conditions: tuple[CandidateCondition, ...]

    def __post_init__(self) -> None:
        _require_checksum(self.content_checksum, "experiment config checksum")
        if self.schema_version != "1" or self.revision != "r1" or self.state != "frozen":
            raise RerankingConfigError("reranking experiment must be frozen revision r1")
        for path, label in (
            (self.product_job_config_path, "product_job_config_path"),
            (self.development_query_config_path, "development_query_config_path"),
            (self.reranker_config_path, "reranker_config_path"),
            (self.output_dir, "output_dir"),
        ):
            _require_relative_path(path, label)
        for checksum, label in (
            (self.product_job_config_checksum, "product job"),
            (self.development_query_config_checksum, "Development query"),
            (self.reranker_config_checksum, "reranker"),
        ):
            _require_checksum(checksum, label)
        if self.top_k != 10 or self.human_ceiling != 400:
            raise RerankingConfigError("r1 requires top-10 and a 400-pair human ceiling")
        expected = (
            ("text-100-image-0", 100, 0),
            ("text-50-image-50", 50, 50),
            ("text-0-image-100", 0, 100),
        )
        observed = tuple(
            (item.condition_id, item.text_depth, item.image_depth)
            for item in self.candidate_conditions
        )
        if observed != expected:
            raise RerankingConfigError("r1 candidate conditions differ from the approved three-way comparison")

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> RerankingExperimentConfig:
        payload = config.payload
        raw_conditions = payload.get("candidate_conditions")
        if not isinstance(raw_conditions, Sequence) or isinstance(raw_conditions, (str, bytes)):
            raise RerankingConfigError("candidate_conditions must be a list")
        conditions: list[CandidateCondition] = []
        for item in raw_conditions:
            if not isinstance(item, Mapping):
                raise RerankingConfigError("candidate condition must be an object")
            conditions.append(
                CandidateCondition(
                    _string(item, "condition_id"),
                    _integer(item, "text_depth"),
                    _integer(item, "image_depth"),
                )
            )
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            product_job_config_path=PurePosixPath(_string(payload, "product_job_config_path")),
            product_job_config_checksum=_string(payload, "product_job_config_checksum"),
            development_query_config_path=PurePosixPath(_string(payload, "development_query_config_path")),
            development_query_config_checksum=_string(payload, "development_query_config_checksum"),
            reranker_config_path=PurePosixPath(_string(payload, "reranker_config_path")),
            reranker_config_checksum=_string(payload, "reranker_config_checksum"),
            output_dir=PurePosixPath(_string(payload, "output_dir")),
            top_k=_integer(payload, "top_k"),
            human_ceiling=_integer(payload, "human_ceiling"),
            candidate_conditions=tuple(conditions),
        )

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                "product_job_config_path": root / Path(str(self.product_job_config_path)),
                "development_query_config_path": root / Path(str(self.development_query_config_path)),
                "reranker_config_path": root / Path(str(self.reranker_config_path)),
                "output_dir": root / Path(str(self.output_dir)),
            }
        )


def load_reranker_config(path: Path) -> RerankerConfig:
    return RerankerConfig.from_frozen(load_frozen_config(path))


def load_reranking_experiment_config(path: Path) -> RerankingExperimentConfig:
    return RerankingExperimentConfig.from_frozen(load_frozen_config(path))


def _require_checksum(value: str, label: str) -> None:
    if not _CHECKSUM.fullmatch(value):
        raise RerankingConfigError(f"{label} checksum is malformed")


def _require_relative_path(path: PurePosixPath, label: str) -> None:
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise RerankingConfigError(f"{label} must be a safe relative path")


def _string(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise RerankingConfigError(f"{key} must be a string")
    return value


def _integer(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise RerankingConfigError(f"{key} must be an integer")
    return value


def _number(payload: Mapping[str, object], key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise RerankingConfigError(f"{key} must be numeric")
    return float(value)


def _boolean(payload: Mapping[str, object], key: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise RerankingConfigError(f"{key} must be a boolean")
    return value


def _string_mapping(payload: Mapping[str, object], key: str) -> Mapping[str, str]:
    value = payload.get(key)
    if not isinstance(value, Mapping) or not all(
        isinstance(name, str) and isinstance(version, str) for name, version in value.items()
    ):
        raise RerankingConfigError(f"{key} must be a string map")
    return dict(value)
