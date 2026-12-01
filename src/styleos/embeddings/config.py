"""Typed, checksum-protected configuration for local embedding stages."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from styleos.configuration import FrozenConfig, load_frozen_config
from styleos.embeddings.contracts import EMBEDDING_DIMENSION

_MODEL_REVISION = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_PROMPT_KEYS = frozenset({"query", "product_text", "product_image"})
_FEASIBILITY_PRODUCT_GROUPS = {
    "upper_body": "Garment Upper body",
    "lower_body": "Garment Lower body",
    "accessories": "Accessories",
    "footwear": "Shoes",
    "underwear": "Underwear",
    "swimwear": "Swimwear",
}
_APPROVED_PROMPTS = {
    "query": "Retrieve fashion products relevant to the user's request.",
    "product_text": "Represent this fashion product for retrieval.",
    "product_image": "Represent this fashion product image for retrieval.",
}


class EmbeddingConfigError(ValueError):
    """Raised when an embedding-stage config violates the approved design."""


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    """Exact local encoder proposal or approved runtime contract."""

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
    output_dimension: int
    normalize_l2: bool
    local_files_only: bool
    prompts: Mapping[str, str]
    dependency_versions: Mapping[str, str]
    min_pixels: int = 4096
    max_pixels: int = 1_843_200
    allowed_visual_token_budgets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _validate_checksum(self.content_checksum, "content_checksum")
        if self.schema_version != "1":
            raise EmbeddingConfigError("encoder schema_version must be 1")
        for field_name in ("config_id", "revision", "model_id"):
            if not getattr(self, field_name).strip():
                raise EmbeddingConfigError(f"{field_name} must be non-empty")
        if not _MODEL_REVISION.fullmatch(self.model_revision):
            raise EmbeddingConfigError("model_revision must be a full Git commit")
        _validate_relative_path(self.checkpoint_cache_dir, "checkpoint_cache_dir")
        if self.adapter not in {
            "qwen3_vl_sentence_transformers",
            "qwen3_vl_official_local",
        }:
            raise EmbeddingConfigError("encoder adapter is not approved")
        if self.device != "mps" or self.dtype != "bfloat16":
            raise EmbeddingConfigError("encoder must explicitly target mps/bfloat16")
        if self.output_dimension != EMBEDDING_DIMENSION:
            raise EmbeddingConfigError("baseline output_dimension must be 2048")
        if not self.normalize_l2:
            raise EmbeddingConfigError("official encoder outputs must be L2-normalized")
        if not self.local_files_only:
            raise EmbeddingConfigError(
                "runtime must load only a pre-downloaded checkpoint"
            )
        if self.min_pixels < 1 or self.max_pixels < self.min_pixels:
            raise EmbeddingConfigError("encoder pixel limits are invalid")
        if self.min_pixels % 1024 or self.max_pixels % 1024:
            raise EmbeddingConfigError(
                "encoder pixel limits must align to 32x32 tokens"
            )
        if any(tokens < 1 for tokens in self.allowed_visual_token_budgets):
            raise EmbeddingConfigError("visual token budgets must be positive")
        if tuple(sorted(set(self.allowed_visual_token_budgets))) != (
            self.allowed_visual_token_budgets
        ):
            raise EmbeddingConfigError("visual token budgets must be sorted and unique")
        if self.allowed_visual_token_budgets and (
            self.allowed_visual_token_budgets[-1] * 1024 > self.max_pixels
        ):
            raise EmbeddingConfigError("visual token budget exceeds max_pixels")
        if set(self.prompts) != _PROMPT_KEYS:
            raise EmbeddingConfigError(
                "encoder prompts must define the three exact modalities"
            )
        if dict(self.prompts) != _APPROVED_PROMPTS:
            raise EmbeddingConfigError(
                "encoder prompts differ from the approved design"
            )
        if not self.dependency_versions:
            raise EmbeddingConfigError("dependency_versions must be explicit")
        if any(
            not key.strip() or not value.strip()
            for key, value in self.dependency_versions.items()
        ):
            raise EmbeddingConfigError(
                "dependency versions require non-empty names and values"
            )
        object.__setattr__(self, "prompts", MappingProxyType(dict(self.prompts)))
        object.__setattr__(
            self,
            "dependency_versions",
            MappingProxyType(dict(self.dependency_versions)),
        )

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> EncoderConfig:
        payload = config.payload
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            model_id=_string(payload, "model_id"),
            model_revision=_string(payload, "model_revision"),
            checkpoint_cache_dir=PurePosixPath(
                _string(payload, "checkpoint_cache_dir")
            ),
            adapter=_string(payload, "adapter"),
            device=_string(payload, "device"),
            dtype=_string(payload, "dtype"),
            output_dimension=_integer(payload, "output_dimension"),
            normalize_l2=_boolean(payload, "normalize_l2"),
            local_files_only=_boolean(payload, "local_files_only"),
            min_pixels=_integer_or_default(payload, "min_pixels", 4096),
            max_pixels=_integer_or_default(payload, "max_pixels", 1_843_200),
            allowed_visual_token_budgets=_integer_sequence_or_default(
                payload, "allowed_visual_token_budgets", ()
            ),
            prompts=_string_mapping(payload, "prompts"),
            dependency_versions=_string_mapping(payload, "dependency_versions"),
        )

    def require_approved(self) -> None:
        if self.state != "frozen":
            raise EmbeddingConfigError(
                "encoder config requires human-approved frozen state"
            )


@dataclass(frozen=True, slots=True)
class FeasibilityConfig:
    """Bounded workload and pass criteria for local hardware feasibility."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    encoder_config_id: str
    encoder_config_checksum: str
    image_count: int
    text_count: int
    query_count: int
    batch_candidates: tuple[int, ...]
    warmup_runs: int
    measured_repetitions: int
    max_process_memory_gib: float
    minimum_repeat_cosine: float
    maximum_catalog_hours: float
    visual_token_candidates: tuple[int, ...] = ()
    mps_memory_fraction: float = 1.0
    minimum_mps_headroom_fraction: float = 0.0
    candidate_timeout_seconds: int = 0

    def __post_init__(self) -> None:
        _validate_checksum(self.content_checksum, "content_checksum")
        if self.schema_version != "1" or not self.revision.strip():
            raise EmbeddingConfigError("invalid feasibility schema or revision")
        _validate_checksum(self.encoder_config_checksum, "encoder_config_checksum")
        if (self.image_count, self.text_count, self.query_count) != (24, 24, 12):
            raise EmbeddingConfigError("feasibility workload must remain 24/24/12")
        if self.batch_candidates != (1, 2, 4, 8):
            raise EmbeddingConfigError("batch_candidates must be exactly 1,2,4,8")
        if self.warmup_runs != 1 or self.measured_repetitions != 2:
            raise EmbeddingConfigError("feasibility repetition contract changed")
        if not 0 < self.max_process_memory_gib < 24:
            raise EmbeddingConfigError("memory limit must fit the approved machine")
        if not 0.0 < self.minimum_repeat_cosine <= 1.0:
            raise EmbeddingConfigError("repeatability cosine must be in (0, 1]")
        if self.maximum_catalog_hours <= 0:
            raise EmbeddingConfigError("maximum_catalog_hours must be positive")
        r3 = self.revision == "r3"
        if not 0.0 < self.mps_memory_fraction <= 1.0:
            raise EmbeddingConfigError("mps_memory_fraction must be in (0, 1]")
        if not 0.0 <= self.minimum_mps_headroom_fraction < 1.0:
            raise EmbeddingConfigError(
                "minimum_mps_headroom_fraction must be in [0, 1)"
            )
        if self.candidate_timeout_seconds < 0:
            raise EmbeddingConfigError("candidate timeout must be non-negative")
        if r3:
            if self.visual_token_candidates != (256, 512, 768):
                raise EmbeddingConfigError(
                    "r3 visual token candidates must be exactly 256,512,768"
                )
            if self.batch_candidates != (1, 2, 4, 8):
                raise EmbeddingConfigError("r3 batch candidates must be 1,2,4,8")
            if self.mps_memory_fraction != 0.75:
                raise EmbeddingConfigError("r3 MPS memory fraction must be 0.75")
            if self.minimum_mps_headroom_fraction != 0.30:
                raise EmbeddingConfigError("r3 MPS headroom fraction must be 0.30")
            if self.candidate_timeout_seconds < 60:
                raise EmbeddingConfigError("r3 candidate timeout must be at least 60")
        elif self.visual_token_candidates:
            raise EmbeddingConfigError("visual token candidates require r3")

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> FeasibilityConfig:
        payload = config.payload
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            encoder_config_id=_string(payload, "encoder_config_id"),
            encoder_config_checksum=_string(payload, "encoder_config_checksum"),
            image_count=_integer(payload, "image_count"),
            text_count=_integer(payload, "text_count"),
            query_count=_integer(payload, "query_count"),
            batch_candidates=_integer_sequence(payload, "batch_candidates"),
            warmup_runs=_integer(payload, "warmup_runs"),
            measured_repetitions=_integer(payload, "measured_repetitions"),
            max_process_memory_gib=_number(payload, "max_process_memory_gib"),
            minimum_repeat_cosine=_number(payload, "minimum_repeat_cosine"),
            maximum_catalog_hours=_number(payload, "maximum_catalog_hours"),
            visual_token_candidates=_integer_sequence_or_default(
                payload, "visual_token_candidates", ()
            ),
            mps_memory_fraction=_number_or_default(payload, "mps_memory_fraction", 1.0),
            minimum_mps_headroom_fraction=_number_or_default(
                payload, "minimum_mps_headroom_fraction", 0.0
            ),
            candidate_timeout_seconds=_integer_or_default(
                payload, "candidate_timeout_seconds", 0
            ),
        )


@dataclass(frozen=True, slots=True)
class FeasibilityWorkloadConfig:
    """Frozen sample, query set and output location for one feasibility run."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    feasibility_config_id: str
    feasibility_config_checksum: str
    catalog_path: PurePosixPath
    eligible_set_path: PurePosixPath
    metadata_documents_path: PurePosixPath
    image_outcomes_path: PurePosixPath
    image_dir: PurePosixPath
    output_dir: PurePosixPath
    product_groups: Mapping[str, str]
    examples_per_group: int
    queries: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_checksum(self.content_checksum, "content_checksum")
        _validate_checksum(
            self.feasibility_config_checksum, "feasibility_config_checksum"
        )
        if self.schema_version != "1" or not self.revision.strip():
            raise EmbeddingConfigError("invalid workload schema or revision")
        if self.state != "frozen":
            raise EmbeddingConfigError("feasibility workload must be frozen")
        for field_name in (
            "catalog_path",
            "eligible_set_path",
            "metadata_documents_path",
            "image_outcomes_path",
            "image_dir",
            "output_dir",
        ):
            _validate_relative_path(getattr(self, field_name), field_name)
        if dict(self.product_groups) != _FEASIBILITY_PRODUCT_GROUPS:
            raise EmbeddingConfigError("feasibility product-group coverage changed")
        if self.examples_per_group != 4:
            raise EmbeddingConfigError("feasibility requires four examples per group")
        if len(self.queries) != 12 or any(not query.strip() for query in self.queries):
            raise EmbeddingConfigError("feasibility requires twelve non-empty queries")
        object.__setattr__(
            self, "product_groups", MappingProxyType(dict(self.product_groups))
        )

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> FeasibilityWorkloadConfig:
        payload = config.payload
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            feasibility_config_id=_string(payload, "feasibility_config_id"),
            feasibility_config_checksum=_string(payload, "feasibility_config_checksum"),
            catalog_path=PurePosixPath(_string(payload, "catalog_path")),
            eligible_set_path=PurePosixPath(_string(payload, "eligible_set_path")),
            metadata_documents_path=PurePosixPath(
                _string(payload, "metadata_documents_path")
            ),
            image_outcomes_path=PurePosixPath(_string(payload, "image_outcomes_path")),
            image_dir=PurePosixPath(_string(payload, "image_dir")),
            output_dir=PurePosixPath(_string(payload, "output_dir")),
            product_groups=_string_mapping(payload, "product_groups"),
            examples_per_group=_integer(payload, "examples_per_group"),
            queries=_string_sequence(payload, "queries"),
        )

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                field_name: root / Path(str(getattr(self, field_name)))
                for field_name in (
                    "catalog_path",
                    "eligible_set_path",
                    "metadata_documents_path",
                    "image_outcomes_path",
                    "image_dir",
                    "output_dir",
                )
            }
        )


@dataclass(frozen=True, slots=True)
class ResolutionPilotQuery:
    """One exact query reserved for visual-resolution selection only."""

    query_id: str
    family: str
    language: str
    text: str

    def __post_init__(self) -> None:
        if not self.query_id.strip() or not self.text.strip():
            raise EmbeddingConfigError("resolution-pilot query identity is empty")
        if self.family not in {"everyday_casual", "occasion_smart", "seasonal_style"}:
            raise EmbeddingConfigError("resolution-pilot query family is invalid")
        if self.language not in {"es", "en"}:
            raise EmbeddingConfigError("resolution-pilot query language is invalid")


@dataclass(frozen=True, slots=True)
class ResolutionQualityPilotConfig:
    """Frozen image-only retrieval experiment used to select visual resolution."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    encoder_config_id: str
    encoder_config_checksum: str
    catalog_path: PurePosixPath
    eligible_set_path: PurePosixPath
    metadata_documents_path: PurePosixPath
    image_outcomes_path: PurePosixPath
    image_dir: PurePosixPath
    output_dir: PurePosixPath
    product_groups: Mapping[str, str]
    products_per_group: int
    sample_seed: str
    presentation_seed: str
    queries: tuple[ResolutionPilotQuery, ...]
    visual_token_budgets: tuple[int, ...]
    reference_visual_tokens: int
    batch_size: int
    top_k: int
    maximum_pool_pairs: int
    noninferiority_margin: float
    family_regression_margin: float
    minimum_queries_with_relevant: int
    bootstrap_resamples: int
    bootstrap_seed: int

    def __post_init__(self) -> None:
        _validate_checksum(self.content_checksum, "content_checksum")
        _validate_checksum(self.encoder_config_checksum, "encoder_config_checksum")
        if self.schema_version != "1" or self.state != "frozen":
            raise EmbeddingConfigError("resolution pilot must be schema 1 and frozen")
        if self.revision != "r1" or not self.encoder_config_id.strip():
            raise EmbeddingConfigError("resolution pilot identity is invalid")
        for field_name in (
            "catalog_path",
            "eligible_set_path",
            "metadata_documents_path",
            "image_outcomes_path",
            "image_dir",
            "output_dir",
        ):
            _validate_relative_path(getattr(self, field_name), field_name)
        if dict(self.product_groups) != _FEASIBILITY_PRODUCT_GROUPS:
            raise EmbeddingConfigError("resolution-pilot product groups changed")
        if self.products_per_group != 30:
            raise EmbeddingConfigError(
                "resolution pilot requires 30 products per group"
            )
        if not self.sample_seed.strip() or not self.presentation_seed.strip():
            raise EmbeddingConfigError("resolution-pilot seeds must be explicit")
        if len(self.queries) != 12:
            raise EmbeddingConfigError("resolution pilot requires twelve queries")
        query_ids = [query.query_id for query in self.queries]
        if len(set(query_ids)) != len(query_ids):
            raise EmbeddingConfigError("resolution-pilot query IDs must be unique")
        family_counts = {
            family: sum(query.family == family for query in self.queries)
            for family in {query.family for query in self.queries}
        }
        if sorted(family_counts.values()) != [4, 4, 4]:
            raise EmbeddingConfigError(
                "resolution-pilot query families must be balanced"
            )
        if sum(query.language == "es" for query in self.queries) != 8:
            raise EmbeddingConfigError(
                "resolution pilot requires eight Spanish queries"
            )
        if self.visual_token_budgets != (256, 512, 768):
            raise EmbeddingConfigError("resolution-pilot budgets must be 256,512,768")
        if self.reference_visual_tokens != 768 or self.batch_size != 1:
            raise EmbeddingConfigError("resolution-pilot reference or batch changed")
        if self.top_k != 10 or self.maximum_pool_pairs != 240:
            raise EmbeddingConfigError("resolution-pilot pooling contract changed")
        if self.noninferiority_margin != 0.02:
            raise EmbeddingConfigError("resolution-pilot nDCG margin must be 0.02")
        if self.family_regression_margin != 0.05:
            raise EmbeddingConfigError("resolution-pilot family margin must be 0.05")
        if self.minimum_queries_with_relevant != 9:
            raise EmbeddingConfigError("resolution-pilot evidence threshold changed")
        if self.bootstrap_resamples != 10_000 or self.bootstrap_seed != 20_260_827:
            raise EmbeddingConfigError("resolution-pilot bootstrap contract changed")
        object.__setattr__(
            self, "product_groups", MappingProxyType(dict(self.product_groups))
        )

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> ResolutionQualityPilotConfig:
        payload = config.payload
        raw_queries = payload.get("queries")
        if not isinstance(raw_queries, Sequence) or isinstance(
            raw_queries, (str, bytes)
        ):
            raise EmbeddingConfigError("resolution-pilot queries must be a list")
        queries: list[ResolutionPilotQuery] = []
        for raw_query in raw_queries:
            if not isinstance(raw_query, Mapping):
                raise EmbeddingConfigError("resolution-pilot query must be an object")
            queries.append(
                ResolutionPilotQuery(
                    query_id=_string(raw_query, "query_id"),
                    family=_string(raw_query, "family"),
                    language=_string(raw_query, "language"),
                    text=_string(raw_query, "text"),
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
            eligible_set_path=PurePosixPath(_string(payload, "eligible_set_path")),
            metadata_documents_path=PurePosixPath(
                _string(payload, "metadata_documents_path")
            ),
            image_outcomes_path=PurePosixPath(_string(payload, "image_outcomes_path")),
            image_dir=PurePosixPath(_string(payload, "image_dir")),
            output_dir=PurePosixPath(_string(payload, "output_dir")),
            product_groups=_string_mapping(payload, "product_groups"),
            products_per_group=_integer(payload, "products_per_group"),
            sample_seed=_string(payload, "sample_seed"),
            presentation_seed=_string(payload, "presentation_seed"),
            queries=tuple(queries),
            visual_token_budgets=_integer_sequence(payload, "visual_token_budgets"),
            reference_visual_tokens=_integer(payload, "reference_visual_tokens"),
            batch_size=_integer(payload, "batch_size"),
            top_k=_integer(payload, "top_k"),
            maximum_pool_pairs=_integer(payload, "maximum_pool_pairs"),
            noninferiority_margin=_number(payload, "noninferiority_margin"),
            family_regression_margin=_number(payload, "family_regression_margin"),
            minimum_queries_with_relevant=_integer(
                payload, "minimum_queries_with_relevant"
            ),
            bootstrap_resamples=_integer(payload, "bootstrap_resamples"),
            bootstrap_seed=_integer(payload, "bootstrap_seed"),
        )

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                field_name: root / Path(str(getattr(self, field_name)))
                for field_name in (
                    "catalog_path",
                    "eligible_set_path",
                    "metadata_documents_path",
                    "image_outcomes_path",
                    "image_dir",
                    "output_dir",
                )
            }
        )


@dataclass(frozen=True, slots=True)
class EmbeddingJobConfig:
    """One immutable, resumable product-embedding publication job."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    run_id: str
    artifact_mode: str
    encoder_config_id: str
    encoder_config_checksum: str
    expected_count: int
    output_dimension: int
    batch_size: int
    chunk_size: int
    eligible_set_path: PurePosixPath
    metadata_documents_path: PurePosixPath
    image_outcomes_path: PurePosixPath
    image_dir: PurePosixPath
    output_dir: PurePosixPath
    visual_token_budget: int | None = None
    metadata_variant: str | None = None
    expected_input_checksum: str | None = None

    def __post_init__(self) -> None:
        _validate_checksum(self.content_checksum, "content_checksum")
        if self.schema_version != "1":
            raise EmbeddingConfigError("embedding job schema_version must be 1")
        for field_name in ("revision", "run_id", "encoder_config_id"):
            if not getattr(self, field_name).strip():
                raise EmbeddingConfigError(f"{field_name} must be non-empty")
        if self.state != "frozen":
            raise EmbeddingConfigError("embedding jobs must be frozen before execution")
        if self.artifact_mode not in {"official", "test"}:
            raise EmbeddingConfigError("artifact_mode must be official or test")
        _validate_checksum(self.encoder_config_checksum, "encoder_config_checksum")
        if self.expected_count < 1 or self.batch_size < 1 or self.chunk_size < 1:
            raise EmbeddingConfigError("counts and sizes must be positive")
        if self.chunk_size % self.batch_size:
            raise EmbeddingConfigError("chunk_size must be divisible by batch_size")
        if self.output_dimension != EMBEDDING_DIMENSION:
            raise EmbeddingConfigError("embedding job output_dimension must be 2048")
        if self.revision == "r2":
            if self.visual_token_budget != 256:
                raise EmbeddingConfigError("r2 embedding job requires 256 visual tokens")
            if self.metadata_variant != "compact_core":
                raise EmbeddingConfigError("r2 embedding job requires compact_core metadata")
            if self.expected_input_checksum is None:
                raise EmbeddingConfigError("r2 embedding job requires an input checksum")
            _validate_checksum(self.expected_input_checksum, "expected_input_checksum")
        elif self.revision != "r1":
            raise EmbeddingConfigError("embedding job revision is unsupported")
        for field_name in (
            "eligible_set_path",
            "metadata_documents_path",
            "image_outcomes_path",
            "image_dir",
            "output_dir",
        ):
            _validate_relative_path(getattr(self, field_name), field_name)

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> EmbeddingJobConfig:
        payload = config.payload
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            run_id=_string(payload, "run_id"),
            artifact_mode=_string(payload, "artifact_mode"),
            encoder_config_id=_string(payload, "encoder_config_id"),
            encoder_config_checksum=_string(payload, "encoder_config_checksum"),
            expected_count=_integer(payload, "expected_count"),
            output_dimension=_integer(payload, "output_dimension"),
            batch_size=_integer(payload, "batch_size"),
            chunk_size=_integer(payload, "chunk_size"),
            eligible_set_path=PurePosixPath(_string(payload, "eligible_set_path")),
            metadata_documents_path=PurePosixPath(
                _string(payload, "metadata_documents_path")
            ),
            image_outcomes_path=PurePosixPath(_string(payload, "image_outcomes_path")),
            image_dir=PurePosixPath(_string(payload, "image_dir")),
            output_dir=PurePosixPath(_string(payload, "output_dir")),
            visual_token_budget=(
                _integer(payload, "visual_token_budget")
                if "visual_token_budget" in payload
                else None
            ),
            metadata_variant=(
                _string(payload, "metadata_variant")
                if "metadata_variant" in payload
                else None
            ),
            expected_input_checksum=(
                _string(payload, "expected_input_checksum")
                if "expected_input_checksum" in payload
                else None
            ),
        )

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                field_name: root / Path(str(getattr(self, field_name)))
                for field_name in (
                    "eligible_set_path",
                    "metadata_documents_path",
                    "image_outcomes_path",
                    "image_dir",
                    "output_dir",
                )
            }
        )


def load_encoder_config(path: Path) -> EncoderConfig:
    return EncoderConfig.from_frozen(load_frozen_config(path))


def load_feasibility_config(path: Path) -> FeasibilityConfig:
    return FeasibilityConfig.from_frozen(load_frozen_config(path))


def load_feasibility_workload_config(path: Path) -> FeasibilityWorkloadConfig:
    return FeasibilityWorkloadConfig.from_frozen(load_frozen_config(path))


def load_resolution_quality_pilot_config(path: Path) -> ResolutionQualityPilotConfig:
    return ResolutionQualityPilotConfig.from_frozen(load_frozen_config(path))


def load_embedding_job_config(path: Path) -> EmbeddingJobConfig:
    return EmbeddingJobConfig.from_frozen(load_frozen_config(path))


def _string(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise EmbeddingConfigError(f"{key} must be a string")
    return value


def _integer(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise EmbeddingConfigError(f"{key} must be an integer")
    return value


def _integer_or_default(payload: Mapping[str, object], key: str, default: int) -> int:
    if key not in payload:
        return default
    return _integer(payload, key)


def _number(payload: Mapping[str, object], key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise EmbeddingConfigError(f"{key} must be numeric")
    return float(value)


def _number_or_default(
    payload: Mapping[str, object], key: str, default: float
) -> float:
    if key not in payload:
        return default
    return _number(payload, key)


def _boolean(payload: Mapping[str, object], key: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise EmbeddingConfigError(f"{key} must be a boolean")
    return value


def _string_mapping(payload: Mapping[str, object], key: str) -> Mapping[str, str]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise EmbeddingConfigError(f"{key} must be an object")
    if not all(
        isinstance(name, str) and isinstance(item, str) for name, item in value.items()
    ):
        raise EmbeddingConfigError(f"{key} must map strings to strings")
    return {str(name): str(item) for name, item in value.items()}


def _integer_sequence(payload: Mapping[str, object], key: str) -> tuple[int, ...]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise EmbeddingConfigError(f"{key} must be an integer list")
    if any(not isinstance(item, int) or isinstance(item, bool) for item in value):
        raise EmbeddingConfigError(f"{key} must contain only integers")
    return tuple(value)


def _integer_sequence_or_default(
    payload: Mapping[str, object], key: str, default: tuple[int, ...]
) -> tuple[int, ...]:
    if key not in payload:
        return default
    return _integer_sequence(payload, key)


def _string_sequence(payload: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise EmbeddingConfigError(f"{key} must be a string list")
    if any(not isinstance(item, str) for item in value):
        raise EmbeddingConfigError(f"{key} must contain only strings")
    return tuple(value)


def _validate_checksum(value: str, field_name: str) -> None:
    if not _SHA256.fullmatch(value):
        raise EmbeddingConfigError(f"{field_name} must be a sha256 checksum")


def _validate_relative_path(path: PurePosixPath, field_name: str) -> None:
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts:
        raise EmbeddingConfigError(f"{field_name} must be a normalized relative path")
