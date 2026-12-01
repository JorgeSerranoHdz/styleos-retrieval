"""Bounded, reproducible local-encoder feasibility checks."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from styleos.embeddings.config import FeasibilityConfig, FeasibilityWorkloadConfig
from styleos.embeddings.contracts import EncoderAdapter, validate_embedding_batch
from styleos.embeddings.generation import EmbeddingInputRecord

_GIB = 1024**3
_CATALOG_SIZE = 12_504


class FeasibilityError(RuntimeError):
    """Raised when the bounded feasibility workload is not reproducible."""


class FeasibilityMemoryLimitExceeded(FeasibilityError):
    """Raised before a candidate can continue past its approved MPS boundary."""


@dataclass(frozen=True, slots=True)
class FeasibilitySample:
    """One selected article and the product-group evidence that selected it."""

    family: str
    product_group_name: str
    input: EmbeddingInputRecord


@dataclass(frozen=True, slots=True)
class FeasibilityCandidate:
    """One isolated r3 process and its bounded stage contract."""

    stage: str
    visual_token_budget: int
    batch_size: int
    sample_count: int

    def __post_init__(self) -> None:
        if not self.stage.strip():
            raise FeasibilityError("candidate stage must be non-empty")
        if self.visual_token_budget < 1 or self.batch_size < 1 or self.sample_count < 1:
            raise FeasibilityError("candidate values must be positive")

    def identity(self, config: FeasibilityConfig) -> str:
        payload = {
            "feasibility_config_checksum": config.content_checksum,
            "stage": self.stage,
            "visual_token_budget": self.visual_token_budget,
            "batch_size": self.batch_size,
            "sample_count": self.sample_count,
        }
        rendered = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        return "sha256:" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ModalityMeasurement:
    """One measured encoder pass, excluding model construction and warm-up."""

    query_seconds: float
    text_seconds: float
    image_seconds: float
    vectors: tuple[tuple[tuple[float, ...], ...], ...]
    memory: Mapping[str, float]


def load_feasibility_samples(
    *, workload: FeasibilityWorkloadConfig, paths: Mapping[str, Path]
) -> tuple[FeasibilitySample, ...]:
    """Select a fixed catalog-order sample and validate its local source evidence."""

    eligible = _read_object(paths["eligible_set_path"])
    raw_eligible = eligible.get("canonical_ids")
    if not isinstance(raw_eligible, list) or not all(
        isinstance(item, str) for item in raw_eligible
    ):
        raise FeasibilityError("eligible set has no valid canonical IDs")
    eligible_ids = set(raw_eligible)

    documents = _load_documents(paths["metadata_documents_path"])
    images = _load_image_checksums(paths["image_outcomes_path"])
    selected: dict[str, list[FeasibilitySample]] = {
        family: [] for family in workload.product_groups
    }
    for line in paths["catalog_path"].read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict):
            raise FeasibilityError("catalog row must be an object")
        canonical_id = row.get("canonical_id")
        product_group_name = row.get("product_group_name")
        article_id = row.get("article_id")
        if not isinstance(canonical_id, str) or not isinstance(article_id, str):
            raise FeasibilityError("catalog row lacks canonical or article identity")
        if not isinstance(product_group_name, str) or canonical_id not in eligible_ids:
            continue
        family = next(
            (
                key
                for key, expected_group in workload.product_groups.items()
                if expected_group == product_group_name
            ),
            None,
        )
        if family is None or len(selected[family]) >= workload.examples_per_group:
            continue
        document_evidence = documents.get(canonical_id)
        image_checksum = images.get(canonical_id)
        if document_evidence is None or image_checksum is None:
            raise FeasibilityError("selected catalog item lacks local source evidence")
        image_path = paths["image_dir"] / f"{article_id}.jpg"
        if not image_path.is_file() or _checksum_file(image_path) != image_checksum:
            raise FeasibilityError("selected image does not match acquisition evidence")
        document, document_checksum = document_evidence
        selected[family].append(
            FeasibilitySample(
                family=family,
                product_group_name=product_group_name,
                input=EmbeddingInputRecord(
                    canonical_id=canonical_id,
                    document=document,
                    document_checksum=document_checksum,
                    image_path=image_path,
                    image_checksum=image_checksum,
                ),
            )
        )

    incomplete = [family for family, rows in selected.items() if not rows]
    if incomplete or any(
        len(rows) != workload.examples_per_group for rows in selected.values()
    ):
        raise FeasibilityError(
            f"catalog cannot supply the frozen sample: {', '.join(incomplete)}"
        )
    return tuple(sample for rows in selected.values() for sample in rows)


def run_feasibility(
    *,
    config: FeasibilityConfig,
    workload: FeasibilityWorkloadConfig,
    samples: Sequence[FeasibilitySample],
    encoder_factory: Callable[[int], EncoderAdapter],
    memory_reader: Callable[[], Mapping[str, float]],
    require_real_encoder: bool = False,
    candidate: FeasibilityCandidate | None = None,
) -> dict[str, object]:
    """Measure one isolated r3 candidate, or the legacy r2 batch sequence."""

    if workload.feasibility_config_id != config.config_id:
        raise FeasibilityError("workload references a different feasibility config")
    if workload.feasibility_config_checksum != config.content_checksum:
        raise FeasibilityError("workload references a different feasibility checksum")
    expected_count = candidate.sample_count if candidate is not None else config.image_count
    if len(samples) < expected_count:
        raise FeasibilityError("selected sample count differs from feasibility config")
    if len(workload.queries) != config.query_count:
        raise FeasibilityError("query count differs from feasibility config")

    if candidate is not None:
        if config.revision != "r3":
            raise FeasibilityError("isolated candidates require r3")
        if candidate.visual_token_budget not in config.visual_token_candidates:
            raise FeasibilityError("candidate visual token budget is not approved")
        if candidate.batch_size not in config.batch_candidates:
            raise FeasibilityError("candidate batch size is not approved")
        selected_samples = tuple(samples[: candidate.sample_count])
        batch_candidates = (candidate.batch_size,)
    else:
        if config.revision == "r3":
            raise FeasibilityError("r3 feasibility requires an isolated candidate")
        selected_samples = tuple(samples)
        batch_candidates = config.batch_candidates

    texts = tuple(sample.input.document for sample in selected_samples)
    images = tuple(sample.input.image_path for sample in selected_samples)
    trials: list[dict[str, object]] = []
    for batch_size in batch_candidates:
        encoder = encoder_factory(batch_size)
        runtime = encoder.describe_runtime()
        image_input_telemetry = _image_input_telemetry(encoder, images)
        if require_real_encoder and runtime.get("adapter") == "deterministic_fake":
            raise FeasibilityError("a real encoder is required for local feasibility")
        warmups = tuple(
            _measure(encoder, workload.queries, texts, images, memory_reader, config)
            for _ in range(config.warmup_runs)
        )
        measurements = tuple(
            _measure(encoder, workload.queries, texts, images, memory_reader, config)
            for _ in range(config.measured_repetitions)
        )
        repeat_cosine = _minimum_repeat_cosine(measurements)
        peak_memory_values = _peak_memory_values((*warmups, *measurements))
        peak_memory = peak_memory_values.get("process_rss_bytes", 0.0)
        peak_driver_memory = peak_memory_values.get("mps_driver_allocated_bytes", 0.0)
        recommended_memory = peak_memory_values.get("mps_recommended_max_memory_bytes")
        projected_seconds = _project_catalog_seconds(measurements, len(selected_samples))
        enough_headroom = _has_required_mps_headroom(
            candidate, config, peak_driver_memory, recommended_memory
        )
        passed = (
            runtime.get("output_dimension") == "2048"
            and peak_memory / _GIB < config.max_process_memory_gib
            and _mps_memory_is_within_limit(config, peak_driver_memory, recommended_memory)
            and enough_headroom
            and repeat_cosine >= config.minimum_repeat_cosine
            and projected_seconds / 3600 <= config.maximum_catalog_hours
        )
        trials.append(
            {
                "batch_size": batch_size,
                "runtime": dict(sorted(runtime.items())),
                "image_input_telemetry": image_input_telemetry,
                "warmup_seconds": [_measurement_seconds(value) for value in warmups],
                "measured_seconds": [
                    _measurement_seconds(value) for value in measurements
                ],
                "repeat_minimum_cosine": repeat_cosine,
                "peak_process_memory_gib": peak_memory / _GIB,
                "peak_mps_driver_memory_gib": peak_driver_memory / _GIB,
                "peak_memory_bytes": peak_memory_values,
                "mps_memory_limit_bytes": _mps_memory_limit_bytes(
                    config, recommended_memory
                ),
                "mps_headroom_fraction": _mps_headroom_fraction(
                    peak_driver_memory, recommended_memory
                ),
                "projected_full_catalog_hours": projected_seconds / 3600,
                "passed": passed,
            }
        )
    return {
        "schema_version": "1",
        "status": "passed" if any(trial["passed"] for trial in trials) else "failed",
        "feasibility_config_id": config.config_id,
        "feasibility_config_checksum": config.content_checksum,
        "workload_config_id": workload.config_id,
        "workload_config_checksum": workload.content_checksum,
        "catalog_item_count": _CATALOG_SIZE,
        "candidate": (
            {
                "id": candidate.identity(config),
                "stage": candidate.stage,
                "visual_token_budget": candidate.visual_token_budget,
                "batch_size": candidate.batch_size,
                "sample_count": candidate.sample_count,
            }
            if candidate is not None
            else None
        ),
        "sample": [
            {
                "family": sample.family,
                "product_group_name": sample.product_group_name,
                "canonical_id": sample.input.canonical_id,
                "document_checksum": sample.input.document_checksum,
                "image_checksum": sample.input.image_checksum,
            }
            for sample in selected_samples
        ],
        "trials": trials,
    }


def write_feasibility_report(report: Mapping[str, object], output_path: Path) -> None:
    """Publish a complete report atomically for an external Terminal to inspect."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".incomplete")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output_path)


def failed_feasibility_report(
    *,
    config: FeasibilityConfig,
    workload: FeasibilityWorkloadConfig,
    candidate: FeasibilityCandidate | None,
    error: BaseException,
) -> dict[str, object]:
    """Return a durable terminal record for a rejected candidate."""

    return {
        "schema_version": "1",
        "status": "failed",
        "failure_kind": _failure_kind(error),
        "failure_message": str(error),
        "feasibility_config_id": config.config_id,
        "feasibility_config_checksum": config.content_checksum,
        "workload_config_id": workload.config_id,
        "workload_config_checksum": workload.content_checksum,
        "candidate": (
            {
                "id": candidate.identity(config),
                "stage": candidate.stage,
                "visual_token_budget": candidate.visual_token_budget,
                "batch_size": candidate.batch_size,
                "sample_count": candidate.sample_count,
            }
            if candidate is not None
            else None
        ),
        "trials": [],
    }


def _measure(
    encoder: EncoderAdapter,
    queries: Sequence[str],
    texts: Sequence[str],
    images: Sequence[Path],
    memory_reader: Callable[[], Mapping[str, float]],
    config: FeasibilityConfig,
) -> ModalityMeasurement:
    started = time.perf_counter()
    query_vectors = validate_embedding_batch(encoder.encode_queries(queries), len(queries))
    after_queries = time.perf_counter()
    query_memory = _read_and_enforce_memory(memory_reader, config)
    text_vectors = validate_embedding_batch(
        encoder.encode_product_texts(texts), len(texts)
    )
    after_text = time.perf_counter()
    text_memory = _read_and_enforce_memory(memory_reader, config)
    image_vectors = validate_embedding_batch(
        encoder.encode_product_images(images), len(images)
    )
    after_images = time.perf_counter()
    image_memory = _read_and_enforce_memory(memory_reader, config)
    return ModalityMeasurement(
        query_seconds=after_queries - started,
        text_seconds=after_text - after_queries,
        image_seconds=after_images - after_text,
        vectors=(query_vectors, text_vectors, image_vectors),
        memory=_peak_memory_mapping((query_memory, text_memory, image_memory)),
    )


def _read_and_enforce_memory(
    memory_reader: Callable[[], Mapping[str, float]], config: FeasibilityConfig
) -> dict[str, float]:
    memory = {key: float(value) for key, value in memory_reader().items()}
    driver_memory = memory.get("mps_driver_allocated_bytes", 0.0)
    recommended_memory = memory.get("mps_recommended_max_memory_bytes")
    limit = _mps_memory_limit_bytes(config, recommended_memory)
    if limit is not None and driver_memory > limit:
        raise FeasibilityMemoryLimitExceeded(
            f"MPS driver allocation {driver_memory / _GIB:.2f} GiB exceeds "
            f"the approved {limit / _GIB:.2f} GiB limit"
        )
    return memory


def _peak_memory_mapping(values: Sequence[Mapping[str, float]]) -> dict[str, float]:
    keys = {key for value in values for key in value}
    return {key: max(value.get(key, 0.0) for value in values) for key in sorted(keys)}


def _mps_memory_limit_bytes(
    config: FeasibilityConfig, recommended_memory: float | None
) -> float | None:
    if recommended_memory is None:
        return None
    return recommended_memory * config.mps_memory_fraction


def _mps_memory_is_within_limit(
    config: FeasibilityConfig,
    driver_memory: float,
    recommended_memory: float | None,
) -> bool:
    limit = _mps_memory_limit_bytes(config, recommended_memory)
    return limit is None or driver_memory <= limit


def _mps_headroom_fraction(
    driver_memory: float, recommended_memory: float | None
) -> float | None:
    if recommended_memory is None or recommended_memory <= 0:
        return None
    return max(0.0, 1.0 - driver_memory / recommended_memory)


def _has_required_mps_headroom(
    candidate: FeasibilityCandidate | None,
    config: FeasibilityConfig,
    driver_memory: float,
    recommended_memory: float | None,
) -> bool:
    if candidate is None or candidate.batch_size <= 2:
        return True
    headroom = _mps_headroom_fraction(driver_memory, recommended_memory)
    return headroom is not None and headroom >= config.minimum_mps_headroom_fraction


def _failure_kind(error: BaseException) -> str:
    if isinstance(error, FeasibilityMemoryLimitExceeded):
        return "mps_memory_limit"
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, KeyboardInterrupt):
        return "cancelled"
    return "runtime_error"


def _image_input_telemetry(
    encoder: EncoderAdapter, images: Sequence[Path]
) -> list[dict[str, int]] | None:
    describe = getattr(encoder, "describe_image_inputs", None)
    if not callable(describe):
        return None
    telemetry = describe(images)
    if not isinstance(telemetry, list) or not all(
        isinstance(item, dict) and all(isinstance(value, int) for value in item.values())
        for item in telemetry
    ):
        raise FeasibilityError("image telemetry is malformed")
    return telemetry


def _minimum_repeat_cosine(measurements: Sequence[ModalityMeasurement]) -> float:
    if len(measurements) < 2:
        return 1.0
    left, right = measurements[0].vectors, measurements[1].vectors
    cosines = [
        _cosine(vector_a, vector_b)
        for matrix_a, matrix_b in zip(left, right, strict=True)
        for vector_a, vector_b in zip(matrix_a, matrix_b, strict=True)
    ]
    return min(cosines)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(value_a * value_b for value_a, value_b in zip(left, right, strict=True))


def _project_catalog_seconds(
    measurements: Sequence[ModalityMeasurement], sample_count: int
) -> float:
    text_seconds = statistics.median(item.text_seconds for item in measurements)
    image_seconds = statistics.median(item.image_seconds for item in measurements)
    return (text_seconds + image_seconds) * _CATALOG_SIZE / sample_count


def _measurement_seconds(measurement: ModalityMeasurement) -> dict[str, float]:
    return {
        "query": measurement.query_seconds,
        "text": measurement.text_seconds,
        "image": measurement.image_seconds,
    }


def _peak_memory_values(
    measurements: Sequence[ModalityMeasurement],
) -> dict[str, float]:
    keys = {key for measurement in measurements for key in measurement.memory}
    return {
        key: max(measurement.memory.get(key, 0.0) for measurement in measurements)
        for key in sorted(keys)
    }


def _load_documents(path: Path) -> dict[str, tuple[str, str]]:
    documents: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict):
            raise FeasibilityError("metadata document row must be an object")
        canonical_id, document, checksum = (
            row.get("canonical_id"),
            row.get("document"),
            row.get("checksum"),
        )
        if (
            not isinstance(canonical_id, str)
            or not isinstance(document, str)
            or not isinstance(checksum, str)
        ):
            raise FeasibilityError("metadata document evidence is malformed")
        if _checksum_text(document) != checksum or canonical_id in documents:
            raise FeasibilityError("metadata document evidence is inconsistent")
        documents[canonical_id] = (document, checksum)
    return documents


def _load_image_checksums(path: Path) -> dict[str, str]:
    outcomes = _read_object(path).get("outcomes")
    if not isinstance(outcomes, list):
        raise FeasibilityError("image acquisition outcomes are malformed")
    values: dict[str, str] = {}
    for outcome in outcomes:
        if not isinstance(outcome, dict) or outcome.get("status") != "success":
            continue
        canonical_id, checksum = (
            outcome.get("canonical_id"),
            outcome.get("byte_checksum"),
        )
        if not isinstance(canonical_id, str) or not isinstance(checksum, str):
            raise FeasibilityError("image acquisition evidence is malformed")
        if canonical_id in values:
            raise FeasibilityError("image acquisition contains duplicate IDs")
        values[canonical_id] = checksum
    return values


def _read_object(path: Path) -> Mapping[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise FeasibilityError(f"{path.name} must be a JSON object")
    return value


def _checksum_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _checksum_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()
