"""Tests for the bounded feasibility runner without local model dependencies."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import pytest

from styleos.embeddings.config import FeasibilityConfig, FeasibilityWorkloadConfig
from styleos.embeddings.contracts import EmbeddingValidationError
from styleos.embeddings.feasibility import (
    FeasibilityCandidate,
    FeasibilityMemoryLimitExceeded,
    FeasibilitySample,
    failed_feasibility_report,
    run_feasibility,
    write_feasibility_report,
)
from styleos.embeddings.generation import EmbeddingInputRecord

_CHECKSUM = "sha256:" + "a" * 64
_VECTOR = (1.0,) + (0.0,) * 2047
_GROUPS = {
    "upper_body": "Garment Upper body",
    "lower_body": "Garment Lower body",
    "accessories": "Accessories",
    "footwear": "Shoes",
    "underwear": "Underwear",
    "swimwear": "Swimwear",
}


class _FastEncoder:
    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(_VECTOR for _ in texts)

    def encode_product_texts(
        self, texts: Sequence[str]
    ) -> tuple[tuple[float, ...], ...]:
        return tuple(_VECTOR for _ in texts)

    def encode_product_images(
        self, paths: Sequence[Path]
    ) -> tuple[tuple[float, ...], ...]:
        return tuple(_VECTOR for _ in paths)

    def describe_runtime(self) -> dict[str, str]:
        return {"adapter": "test_encoder", "output_dimension": "2048"}


def test_feasibility_runs_all_frozen_batch_candidates() -> None:
    config = FeasibilityConfig(
        schema_version="1",
        config_id="feasibility-r2",
        state="frozen",
        content_checksum=_CHECKSUM,
        revision="r2",
        encoder_config_id="qwen-r2",
        encoder_config_checksum=_CHECKSUM,
        image_count=24,
        text_count=24,
        query_count=12,
        batch_candidates=(1, 2, 4, 8),
        warmup_runs=1,
        measured_repetitions=2,
        max_process_memory_gib=20,
        minimum_repeat_cosine=0.999,
        maximum_catalog_hours=8,
    )
    workload = FeasibilityWorkloadConfig(
        schema_version="1",
        config_id="workload-r2",
        state="frozen",
        content_checksum=_CHECKSUM,
        revision="r2",
        feasibility_config_id=config.config_id,
        feasibility_config_checksum=config.content_checksum,
        catalog_path=PurePosixPath("data/catalog.jsonl"),
        eligible_set_path=PurePosixPath("data/eligible.json"),
        metadata_documents_path=PurePosixPath("data/metadata.jsonl"),
        image_outcomes_path=PurePosixPath("data/images.json"),
        image_dir=PurePosixPath("data/images"),
        output_dir=PurePosixPath("data/output"),
        product_groups=_GROUPS,
        examples_per_group=4,
        queries=tuple(f"query {index}" for index in range(12)),
    )
    samples = tuple(
        FeasibilitySample(
            family=family,
            product_group_name=group,
            input=EmbeddingInputRecord(
                canonical_id=f"hm:{index:010d}",
                document=f"document {index}",
                document_checksum=_CHECKSUM,
                image_path=Path(f"/tmp/{index}.jpg"),
                image_checksum=_CHECKSUM,
            ),
        )
        for index, (family, group) in enumerate(
            item for item in _GROUPS.items() for _ in range(4)
        )
    )

    report = run_feasibility(
        config=config,
        workload=workload,
        samples=samples,
        encoder_factory=lambda _: _FastEncoder(),
        memory_reader=lambda: {"process_rss_bytes": float(2 * 1024**3)},
    )

    assert report["status"] == "passed"
    trials = report["trials"]
    assert isinstance(trials, list)
    assert [trial["batch_size"] for trial in trials] == [1, 2, 4, 8]
    assert all(trial["repeat_minimum_cosine"] == 1.0 for trial in trials)


def test_r3_candidate_isolated_and_reports_its_explicit_identity() -> None:
    config = _r3_config()
    candidate = FeasibilityCandidate(
        stage="single", visual_token_budget=256, batch_size=1, sample_count=1
    )
    report = run_feasibility(
        config=config,
        workload=_workload(config),
        samples=_samples(),
        encoder_factory=lambda _: _FastEncoder(),
        memory_reader=lambda: {
            "process_rss_bytes": float(2 * 1024**3),
            "mps_driver_allocated_bytes": float(1 * 1024**3),
            "mps_recommended_max_memory_bytes": float(18 * 1024**3),
        },
        candidate=candidate,
    )

    assert report["status"] == "passed"
    assert report["candidate"] == {
        "id": candidate.identity(config),
        "stage": "single",
        "visual_token_budget": 256,
        "batch_size": 1,
        "sample_count": 1,
    }
    sample = report["sample"]
    assert isinstance(sample, list)
    assert len(sample) == 1


def test_r3_stops_when_the_mps_driver_limit_is_exceeded() -> None:
    config = _r3_config()
    candidate = FeasibilityCandidate("single", 256, 1, 1)
    with pytest.raises(FeasibilityMemoryLimitExceeded, match="approved"):
        run_feasibility(
            config=config,
            workload=_workload(config),
            samples=_samples(),
            encoder_factory=lambda _: _FastEncoder(),
            memory_reader=lambda: {
                "process_rss_bytes": float(2 * 1024**3),
                "mps_driver_allocated_bytes": float(14 * 1024**3),
                "mps_recommended_max_memory_bytes": float(17 * 1024**3),
            },
            candidate=candidate,
        )

    report = failed_feasibility_report(
        config=config,
        workload=_workload(config),
        candidate=candidate,
        error=FeasibilityMemoryLimitExceeded("approved limit"),
    )
    assert report["failure_kind"] == "mps_memory_limit"


def test_r3_does_not_promote_large_batches_without_headroom() -> None:
    config = _r3_config()
    report = run_feasibility(
        config=config,
        workload=_workload(config),
        samples=_samples(),
        encoder_factory=lambda _: _FastEncoder(),
        memory_reader=lambda: {
            "process_rss_bytes": float(2 * 1024**3),
            "mps_driver_allocated_bytes": float(13 * 1024**3),
            "mps_recommended_max_memory_bytes": float(18 * 1024**3),
        },
        candidate=FeasibilityCandidate("batch-promotion", 256, 4, 1),
    )

    assert report["status"] == "failed"
    trials = report["trials"]
    assert isinstance(trials, list)
    assert trials[0]["mps_headroom_fraction"] < 0.30


def test_r3_rejects_invalid_encoder_vectors_and_publishes_a_terminal_report(
    tmp_path: Path,
) -> None:
    config = _r3_config()
    candidate = FeasibilityCandidate("single", 256, 1, 1)
    with pytest.raises(EmbeddingValidationError, match="wrong dimension"):
        run_feasibility(
            config=config,
            workload=_workload(config),
            samples=_samples(),
            encoder_factory=lambda _: _WrongVectorEncoder(),
            memory_reader=lambda: {
                "process_rss_bytes": float(1 * 1024**3),
                "mps_driver_allocated_bytes": 0.0,
                "mps_recommended_max_memory_bytes": float(18 * 1024**3),
            },
            candidate=candidate,
        )

    output_path = tmp_path / "candidate.json"
    failure = failed_feasibility_report(
        config=config,
        workload=_workload(config),
        candidate=candidate,
        error=TimeoutError("operator stopped the candidate"),
    )
    write_feasibility_report(failure, output_path)
    assert output_path.is_file()
    assert '"failure_kind": "timeout"' in output_path.read_text(encoding="utf-8")


def test_terminal_failure_report_classifies_a_cancellation() -> None:
    report = failed_feasibility_report(
        config=_r3_config(),
        workload=_workload(_r3_config()),
        candidate=FeasibilityCandidate("single", 256, 1, 1),
        error=KeyboardInterrupt(),
    )

    assert report["failure_kind"] == "cancelled"


class _WrongVectorEncoder(_FastEncoder):
    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple((1.0,) for _ in texts)


def _r3_config() -> FeasibilityConfig:
    return FeasibilityConfig(
        schema_version="1",
        config_id="feasibility-r3",
        state="frozen",
        content_checksum=_CHECKSUM,
        revision="r3",
        encoder_config_id="qwen-r3",
        encoder_config_checksum=_CHECKSUM,
        image_count=24,
        text_count=24,
        query_count=12,
        batch_candidates=(1, 2, 4, 8),
        warmup_runs=1,
        measured_repetitions=2,
        max_process_memory_gib=20,
        minimum_repeat_cosine=0.999,
        maximum_catalog_hours=8,
        visual_token_candidates=(256, 512, 768),
        mps_memory_fraction=0.75,
        minimum_mps_headroom_fraction=0.30,
        candidate_timeout_seconds=900,
    )


def _workload(config: FeasibilityConfig) -> FeasibilityWorkloadConfig:
    return FeasibilityWorkloadConfig(
        schema_version="1",
        config_id="workload-r3",
        state="frozen",
        content_checksum=_CHECKSUM,
        revision="r3",
        feasibility_config_id=config.config_id,
        feasibility_config_checksum=config.content_checksum,
        catalog_path=PurePosixPath("data/catalog.jsonl"),
        eligible_set_path=PurePosixPath("data/eligible.json"),
        metadata_documents_path=PurePosixPath("data/metadata.jsonl"),
        image_outcomes_path=PurePosixPath("data/images.json"),
        image_dir=PurePosixPath("data/images"),
        output_dir=PurePosixPath("data/output"),
        product_groups=_GROUPS,
        examples_per_group=4,
        queries=tuple(f"query {index}" for index in range(12)),
    )


def _samples() -> tuple[FeasibilitySample, ...]:
    return tuple(
        FeasibilitySample(
            family=family,
            product_group_name=group,
            input=EmbeddingInputRecord(
                canonical_id=f"hm:{index:010d}",
                document=f"document {index}",
                document_checksum=_CHECKSUM,
                image_path=Path(f"/tmp/{index}.jpg"),
                image_checksum=_CHECKSUM,
            ),
        )
        for index, (family, group) in enumerate(
            item for item in _GROUPS.items() for _ in range(4)
        )
    )
