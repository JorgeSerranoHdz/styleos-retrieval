"""Tests for exact encoder, feasibility and embedding-job configuration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from styleos.configuration import FrozenConfig, config_checksum
from styleos.embeddings.config import (
    EmbeddingConfigError,
    EmbeddingJobConfig,
    EncoderConfig,
    FeasibilityConfig,
    load_embedding_job_config,
    load_encoder_config,
    load_feasibility_config,
    load_feasibility_workload_config,
    load_resolution_quality_pilot_config,
)

_CHECKSUM = "sha256:" + "a" * 64


def _frozen(
    config_id: str, payload: dict[str, object], *, state: str = "frozen"
) -> FrozenConfig:
    value = {
        "schema_version": "1",
        "config_id": config_id,
        "state": state,
        **payload,
    }
    return FrozenConfig.from_mapping(
        value | {"content_checksum": config_checksum(value)}
    )


def test_encoder_config_freezes_native_dimension_and_local_mps_runtime() -> None:
    config = EncoderConfig.from_frozen(
        _frozen(
            "qwen-r1",
            {
                "revision": "r1",
                "model_id": "Qwen/Qwen3-VL-Embedding-2B",
                "model_revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
                "checkpoint_cache_dir": "models/huggingface",
                "adapter": "qwen3_vl_sentence_transformers",
                "device": "mps",
                "dtype": "bfloat16",
                "output_dimension": 2048,
                "normalize_l2": True,
                "local_files_only": True,
                "prompts": {
                    "query": "Retrieve fashion products relevant to the user's request.",
                    "product_text": "Represent this fashion product for retrieval.",
                    "product_image": "Represent this fashion product image for retrieval.",
                },
                "dependency_versions": {"torch": "2.8.0"},
            },
        )
    )

    assert config.output_dimension == 2048
    assert config.device == "mps"
    with pytest.raises(TypeError):
        config.prompts["query"] = "changed"  # type: ignore[index]


def test_encoder_config_rejects_dimension_reduction_in_baseline() -> None:
    with pytest.raises(EmbeddingConfigError, match="2048"):
        EncoderConfig.from_frozen(
            _frozen(
                "qwen-r1",
                {
                    "revision": "r1",
                    "model_id": "Qwen/Qwen3-VL-Embedding-2B",
                    "model_revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
                    "checkpoint_cache_dir": "models/huggingface",
                    "adapter": "qwen3_vl_sentence_transformers",
                    "device": "mps",
                    "dtype": "bfloat16",
                    "output_dimension": 1024,
                    "normalize_l2": True,
                    "local_files_only": True,
                    "prompts": {
                        "query": "Retrieve fashion products relevant to the user's request.",
                        "product_text": "Represent this fashion product for retrieval.",
                        "product_image": "Represent this fashion product image for retrieval.",
                    },
                    "dependency_versions": {"torch": "2.8.0"},
                },
            )
        )


def test_feasibility_config_preserves_bounded_workload() -> None:
    config = FeasibilityConfig.from_frozen(
        _frozen(
            "feasibility-r1",
            {
                "revision": "r1",
                "encoder_config_id": "qwen-r1",
                "encoder_config_checksum": _CHECKSUM,
                "image_count": 24,
                "text_count": 24,
                "query_count": 12,
                "batch_candidates": [1, 2, 4, 8],
                "warmup_runs": 1,
                "measured_repetitions": 2,
                "max_process_memory_gib": 20,
                "minimum_repeat_cosine": 0.999,
                "maximum_catalog_hours": 8,
            },
            state="draft",
        )
    )

    assert config.batch_candidates == (1, 2, 4, 8)


def test_embedding_job_rejects_unsafe_or_unaligned_paths_and_chunks() -> None:
    valid = EmbeddingJobConfig(
        schema_version="1",
        config_id="job-r1",
        state="frozen",
        content_checksum=_CHECKSUM,
        revision="r1",
        run_id="embedding-run-r1",
        artifact_mode="test",
        encoder_config_id="qwen-r1",
        encoder_config_checksum=_CHECKSUM,
        expected_count=2,
        output_dimension=2048,
        batch_size=2,
        chunk_size=4,
        eligible_set_path=PurePosixPath("data/eligible.json"),
        metadata_documents_path=PurePosixPath("data/metadata.jsonl"),
        image_outcomes_path=PurePosixPath("data/images.json"),
        image_dir=PurePosixPath("data/images"),
        output_dir=PurePosixPath("data/output"),
    )

    with pytest.raises(EmbeddingConfigError, match="relative path"):
        replace(valid, output_dir=PurePosixPath("../outside"))
    with pytest.raises(EmbeddingConfigError, match="divisible"):
        replace(valid, chunk_size=3)


def test_r2_embedding_job_closes_visual_metadata_and_input_contract() -> None:
    valid = EmbeddingJobConfig(
        schema_version="1",
        config_id="job-r2",
        state="frozen",
        content_checksum=_CHECKSUM,
        revision="r2",
        run_id="embedding-run-r2",
        artifact_mode="test",
        encoder_config_id="qwen-r3",
        encoder_config_checksum=_CHECKSUM,
        expected_count=2,
        output_dimension=2048,
        batch_size=1,
        chunk_size=2,
        eligible_set_path=PurePosixPath("data/eligible.json"),
        metadata_documents_path=PurePosixPath("data/compact-core.jsonl"),
        image_outcomes_path=PurePosixPath("data/images.json"),
        image_dir=PurePosixPath("data/images"),
        output_dir=PurePosixPath("data/output-r2"),
        visual_token_budget=256,
        metadata_variant="compact_core",
        expected_input_checksum=_CHECKSUM,
    )

    with pytest.raises(EmbeddingConfigError, match="256 visual"):
        replace(valid, visual_token_budget=768)
    with pytest.raises(EmbeddingConfigError, match="compact_core"):
        replace(valid, metadata_variant="source_complete")


def test_checked_in_model_setup_configs_are_consistent_and_frozen() -> None:
    root = Path(__file__).resolve().parents[2]
    setup_dir = root / "configs" / "model-setup"
    r3_encoder = load_encoder_config(setup_dir / "qwen3-vl-embedding-2b-r3.json")
    r3_feasibility = load_feasibility_config(
        setup_dir / "qwen3-vl-local-feasibility-r3.json"
    )
    r3_workload = load_feasibility_workload_config(
        setup_dir / "qwen3-vl-feasibility-workload-r3.json"
    )
    assert r3_encoder.allowed_visual_token_budgets == (256, 512, 768)
    assert r3_feasibility.mps_memory_fraction == 0.75
    assert r3_workload.feasibility_config_checksum == r3_feasibility.content_checksum

    resolution_pilot = load_resolution_quality_pilot_config(
        setup_dir / "qwen3-vl-resolution-quality-pilot-r1.json"
    )
    assert resolution_pilot.visual_token_budgets == (256, 512, 768)
    assert sum(query.language == "es" for query in resolution_pilot.queries) == 8
    assert all("techno" not in query.text.lower() for query in resolution_pilot.queries)

    full_catalog_r2 = load_embedding_job_config(
        setup_dir / "qwen3-vl-full-catalog-embeddings-r2.json"
    )
    assert full_catalog_r2.visual_token_budget == 256
    assert full_catalog_r2.metadata_variant == "compact_core"
    assert full_catalog_r2.expected_count == 12_109
