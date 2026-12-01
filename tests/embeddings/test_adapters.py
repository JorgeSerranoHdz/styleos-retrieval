"""Tests that real adapter boundaries remain safe before model setup."""

from __future__ import annotations

import importlib
import importlib.metadata
from pathlib import Path, PurePosixPath

import pytest

from styleos.embeddings.adapters import (
    EncoderDependencyError,
    EncoderRuntimeError,
    Qwen3VLEmbeddingAdapter,
    _require_exact_dependency_versions,
)
from styleos.embeddings.config import EncoderConfig


def test_qwen_adapter_fails_before_any_unapproved_dependency_setup(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    config = EncoderConfig(
        schema_version="1",
        config_id="qwen-r1",
        state="frozen",
        content_checksum="sha256:" + "a" * 64,
        revision="r1",
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        model_revision="9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        checkpoint_cache_dir=PurePosixPath("models/huggingface"),
        adapter="qwen3_vl_official_local",
        device="mps",
        dtype="bfloat16",
        output_dimension=2048,
        normalize_l2=True,
        local_files_only=True,
        prompts={
            "query": "Retrieve fashion products relevant to the user's request.",
            "product_text": "Represent this fashion product for retrieval.",
            "product_image": "Represent this fashion product image for retrieval.",
        },
        dependency_versions={"torch": "2.8.0"},
    )
    real_import = importlib.import_module

    def blocked_import(name: str):
        if name == "torch":
            raise ModuleNotFoundError(name)
        return real_import(name)

    monkeypatch.setattr(importlib, "import_module", blocked_import)

    with pytest.raises(EncoderDependencyError, match="setup approval"):
        Qwen3VLEmbeddingAdapter(config, batch_size=1, project_root=Path.cwd())


def test_qwen_adapter_rejects_an_unpinned_runtime_version(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(importlib.metadata, "version", lambda package: "0.0.0")

    with pytest.raises(EncoderRuntimeError, match="expected 2.8.0"):
        _require_exact_dependency_versions({"torch": "2.8.0"})


def test_qwen_adapter_rejects_a_visual_budget_outside_the_frozen_contract() -> None:
    config = EncoderConfig(
        schema_version="1",
        config_id="qwen-r3",
        state="frozen",
        content_checksum="sha256:" + "a" * 64,
        revision="r3",
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        model_revision="9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        checkpoint_cache_dir=PurePosixPath("models/huggingface"),
        adapter="qwen3_vl_official_local",
        device="mps",
        dtype="bfloat16",
        output_dimension=2048,
        normalize_l2=True,
        local_files_only=True,
        prompts={
            "query": "Retrieve fashion products relevant to the user's request.",
            "product_text": "Represent this fashion product for retrieval.",
            "product_image": "Represent this fashion product image for retrieval.",
        },
        dependency_versions={"torch": "2.8.0"},
        max_pixels=256 * 1024,
        allowed_visual_token_budgets=(256,),
    )

    with pytest.raises(EncoderRuntimeError, match="not approved"):
        Qwen3VLEmbeddingAdapter(
            config,
            batch_size=1,
            project_root=Path.cwd(),
            visual_token_budget=512,
        )
