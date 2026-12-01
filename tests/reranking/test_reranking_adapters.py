"""The real reranker must fail safely before any unapproved checkpoint setup."""

from __future__ import annotations

import importlib
from pathlib import Path, PurePosixPath

import pytest

from styleos.reranking.adapters import Qwen3VLRerankerAdapter, RerankerDependencyError
from styleos.reranking.config import RerankerConfig


def test_real_reranker_fails_before_model_setup_when_torch_is_unavailable(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    config = RerankerConfig(
        schema_version="1",
        config_id="fake-reranker-r1",
        state="frozen",
        content_checksum="sha256:" + "a" * 64,
        revision="r1",
        model_id="Qwen/Qwen3-VL-Reranker-2B",
        model_revision="c0dd8f4ba6ccf559b764ef7b8cc088d954e5c9fe",
        checkpoint_cache_dir=PurePosixPath("models/huggingface"),
        adapter="qwen3_vl_official_local",
        device="mps",
        dtype="bfloat16",
        local_files_only=True,
        visual_token_budget=256,
        max_sequence_length=10240,
        batch_size=1,
        smoke_pair_count=8,
        maximum_smoke_seconds=600,
        max_process_memory_gib=16.0,
        instruction="Retrieve relevant menswear.",
        dependency_versions={"torch": "2.8.0"},
    )
    real_import = importlib.import_module

    def blocked_import(name: str):
        if name == "torch":
            raise ModuleNotFoundError(name)
        return real_import(name)

    monkeypatch.setattr(importlib, "import_module", blocked_import)
    with pytest.raises(RerankerDependencyError, match="setup approval"):
        Qwen3VLRerankerAdapter(config, project_root=Path.cwd())
