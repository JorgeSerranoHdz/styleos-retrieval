"""Bonsai setup must fail closed on provenance drift before any model load."""

from __future__ import annotations

import json
from pathlib import Path

from styleos.bonsai_expansion import (
    completion_text,
    load_bonsai_config,
    server_command,
    sha256_file,
    strip_empty_thinking_wrapper,
    verify_artifacts,
)


def test_bonsai_contract_keeps_original_development_queries() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_bonsai_config(
        root / "configs/evaluation/bonsai2-query-expansion-r9.json", root
    )
    queries = config.payload["queries"]
    assert isinstance(queries, list)
    assert len(queries) == 14
    assert all(q["split"] == "development" for q in queries)
    assert config.payload["model_bytes"] == 7206168928

    revised = load_bonsai_config(
        root / "configs/evaluation/bonsai2-query-expansion-r12.json", root
    )
    assert revised.payload["queries"] == queries
    assert revised.payload["max_brief_words"] == 18
    assert revised.payload["model_sha256"] == config.payload["model_sha256"]

    richer = load_bonsai_config(
        root / "configs/evaluation/bonsai2-query-expansion-r13.json", root
    )
    assert richer.payload["queries"] == queries
    assert richer.payload["max_brief_words"] == 40
    assert richer.payload["model_sha256"] == config.payload["model_sha256"]


def test_artifact_verification_checks_binary_and_manifest(
    tmp_path, monkeypatch
) -> None:
    import styleos.bonsai_expansion as module

    root = Path(__file__).resolve().parents[1]
    config = load_bonsai_config(
        root / "configs/evaluation/bonsai2-query-expansion-r9.json", root
    )
    monkeypatch.setattr(module, "MODEL_BYTES", 5)
    model = tmp_path / "models/bonsai-query-parser" / module.MODEL_FILENAME
    model.parent.mkdir(parents=True)
    model.write_bytes(b"model")
    monkeypatch.setattr(module, "MODEL_SHA256", sha256_file(model))
    archive = tmp_path / "runtime/bonsai-query-parser" / module.SERVER_ARCHIVE
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"archive")
    monkeypatch.setattr(module, "SERVER_ARCHIVE_SHA256", sha256_file(archive))
    binary = archive.parent / "bin/llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"binary")
    manifest = archive.parent / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "config_checksum": config.content_checksum,
                "model_sha256": sha256_file(model),
                "server_archive_sha256": sha256_file(archive),
                "server_binary_sha256": sha256_file(binary),
            }
        )
    )
    assert verify_artifacts(config, tmp_path)["ready"] is True
    manifest.write_text(
        json.dumps(
            {
                "config_checksum": "historical-setup-config",
                "model_sha256": sha256_file(model),
                "server_archive_sha256": sha256_file(archive),
                "server_binary_sha256": sha256_file(binary),
            }
        )
    )
    assert verify_artifacts(config, tmp_path)["ready"] is True
    binary.write_bytes(b"tampered")
    assert verify_artifacts(config, tmp_path)["ready"] is False


def test_local_command_bounds_context_and_disables_thinking() -> None:
    command = server_command(
        Path("/bin/llama-server"), Path("/model.gguf"), 18765, 2048, 42, "test-alias"
    )
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--reasoning-budget") + 1] == "0"
    assert (
        command[command.index("--chat-template-kwargs") + 1]
        == '{"enable_thinking":false}'
    )
    assert command[command.index("-c") + 1] == "2048"
    assert command[command.index("--alias") + 1] == "test-alias"


def test_completion_requires_one_text_answer() -> None:
    response = {
        "choices": [{"message": {"content": '{"brief":"dark denim"}'}}],
        "usage": {"completion_tokens": 11},
    }
    assert completion_text(response) == ('{"brief":"dark denim"}', 11)


def test_only_empty_thinking_transport_wrapper_is_stripped() -> None:
    assert strip_empty_thinking_wrapper(
        '<think>\n\n</think>\n\n{"brief":"dark denim"}'
    ) == '{"brief":"dark denim"}'
    assert strip_empty_thinking_wrapper(
        '<think>analysis</think>{"brief":"dark denim"}'
    ).startswith("<think>analysis")
