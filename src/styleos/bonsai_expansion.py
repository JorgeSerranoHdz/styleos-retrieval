"""Frozen Bonsai 2 query-expansion contract and local artifact checks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from styleos.configuration import FrozenConfig, load_frozen_config

MODEL_ID = "prism-ml/Ternary-Bonsai-2-27B-gguf"
MODEL_REVISION = "65f27a86966957c534ea6ad12149286e01ca7cc0"
MODEL_FILENAME = "Ternary-Bonsai-2-27B-PQ2_0.gguf"
MODEL_BYTES = 7206168928
MODEL_SHA256 = "3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1"
SERVER_RELEASE = "prism-b10735-842b188"
SERVER_ARCHIVE = "llama-prism-b10735-842b188-bin-macos-arm64.tar.gz"
SERVER_ARCHIVE_SHA256 = (
    "a5c7a4d1f4f4ac7571aefdda5d1861e92ae196588dabb92525265d4c4ccbb7bb"
)
BUDGETS = {
    "bonsai2-query-expansion-r9": (
        "data/derived/evaluation/bonsai2-query-expansion-r9",
        11,
    ),
    "bonsai2-query-expansion-r10": (
        "data/derived/evaluation/bonsai2-query-expansion-r10",
        10.5,
    ),
    "bonsai2-query-expansion-r11": (
        "data/derived/evaluation/bonsai2-query-expansion-r11",
        10.5,
    ),
    "bonsai2-query-expansion-r12": (
        "data/derived/evaluation/bonsai2-query-expansion-r12",
        10.5,
    ),
    "bonsai2-query-expansion-r13": (
        "data/derived/evaluation/bonsai2-query-expansion-r13",
        10.5,
    ),
}
REVISED_WORD_LIMITS = {
    "bonsai2-query-expansion-r12": 18,
    "bonsai2-query-expansion-r13": 40,
}


def load_bonsai_config(path: Path, root: Path) -> FrozenConfig:
    """Reject drift from the preregistered, development-only comparison."""
    config = load_frozen_config(path)
    payload = config.payload
    if config.config_id not in BUDGETS or config.state != "frozen":
        raise ValueError("expected frozen Bonsai 2 r9 through r13 config")
    output_dir, minimum_memory = BUDGETS[config.config_id]
    pinned = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_filename": MODEL_FILENAME,
        "model_bytes": MODEL_BYTES,
        "model_sha256": MODEL_SHA256,
        "server_release": SERVER_RELEASE,
        "server_archive": SERVER_ARCHIVE,
        "server_archive_sha256": SERVER_ARCHIVE_SHA256,
        "server_archive_url": (
            f"https://github.com/PrismML-Eng/llama.cpp/releases/download/"
            f"{SERVER_RELEASE}/{SERVER_ARCHIVE}"
        ),
        "runtime_dir": "runtime/bonsai-query-parser",
        "output_dir": output_dir,
        "device": "metal",
        "dtype": "ternary-pq2_0",
        "schema_contract_id": "styleos.query_expansion.Expansion/v1",
        "seed": 42,
        "context_tokens": 2048,
        "max_new_tokens": 128,
        "maximum_run_seconds": 540,
        "maximum_start_seconds": 120,
        "maximum_query_seconds": 30,
        "minimum_available_memory_gib": minimum_memory,
    }
    for key, expected in pinned.items():
        if payload.get(key) != expected:
            raise ValueError(f"unapproved Bonsai 2 value: {key}")
    baseline = load_frozen_config(
        root / "configs/evaluation/qwen35-query-expansion-r6.json"
    )
    examples = payload.get("examples")
    if config.config_id in REVISED_WORD_LIMITS:
        if payload.get("max_brief_words") != REVISED_WORD_LIMITS[config.config_id]:
            raise ValueError("revised expansion word limit differs")
        if (
            not isinstance(examples, list)
            or len(examples) != 2
            or any(
                not isinstance(example, dict)
                or not isinstance(example.get("query"), str)
                or not isinstance(example.get("brief"), str)
                for example in examples
            )
        ):
            raise ValueError("revised prompt requires two complete expansion examples")
        if not isinstance(payload.get("system_prompt"), str) or not payload["system_prompt"]:
            raise ValueError("revised system prompt is required")
    else:
        for key in ("system_prompt", "examples"):
            if payload[key] != baseline.payload[key]:
                raise ValueError(f"Bonsai 2 must preserve the r6 {key}")
    baseline_queries = baseline.payload["queries"]
    if (
        not isinstance(baseline_queries, list)
        or payload["queries"] != baseline_queries[:14]
    ):
        raise ValueError("Bonsai 2 must use the fourteen r6 development queries")
    if config.config_id in REVISED_WORD_LIMITS:
        query_texts = {query["text"] for query in baseline_queries[:14]}
        if not isinstance(examples, list):
            raise ValueError("revised examples must be a list")
        if any(example["query"] in query_texts for example in examples):
            raise ValueError("revised examples overlap evaluated queries")
    return config


def artifact_paths(config: FrozenConfig, root: Path) -> dict[str, Path]:
    runtime = root / str(config.payload["runtime_dir"])
    return {
        "model": root / "models/bonsai-query-parser" / MODEL_FILENAME,
        "archive": runtime / SERVER_ARCHIVE,
        "binary": runtime / "bin/llama-server",
        "manifest": runtime / "manifest.json",
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def server_command(
    binary: Path, model: Path, port: int, context: int, seed: int, alias: str
) -> list[str]:
    """Use a bounded, non-thinking localhost server."""
    return [
        str(binary),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        str(context),
        "--jinja",
        "--alias",
        alias,
        "--seed",
        str(seed),
        "--temp",
        "0",
        "--min-p",
        "0",
        "--reasoning-budget",
        "0",
        "--reasoning-format",
        "none",
        "--chat-template-kwargs",
        '{"enable_thinking":false}',
    ]


def completion_text(response: dict) -> tuple[str, int | None]:
    """Reject malformed server responses before validating the expansion."""
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("expected one completion choice")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise TypeError("completion content must be text")
    usage = response.get("usage")
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return content, tokens if isinstance(tokens, int) else None


def strip_empty_thinking_wrapper(content: str) -> str:
    """Remove only an empty transport wrapper emitted by this server template.

    This never removes model reasoning or prose: a non-empty ``<think>`` block
    remains invalid evidence and is rejected by the strict expansion schema.
    """
    return re.sub(r"^\s*<think>\s*</think>\s*", "", content, count=1)


def verify_artifacts(config: FrozenConfig, root: Path) -> dict[str, object]:
    """Verify exact published weights and the locally recorded fork binary."""
    paths = artifact_paths(config, root)
    report: dict[str, object] = {"ready": False, "model_loaded": False}
    model = paths["model"]
    if not model.is_file() or model.stat().st_size != MODEL_BYTES:
        report["reason"] = "pinned GGUF file missing or wrong size"
        return report
    if sha256_file(model) != MODEL_SHA256:
        report["reason"] = "pinned GGUF SHA-256 mismatch"
        return report
    archive = paths["archive"]
    if not archive.is_file() or sha256_file(archive) != SERVER_ARCHIVE_SHA256:
        report["reason"] = "official fork archive missing or SHA-256 mismatch"
        return report
    binary = paths["binary"]
    manifest_path = paths["manifest"]
    if not binary.is_file() or not manifest_path.is_file():
        report["reason"] = "fork binary or installation manifest missing"
        return report
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        report["reason"] = "installation manifest invalid"
        return report
    if (
        not isinstance(manifest.get("config_checksum"), str)
        or not manifest["config_checksum"]
        or manifest.get("model_sha256") != MODEL_SHA256
        or manifest.get("server_archive_sha256") != SERVER_ARCHIVE_SHA256
        or manifest.get("server_binary_sha256") != sha256_file(binary)
    ):
        report["reason"] = "installation manifest or binary differs"
        return report
    report.update(
        {
            "ready": True,
            "model_sha256": MODEL_SHA256,
            "server_binary_sha256": manifest["server_binary_sha256"],
        }
    )
    return report
