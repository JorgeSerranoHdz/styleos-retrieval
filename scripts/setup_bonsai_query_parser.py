"""Download and verify the pinned Bonsai 2 GGUF and Prism llama.cpp runtime.

This setup command only downloads files. It never loads or runs the model.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from styleos.bonsai_expansion import (
    MODEL_FILENAME,
    MODEL_SHA256,
    SERVER_ARCHIVE_SHA256,
    artifact_paths,
    load_bonsai_config,
    sha256_file,
    verify_artifacts,
)


def download_archive(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == SERVER_ARCHIVE_SHA256:
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    with (
        urllib.request.urlopen(url, timeout=30) as response,
        partial.open("wb") as target,
    ):
        shutil.copyfileobj(response, target)
    if sha256_file(partial) != SERVER_ARCHIVE_SHA256:
        raise RuntimeError("downloaded fork archive SHA-256 mismatch")
    partial.replace(destination)


def download_model(destination: Path) -> None:
    """Resume direct HTTPS transfer and publish it only after hash verification."""
    if destination.is_file():
        if (
            destination.stat().st_size == 7206168928
            and sha256_file(destination) == MODEL_SHA256
        ):
            return
        raise RuntimeError(
            "existing pinned GGUF differs; resolve it before overwriting"
        )
    partial = destination.with_suffix(destination.suffix + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/"
        "65f27a86966957c534ea6ad12149286e01ca7cc0/"
        f"{MODEL_FILENAME}?download=true"
    )
    subprocess.run(
        [
            "/usr/bin/curl",
            "--fail",
            "--location",
            "--continue-at",
            "-",
            "--retry",
            "6",
            "--retry-all-errors",
            "--connect-timeout",
            "30",
            "--output",
            str(partial),
            url,
        ],
        check=True,
    )
    if partial.stat().st_size != 7206168928 or sha256_file(partial) != MODEL_SHA256:
        raise RuntimeError(
            "resumed HTTPS GGUF transfer differs from the pinned checksum"
        )
    partial.replace(destination)


def install_binary(archive: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="bonsai-extract-", dir=destination.parent
    ) as staging:
        unpacked = Path(staging)
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(unpacked, filter="data")
        matches = [path for path in unpacked.rglob("llama-server") if path.is_file()]
        if len(matches) != 1:
            raise RuntimeError(
                "expected exactly one llama-server in the pinned archive"
            )
        os.replace(matches[0].parent, destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preflight", "download"])
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/evaluation/bonsai2-query-expansion-r9.json",
    )
    args = parser.parse_args()
    config = load_bonsai_config(args.config, ROOT)
    paths = artifact_paths(config, ROOT)
    if args.mode == "preflight":
        report = verify_artifacts(config, ROOT)
        print(json.dumps(report, sort_keys=True))
        return 0 if report["ready"] else 2
    download_model(paths["model"])
    download_archive(str(config.payload["server_archive_url"]), paths["archive"])
    install_binary(paths["archive"], paths["binary"].parent)
    if not paths["binary"].is_file():
        raise RuntimeError("llama-server missing from extracted fork archive")
    manifest = {
        "config_checksum": config.content_checksum,
        "model_sha256": MODEL_SHA256,
        "server_archive_sha256": SERVER_ARCHIVE_SHA256,
        "server_binary_sha256": sha256_file(paths["binary"]),
    }
    temporary = paths["manifest"].with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(paths["manifest"])
    report = verify_artifacts(config, ROOT)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
