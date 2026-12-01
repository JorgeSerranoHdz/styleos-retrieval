"""Deterministic inputs and resumable dual-modality embedding publication."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from styleos.canonical import canonical_content_bytes
from styleos.embeddings.config import EmbeddingJobConfig
from styleos.embeddings.contracts import EncoderAdapter, validate_embedding_batch

_CANONICAL_PREFIX = "hm:"
_FLOAT_SIZE = 4


class EmbeddingGenerationError(RuntimeError):
    """Raised when an embedding run cannot safely resume or publish."""


@dataclass(frozen=True, slots=True)
class EmbeddingInputRecord:
    """Exact paired text/image evidence for one ordered canonical product."""

    canonical_id: str
    document: str
    document_checksum: str
    image_path: Path
    image_checksum: str


@dataclass(frozen=True, slots=True)
class EmbeddingInputSet:
    """Ordered common inputs with a path-independent deterministic identity."""

    records: tuple[EmbeddingInputRecord, ...]
    content_checksum: str


@dataclass(frozen=True, slots=True)
class EmbeddingGenerationResult:
    """Compact current outcome of a finite generation attempt."""

    status: str
    completed_chunks: int
    total_chunks: int
    output_dir: Path


def load_embedding_inputs(
    *,
    eligible_set_path: Path,
    metadata_documents_path: Path,
    image_outcomes_path: Path,
    image_dir: Path,
) -> EmbeddingInputSet:
    """Resolve exact eligible IDs to validated text and acquisition evidence."""

    eligible = _read_object(eligible_set_path)
    if eligible.get("schema_version") != "1":
        raise EmbeddingGenerationError("eligible set schema_version is unsupported")
    if eligible.get("set_kind") not in {
        "image_and_metadata_eligible_products",
        "retrieval_admitted_products",
    }:
        raise EmbeddingGenerationError("eligible set has the wrong kind")
    raw_ids = eligible.get("canonical_ids")
    if not isinstance(raw_ids, list) or not all(
        isinstance(item, str) for item in raw_ids
    ):
        raise EmbeddingGenerationError("eligible canonical_ids must be a string list")
    canonical_ids = tuple(raw_ids)
    if not canonical_ids or len(set(canonical_ids)) != len(canonical_ids):
        raise EmbeddingGenerationError(
            "eligible canonical_ids must be non-empty and unique"
        )

    documents: dict[str, tuple[str, str]] = {}
    for line in metadata_documents_path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise EmbeddingGenerationError("metadata document rows must be objects")
        canonical_id = value.get("canonical_id")
        document = value.get("document")
        checksum = value.get("checksum")
        if not all(
            isinstance(item, str) for item in (canonical_id, document, checksum)
        ):
            raise EmbeddingGenerationError("metadata document identity is malformed")
        assert isinstance(canonical_id, str)
        assert isinstance(document, str)
        assert isinstance(checksum, str)
        if canonical_id in documents:
            raise EmbeddingGenerationError("metadata documents contain duplicate IDs")
        if _checksum(document.encode("utf-8")) != checksum:
            raise EmbeddingGenerationError("metadata document checksum mismatch")
        documents[canonical_id] = (document, checksum)

    acquisition = _read_object(image_outcomes_path)
    raw_outcomes = acquisition.get("outcomes")
    if not isinstance(raw_outcomes, list):
        raise EmbeddingGenerationError("image outcomes must contain a list")
    image_checksums: dict[str, str] = {}
    for raw_outcome in raw_outcomes:
        if not isinstance(raw_outcome, dict) or raw_outcome.get("status") != "success":
            continue
        canonical_id = raw_outcome.get("canonical_id")
        checksum = raw_outcome.get("byte_checksum")
        if not isinstance(canonical_id, str) or not isinstance(checksum, str):
            raise EmbeddingGenerationError("successful image outcome lacks identity")
        if canonical_id in image_checksums:
            raise EmbeddingGenerationError(
                "image outcomes contain duplicate successful IDs"
            )
        image_checksums[canonical_id] = checksum

    records: list[EmbeddingInputRecord] = []
    identity_rows: list[dict[str, str]] = []
    for canonical_id in canonical_ids:
        if not canonical_id.startswith(_CANONICAL_PREFIX):
            raise EmbeddingGenerationError("eligible ID is not an H&M canonical ID")
        article_id = canonical_id.removeprefix(_CANONICAL_PREFIX)
        document_evidence = documents.get(canonical_id)
        image_checksum = image_checksums.get(canonical_id)
        if document_evidence is None or image_checksum is None:
            raise EmbeddingGenerationError("eligible ID lacks text or image evidence")
        image_path = image_dir / f"{article_id}.jpg"
        if not image_path.is_file():
            raise EmbeddingGenerationError("eligible image file is missing")
        if _file_checksum(image_path) != image_checksum:
            raise EmbeddingGenerationError("eligible image checksum mismatch")
        document, document_checksum = document_evidence
        records.append(
            EmbeddingInputRecord(
                canonical_id=canonical_id,
                document=document,
                document_checksum=document_checksum,
                image_path=image_path,
                image_checksum=image_checksum,
            )
        )
        identity_rows.append(
            {
                "canonical_id": canonical_id,
                "document_checksum": document_checksum,
                "image_checksum": image_checksum,
            }
        )
    return EmbeddingInputSet(
        records=tuple(records),
        content_checksum=_checksum(canonical_content_bytes(identity_rows)),
    )


def run_embedding_generation(
    *,
    inputs: EmbeddingInputSet,
    encoder: EncoderAdapter,
    config: EmbeddingJobConfig,
    output_dir: Path,
    stop_after_chunks: int | None = None,
) -> EmbeddingGenerationResult:
    """Generate paired chunks, resume exact work and publish complete matrices."""

    if len(inputs.records) != config.expected_count:
        raise EmbeddingGenerationError("input count differs from frozen job config")
    if config.artifact_mode == "official" and config.revision != "r2":
        raise EmbeddingGenerationError(
            "legacy official jobs lack the closed visual and metadata contract"
        )
    if (
        config.expected_input_checksum is not None
        and inputs.content_checksum != config.expected_input_checksum
    ):
        raise EmbeddingGenerationError("input checksum differs from frozen job config")
    if stop_after_chunks is not None and stop_after_chunks < 1:
        raise ValueError("stop_after_chunks must be positive")
    runtime = encoder.describe_runtime()
    if (
        config.artifact_mode == "official"
        and runtime.get("adapter") == "deterministic_fake"
    ):
        raise EmbeddingGenerationError(
            "fake encoders cannot publish official artifacts"
        )
    runtime_dimension = runtime.get("output_dimension")
    if runtime_dimension != str(config.output_dimension):
        raise EmbeddingGenerationError(
            "runtime dimension differs from frozen job config"
        )
    if config.visual_token_budget is not None and runtime.get(
        "visual_token_budget"
    ) != str(config.visual_token_budget):
        raise EmbeddingGenerationError(
            "runtime visual token budget differs from frozen job config"
        )

    total_chunks = (len(inputs.records) + config.chunk_size - 1) // config.chunk_size
    signature = _checksum(
        canonical_content_bytes(
            {
                "job_config_checksum": config.content_checksum,
                "input_checksum": inputs.content_checksum,
                "runtime": dict(sorted(runtime.items())),
            }
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.json"
    manifest_path = output_dir / "embedding-manifest.json"

    progress = _load_or_initialize_progress(
        progress_path=progress_path,
        run_id=config.run_id,
        signature=signature,
        artifact_mode=config.artifact_mode,
        total_rows=len(inputs.records),
        total_chunks=total_chunks,
        chunk_size=config.chunk_size,
        dimension=config.output_dimension,
    )
    completed = _completed_by_index(progress)
    _validate_completed_chunks(output_dir, completed, config.output_dimension)
    completed_chunks = progress.get("completed_chunks")
    if not isinstance(completed_chunks, list):
        raise EmbeddingGenerationError("progress.json completed_chunks must be a list")

    if manifest_path.exists():
        _validate_final_manifest(manifest_path, signature, output_dir)
        return EmbeddingGenerationResult(
            "complete", len(completed), total_chunks, output_dir
        )

    chunks_completed_this_attempt = 0
    for chunk_index in range(total_chunks):
        if chunk_index in completed:
            continue
        start = chunk_index * config.chunk_size
        stop = min(start + config.chunk_size, len(inputs.records))
        records = inputs.records[start:stop]
        texts = tuple(record.document for record in records)
        images = tuple(record.image_path for record in records)
        textual = validate_embedding_batch(
            encoder.encode_product_texts(texts), len(records)
        )
        visual = validate_embedding_batch(
            encoder.encode_product_images(images), len(records)
        )
        entry = _write_chunk_pair(
            output_dir=output_dir,
            chunk_index=chunk_index,
            start=start,
            stop=stop,
            textual=textual,
            visual=visual,
        )
        completed_chunks.append(entry)
        _atomic_json(progress_path, progress)
        completed[chunk_index] = entry
        chunks_completed_this_attempt += 1
        if stop_after_chunks == chunks_completed_this_attempt:
            return EmbeddingGenerationResult(
                "incomplete", len(completed), total_chunks, output_dir
            )

    ordered_entries = tuple(completed[index] for index in range(total_chunks))
    textual_path = output_dir / "textual-products.f32.npy"
    visual_path = output_dir / "visual-products.f32.npy"
    textual_checksum = _assemble_npy(
        output_path=textual_path,
        entries=ordered_entries,
        modality="textual",
        rows=len(inputs.records),
        dimension=config.output_dimension,
        root=output_dir,
    )
    visual_checksum = _assemble_npy(
        output_path=visual_path,
        entries=ordered_entries,
        modality="visual",
        rows=len(inputs.records),
        dimension=config.output_dimension,
        root=output_dir,
    )
    product_ids_path = output_dir / "product-ids.json"
    _atomic_json(
        product_ids_path,
        {
            "schema_version": "1",
            "canonical_ids": [record.canonical_id for record in inputs.records],
        },
    )
    manifest = {
        "schema_version": "1",
        "status": "complete" if config.artifact_mode == "official" else "test_complete",
        "run_id": config.run_id,
        "run_signature": signature,
        "artifact_mode": config.artifact_mode,
        "job_config_checksum": config.content_checksum,
        "input_checksum": inputs.content_checksum,
        "metadata_variant": config.metadata_variant,
        "visual_token_budget": config.visual_token_budget,
        "row_count": len(inputs.records),
        "dimension": config.output_dimension,
        "dtype": "float32",
        "l2_normalized": True,
        "runtime": dict(sorted(runtime.items())),
        "artifacts": {
            textual_path.name: textual_checksum,
            visual_path.name: visual_checksum,
            product_ids_path.name: _file_checksum(product_ids_path),
        },
        "chunks": list(ordered_entries),
    }
    _atomic_json(manifest_path, manifest)
    return EmbeddingGenerationResult("complete", total_chunks, total_chunks, output_dir)


def embedding_generation_status(output_dir: Path) -> Mapping[str, object]:
    """Return dependency-free progress suitable for a second Terminal window."""

    progress_path = output_dir / "progress.json"
    manifest_path = output_dir / "embedding-manifest.json"
    if not progress_path.exists():
        return {"status": "not_started", "output_dir": str(output_dir)}
    progress = _read_object(progress_path)
    completed = progress.get("completed_chunks")
    total_chunks = progress.get("total_chunks")
    if not isinstance(completed, list) or not isinstance(total_chunks, int):
        raise EmbeddingGenerationError("progress file is malformed")
    status = "complete" if manifest_path.exists() else "running_or_interrupted"
    return {
        "status": status,
        "run_id": progress.get("run_id"),
        "completed_chunks": len(completed),
        "total_chunks": total_chunks,
        "completed_rows": max((int(item["stop"]) for item in completed), default=0),
        "total_rows": progress.get("total_rows"),
        "output_dir": str(output_dir),
    }


def _load_or_initialize_progress(
    *,
    progress_path: Path,
    run_id: str,
    signature: str,
    artifact_mode: str,
    total_rows: int,
    total_chunks: int,
    chunk_size: int,
    dimension: int,
) -> dict[str, object]:
    if progress_path.exists():
        progress = _read_object(progress_path)
        expected = {
            "run_id": run_id,
            "run_signature": signature,
            "artifact_mode": artifact_mode,
            "total_rows": total_rows,
            "total_chunks": total_chunks,
            "chunk_size": chunk_size,
            "dimension": dimension,
        }
        if any(progress.get(key) != value for key, value in expected.items()):
            raise EmbeddingGenerationError("progress identity differs from current run")
        if not isinstance(progress.get("completed_chunks"), list):
            raise EmbeddingGenerationError("progress completed_chunks is malformed")
        return progress
    progress = {
        "schema_version": "1",
        "run_id": run_id,
        "run_signature": signature,
        "artifact_mode": artifact_mode,
        "total_rows": total_rows,
        "total_chunks": total_chunks,
        "chunk_size": chunk_size,
        "dimension": dimension,
        "completed_chunks": [],
    }
    _atomic_json(progress_path, progress)
    return progress


def _completed_by_index(progress: Mapping[str, object]) -> dict[int, dict[str, object]]:
    raw_entries = progress.get("completed_chunks")
    if not isinstance(raw_entries, list):
        raise EmbeddingGenerationError("progress completed_chunks is malformed")
    completed: dict[int, dict[str, object]] = {}
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, dict) or not isinstance(
            raw_entry.get("index"), int
        ):
            raise EmbeddingGenerationError("progress chunk entry is malformed")
        index = raw_entry["index"]
        if index in completed:
            raise EmbeddingGenerationError("progress contains duplicate chunk indexes")
        completed[index] = raw_entry
    return completed


def _write_chunk_pair(
    *,
    output_dir: Path,
    chunk_index: int,
    start: int,
    stop: int,
    textual: Sequence[Sequence[float]],
    visual: Sequence[Sequence[float]],
) -> dict[str, object]:
    entry: dict[str, object] = {"index": chunk_index, "start": start, "stop": stop}
    for modality, vectors in (("textual", textual), ("visual", visual)):
        relative = Path("chunks") / modality / f"chunk-{chunk_index:06d}.f32"
        content = _matrix_bytes(vectors)
        _atomic_bytes(output_dir / relative, content)
        entry[modality] = {
            "path": relative.as_posix(),
            "byte_checksum": _checksum(content),
            "byte_size": len(content),
        }
    return entry


def _validate_completed_chunks(
    output_dir: Path,
    completed: Mapping[int, Mapping[str, object]],
    dimension: int,
) -> None:
    for entry in completed.values():
        start, stop = entry.get("start"), entry.get("stop")
        if not isinstance(start, int) or not isinstance(stop, int) or stop <= start:
            raise EmbeddingGenerationError("completed chunk row range is invalid")
        expected_size = (stop - start) * dimension * _FLOAT_SIZE
        for modality in ("textual", "visual"):
            evidence = entry.get(modality)
            if not isinstance(evidence, Mapping):
                raise EmbeddingGenerationError(
                    "completed chunk lacks modality evidence"
                )
            relative = evidence.get("path")
            checksum = evidence.get("byte_checksum")
            byte_size = evidence.get("byte_size")
            if not isinstance(relative, str) or not isinstance(checksum, str):
                raise EmbeddingGenerationError("completed chunk evidence is malformed")
            path = output_dir / relative
            if (
                byte_size != expected_size
                or not path.is_file()
                or path.stat().st_size != expected_size
            ):
                raise EmbeddingGenerationError("completed chunk byte size is invalid")
            if _file_checksum(path) != checksum:
                raise EmbeddingGenerationError("completed chunk checksum mismatch")


def _assemble_npy(
    *,
    output_path: Path,
    entries: Sequence[Mapping[str, object]],
    modality: str,
    rows: int,
    dimension: int,
    root: Path,
) -> str:
    temporary = output_path.with_suffix(output_path.suffix + ".incomplete")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with temporary.open("wb") as target:
        header = _npy_header(rows, dimension)
        target.write(header)
        digest.update(header)
        for entry in entries:
            evidence = entry[modality]
            if not isinstance(evidence, Mapping) or not isinstance(
                evidence.get("path"), str
            ):
                raise EmbeddingGenerationError("chunk manifest cannot assemble matrix")
            content = (root / evidence["path"]).read_bytes()
            target.write(content)
            digest.update(content)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, output_path)
    return f"sha256:{digest.hexdigest()}"


def _npy_header(rows: int, dimension: int) -> bytes:
    magic = b"\x93NUMPY"
    version = b"\x01\x00"
    header = (
        f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {dimension}), }}"
    ).encode("latin1")
    padding = (-(len(magic) + len(version) + 2 + len(header) + 1)) % 16
    rendered = header + b" " * padding + b"\n"
    if len(rendered) > 65535:
        raise EmbeddingGenerationError("npy header is unexpectedly large")
    return magic + version + struct.pack("<H", len(rendered)) + rendered


def _matrix_bytes(vectors: Sequence[Sequence[float]]) -> bytes:
    values = array("f", (float(value) for vector in vectors for value in vector))
    if values.itemsize != _FLOAT_SIZE:
        raise EmbeddingGenerationError("platform float32 storage is unavailable")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _validate_final_manifest(manifest_path: Path, signature: str, root: Path) -> None:
    manifest = _read_object(manifest_path)
    if manifest.get("run_signature") != signature:
        raise EmbeddingGenerationError(
            "final manifest identity differs from current run"
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise EmbeddingGenerationError("final manifest artifacts are malformed")
    for name, checksum in artifacts.items():
        if not isinstance(name, str) or not isinstance(checksum, str):
            raise EmbeddingGenerationError("final manifest checksum is malformed")
        path = root / name
        if not path.is_file() or _file_checksum(path) != checksum:
            raise EmbeddingGenerationError("final artifact checksum mismatch")


def _read_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EmbeddingGenerationError(f"{path.name} must contain a JSON object")
    return value


def _atomic_json(path: Path, value: object) -> None:
    content = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _atomic_bytes(path, content)


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    with temporary.open("wb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def _checksum(content: bytes) -> str:
    return f"sha256:{hashlib.sha256(content).hexdigest()}"


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"
