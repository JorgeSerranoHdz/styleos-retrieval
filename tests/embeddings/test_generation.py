"""Integration tests for dependency-free resumable embedding publication."""

from __future__ import annotations

import ast
import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from styleos.embeddings.config import EmbeddingJobConfig
from styleos.embeddings.contracts import DeterministicFakeEncoder
from styleos.embeddings.generation import (
    EmbeddingGenerationError,
    EmbeddingInputRecord,
    EmbeddingInputSet,
    embedding_generation_status,
    load_embedding_inputs,
    run_embedding_generation,
)

_CHECKSUM = "sha256:" + "a" * 64


class CountingFakeEncoder(DeterministicFakeEncoder):
    def __init__(self) -> None:
        self.text_batches: list[tuple[str, ...]] = []
        self.image_batches: list[tuple[Path, ...]] = []

    def encode_product_texts(self, texts):  # type: ignore[no-untyped-def]
        self.text_batches.append(tuple(texts))
        return super().encode_product_texts(texts)

    def encode_product_images(self, paths):  # type: ignore[no-untyped-def]
        self.image_batches.append(tuple(paths))
        return super().encode_product_images(paths)


class BudgetFakeEncoder(CountingFakeEncoder):
    def __init__(self, visual_token_budget: int) -> None:
        super().__init__()
        self.visual_token_budget = visual_token_budget

    def describe_runtime(self) -> dict[str, str]:
        return super().describe_runtime() | {
            "visual_token_budget": str(self.visual_token_budget)
        }


def _input_set(tmp_path: Path, count: int = 3) -> EmbeddingInputSet:
    records = []
    for index in range(count):
        image = tmp_path / f"{index}.jpg"
        image.write_bytes(f"image-{index}".encode())
        records.append(
            EmbeddingInputRecord(
                canonical_id=f"hm:{index:010d}",
                document=f"Product: item {index}",
                document_checksum="sha256:" + f"{index + 1:064x}",
                image_path=image,
                image_checksum="sha256:" + f"{index + 10:064x}",
            )
        )
    return EmbeddingInputSet(tuple(records), "sha256:" + "b" * 64)


def _job(*, expected_count: int = 3, artifact_mode: str = "test") -> EmbeddingJobConfig:
    return EmbeddingJobConfig(
        schema_version="1",
        config_id="embedding-job-r1",
        state="frozen",
        content_checksum="sha256:" + "c" * 64,
        revision="r1",
        run_id="test-run-r1",
        artifact_mode=artifact_mode,
        encoder_config_id="fake-r1",
        encoder_config_checksum=_CHECKSUM,
        expected_count=expected_count,
        output_dimension=2048,
        batch_size=1,
        chunk_size=2,
        eligible_set_path=PurePosixPath("data/eligible.json"),
        metadata_documents_path=PurePosixPath("data/documents.jsonl"),
        image_outcomes_path=PurePosixPath("data/outcomes.json"),
        image_dir=PurePosixPath("data/images"),
        output_dir=PurePosixPath("data/output"),
    )


def test_input_loader_preserves_eligible_order_and_evidence(tmp_path: Path) -> None:
    eligible = tmp_path / "eligible.json"
    documents = tmp_path / "documents.jsonl"
    outcomes = tmp_path / "outcomes.json"
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    ids = ("hm:0000000002", "hm:0000000001")
    eligible.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "set_kind": "image_and_metadata_eligible_products",
                "canonical_ids": ids,
            }
        ),
        encoding="utf-8",
    )
    rows = []
    image_rows = []
    for canonical_id in reversed(ids):
        document = f"Product: {canonical_id}"
        checksum = "sha256:" + hashlib.sha256(document.encode()).hexdigest()
        rows.append(
            json.dumps(
                {
                    "canonical_id": canonical_id,
                    "document": document,
                    "checksum": checksum,
                }
            )
        )
        article_id = canonical_id.removeprefix("hm:")
        (image_dir / f"{article_id}.jpg").write_bytes(b"image")
        image_rows.append(
            {
                "canonical_id": canonical_id,
                "status": "success",
                "byte_checksum": "sha256:" + hashlib.sha256(b"image").hexdigest(),
            }
        )
    documents.write_text("\n".join(rows) + "\n", encoding="utf-8")
    outcomes.write_text(json.dumps({"outcomes": image_rows}), encoding="utf-8")

    loaded = load_embedding_inputs(
        eligible_set_path=eligible,
        metadata_documents_path=documents,
        image_outcomes_path=outcomes,
        image_dir=image_dir,
    )

    assert tuple(record.canonical_id for record in loaded.records) == ids
    assert loaded.content_checksum.startswith("sha256:")


def test_input_loader_accepts_retrieval_admitted_set(tmp_path: Path) -> None:
    eligible = tmp_path / "eligible.json"
    documents = tmp_path / "documents.jsonl"
    outcomes = tmp_path / "outcomes.json"
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    canonical_id = "hm:0000000001"
    document = "Product: admitted product"
    image_bytes = b"image"
    eligible.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "set_kind": "retrieval_admitted_products",
                "canonical_ids": [canonical_id],
            }
        ),
        encoding="utf-8",
    )
    documents.write_text(
        json.dumps(
            {
                "canonical_id": canonical_id,
                "document": document,
                "checksum": "sha256:" + hashlib.sha256(document.encode()).hexdigest(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (image_dir / "0000000001.jpg").write_bytes(image_bytes)
    outcomes.write_text(
        json.dumps(
            {
                "outcomes": [
                    {
                        "canonical_id": canonical_id,
                        "status": "success",
                        "byte_checksum": "sha256:"
                        + hashlib.sha256(image_bytes).hexdigest(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_embedding_inputs(
        eligible_set_path=eligible,
        metadata_documents_path=documents,
        image_outcomes_path=outcomes,
        image_dir=image_dir,
    )

    assert [record.canonical_id for record in loaded.records] == [canonical_id]


def test_input_loader_rejects_image_bytes_that_differ_from_acquisition_evidence(
    tmp_path: Path,
) -> None:
    eligible = tmp_path / "eligible.json"
    documents = tmp_path / "documents.jsonl"
    outcomes = tmp_path / "outcomes.json"
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    canonical_id = "hm:0000000001"
    document = "Product: test"
    eligible.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "set_kind": "image_and_metadata_eligible_products",
                "canonical_ids": [canonical_id],
            }
        ),
        encoding="utf-8",
    )
    documents.write_text(
        json.dumps(
            {
                "canonical_id": canonical_id,
                "document": document,
                "checksum": "sha256:" + hashlib.sha256(document.encode()).hexdigest(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (image_dir / "0000000001.jpg").write_bytes(b"unexpected")
    outcomes.write_text(
        json.dumps(
            {
                "outcomes": [
                    {
                        "canonical_id": canonical_id,
                        "status": "success",
                        "byte_checksum": "sha256:"
                        + hashlib.sha256(b"expected").hexdigest(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(EmbeddingGenerationError, match="image checksum"):
        load_embedding_inputs(
            eligible_set_path=eligible,
            metadata_documents_path=documents,
            image_outcomes_path=outcomes,
            image_dir=image_dir,
        )


def test_runner_resumes_completed_chunks_and_publishes_two_npy_matrices(
    tmp_path: Path,
) -> None:
    inputs = _input_set(tmp_path)
    output = tmp_path / "output"
    first_encoder = CountingFakeEncoder()
    interrupted = run_embedding_generation(
        inputs=inputs,
        encoder=first_encoder,
        config=_job(),
        output_dir=output,
        stop_after_chunks=1,
    )
    first_chunk = output / "chunks/textual/chunk-000000.f32"
    first_chunk_stat = first_chunk.stat()

    assert interrupted.status == "incomplete"
    assert len(first_encoder.text_batches) == 1
    assert embedding_generation_status(output)["completed_rows"] == 2

    second_encoder = CountingFakeEncoder()
    completed = run_embedding_generation(
        inputs=inputs,
        encoder=second_encoder,
        config=_job(),
        output_dir=output,
    )

    assert completed.status == "complete"
    assert tuple(map(len, second_encoder.text_batches)) == (1,)
    assert first_chunk.stat().st_mtime_ns == first_chunk_stat.st_mtime_ns
    assert first_chunk.stat().st_ino == first_chunk_stat.st_ino
    assert embedding_generation_status(output)["status"] == "complete"
    manifest = json.loads((output / "embedding-manifest.json").read_text())
    assert manifest["status"] == "test_complete"
    assert manifest["row_count"] == 3
    for name in ("textual-products.f32.npy", "visual-products.f32.npy"):
        _assert_npy_shape(output / name, (3, 2048))


def test_runner_rejects_corrupt_completed_chunk(tmp_path: Path) -> None:
    inputs = _input_set(tmp_path)
    output = tmp_path / "output"
    run_embedding_generation(
        inputs=inputs,
        encoder=CountingFakeEncoder(),
        config=_job(),
        output_dir=output,
        stop_after_chunks=1,
    )
    chunk = output / "chunks/visual/chunk-000000.f32"
    chunk.write_bytes(chunk.read_bytes()[:-1] + b"x")

    with pytest.raises(EmbeddingGenerationError, match="checksum"):
        run_embedding_generation(
            inputs=inputs,
            encoder=CountingFakeEncoder(),
            config=_job(),
            output_dir=output,
        )


def test_fake_encoder_cannot_publish_official_artifacts(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingGenerationError, match="fake"):
        run_embedding_generation(
            inputs=_input_set(tmp_path, count=1),
            encoder=CountingFakeEncoder(),
            config=replace(
                _job(expected_count=1, artifact_mode="official"),
                revision="r2",
                visual_token_budget=256,
                metadata_variant="compact_core",
                expected_input_checksum=_input_set(tmp_path, count=1).content_checksum,
            ),
            output_dir=tmp_path / "output",
        )


def test_runner_rejects_runtime_visual_budget_mismatch(tmp_path: Path) -> None:
    inputs = _input_set(tmp_path, count=1)
    config = replace(
        _job(expected_count=1),
        revision="r2",
        visual_token_budget=256,
        metadata_variant="compact_core",
        expected_input_checksum=inputs.content_checksum,
    )

    with pytest.raises(EmbeddingGenerationError, match="visual token budget"):
        run_embedding_generation(
            inputs=inputs,
            encoder=BudgetFakeEncoder(768),
            config=config,
            output_dir=tmp_path / "output",
        )


def test_legacy_official_job_is_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingGenerationError, match="legacy official"):
        run_embedding_generation(
            inputs=_input_set(tmp_path, count=1),
            encoder=BudgetFakeEncoder(256),
            config=_job(expected_count=1, artifact_mode="official"),
            output_dir=tmp_path / "output",
        )


def _assert_npy_shape(path: Path, expected: tuple[int, int]) -> None:
    content = path.read_bytes()
    assert content[:6] == b"\x93NUMPY"
    header_length = struct.unpack("<H", content[8:10])[0]
    header = ast.literal_eval(content[10 : 10 + header_length].decode().strip())
    assert header["shape"] == expected
    assert header["descr"] == "<f4"
    assert len(content) == 10 + header_length + expected[0] * expected[1] * 4
