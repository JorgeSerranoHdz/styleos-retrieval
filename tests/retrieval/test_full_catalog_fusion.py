"""Integration checks for the full-catalog matrix-to-Development bridge."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from styleos.embeddings.config import EmbeddingJobConfig
from styleos.embeddings.contracts import DeterministicFakeEncoder
from styleos.embeddings.generation import (
    EmbeddingInputRecord,
    EmbeddingInputSet,
    run_embedding_generation,
)
from styleos.retrieval.full_catalog_fusion import (
    build_development_pool_inventory,
    evaluate_development_fusion,
    load_completed_product_matrices,
    prepare_development_annotation_bundle,
    write_development_pool_inventory,
    write_development_ranking_bundle,
    write_development_rankings,
)


class BudgetFakeEncoder(DeterministicFakeEncoder):
    def describe_runtime(self) -> dict[str, str]:
        return super().describe_runtime() | {"visual_token_budget": "256"}


def _job() -> EmbeddingJobConfig:
    return EmbeddingJobConfig(
        schema_version="1", config_id="full-fake-r1", state="frozen",
        content_checksum="sha256:" + "a" * 64, revision="r2", run_id="full-fake-run",
        artifact_mode="test", encoder_config_id="fake", encoder_config_checksum="sha256:" + "b" * 64,
        expected_count=12, output_dimension=2048, batch_size=1, chunk_size=3,
        eligible_set_path=PurePosixPath("eligible.json"), metadata_documents_path=PurePosixPath("documents.jsonl"),
        image_outcomes_path=PurePosixPath("outcomes.json"), image_dir=PurePosixPath("images"), output_dir=PurePosixPath("output"),
        visual_token_budget=256, metadata_variant="compact_core",
        expected_input_checksum="sha256:" + "c" * 64,
    )


def _inputs(tmp_path: Path) -> EmbeddingInputSet:
    records = []
    for index in range(12):
        image = tmp_path / f"{index}.jpg"
        image.write_bytes(f"image-{index}".encode())
        records.append(EmbeddingInputRecord(
            canonical_id=f"hm:{index:010d}", document=f"Product {index}",
            document_checksum="sha256:" + f"{index + 1:064x}", image_path=image,
            image_checksum="sha256:" + f"{index + 20:064x}",
        ))
    return EmbeddingInputSet(tuple(records), "sha256:" + "c" * 64)


def test_fake_full_catalog_flow_resumes_then_publishes_development_only(tmp_path: Path) -> None:
    output = tmp_path / "output"
    interrupted = run_embedding_generation(
        inputs=_inputs(tmp_path), encoder=BudgetFakeEncoder(), config=_job(),
        output_dir=output, stop_after_chunks=2,
    )
    assert interrupted.status == "incomplete"
    completed = run_embedding_generation(
        inputs=_inputs(tmp_path), encoder=BudgetFakeEncoder(), config=_job(), output_dir=output,
    )
    assert completed.status == "complete"
    matrices = load_completed_product_matrices(output, job_config=_job())
    query_ids = tuple(f"dev-{index}" for index in range(16))
    vectors = DeterministicFakeEncoder().encode_queries(query_ids)
    rankings = evaluate_development_fusion(matrices=matrices, query_ids=query_ids, query_vectors=vectors)
    assert rankings["condition_count"] == 42
    assert rankings["distinct_condition_count"] == 40
    ranking_rows = rankings["rankings"]
    assert isinstance(ranking_rows, list)
    assert len(ranking_rows) == 16 * 42
    for row in ranking_rows:
        assert isinstance(row, dict)
        assert len(row["canonical_ids"]) == 10
    destination = write_development_rankings(output_dir=output, rankings=rankings)
    assert destination.name == "development-rankings.json"
    assert "test-" not in destination.read_text(encoding="utf-8")
    rankings_path, manifest_path = write_development_ranking_bundle(
        output_dir=output,
        rankings=rankings,
        product_job_config_checksum=_job().content_checksum,
        query_config_checksum="sha256:" + "d" * 64,
        query_generation_signature="sha256:" + "e" * 64,
    )
    assert rankings_path == destination
    assert manifest_path.name == "development-ranking-manifest.json"

    inventory = build_development_pool_inventory(rankings=rankings)
    unique_pairs = inventory["development_unique_pairs"]
    assert isinstance(unique_pairs, int)
    assert unique_pairs > 0
    assert inventory["maximum_held_out_test_pairs"] == 360
    assert inventory["within_human_ceiling"] is True
    inventory_path = write_development_pool_inventory(
        output_dir=output, inventory=inventory, rankings_path=rankings_path
    )
    assert inventory_path.name == "development-pool-inventory.json"

    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(
        "".join(
            json.dumps(
                {"canonical_id": f"hm:{index:010d}", "article_id": str(index)}
            )
            + "\n"
            for index in range(12)
        ),
        encoding="utf-8",
    )
    annotation_output = tmp_path / "annotation"
    annotation = prepare_development_annotation_bundle(
        rankings=rankings,
        rankings_path=rankings_path,
        query_text_by_id={query_id: query_id for query_id in query_ids},
        query_config_checksum="sha256:" + "d" * 64,
        catalog_path=catalog,
        image_dir=tmp_path,
        output_dir=annotation_output,
        presentation_seed="test-seed",
    )
    assert annotation["pair_count"] == inventory["development_unique_pairs"]
    page = (annotation_output / "annotation.html").read_text(encoding="utf-8")
    assert "z-score-alpha" not in page
    assert "condition_id" not in page
