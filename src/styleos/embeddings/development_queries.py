"""Resumable publication of the frozen full-catalog Development query vectors."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from styleos.configuration import FrozenConfig, load_frozen_config
from styleos.embeddings.contracts import (
    EMBEDDING_DIMENSION,
    EncoderAdapter,
    validate_embedding_batch,
)

_FLOAT_SIZE = 4


class DevelopmentQueryError(ValueError):
    """Raised when the Development-only query contract is incomplete or inconsistent."""


@dataclass(frozen=True, slots=True)
class DevelopmentQuery:
    """One frozen query with its permitted vector source."""

    query_id: str
    text: str
    source: str

    def __post_init__(self) -> None:
        if not self.query_id.strip() or not self.text.strip():
            raise DevelopmentQueryError("query identity and text must be non-empty")
        if self.source not in {"reuse", "reuse_prior", "generate"}:
            raise DevelopmentQueryError("query source is invalid")


@dataclass(frozen=True, slots=True)
class DevelopmentQueryConfig:
    """Frozen lineage and exact texts for the sixteen permitted Development queries."""

    schema_version: str
    config_id: str
    state: str
    content_checksum: str
    revision: str
    encoder_config_id: str
    encoder_config_checksum: str
    source_pilot_config_path: PurePosixPath
    source_pilot_config_checksum: str
    source_matrix_manifest_path: PurePosixPath
    source_matrix_manifest_checksum: str
    prior_development_config_path: PurePosixPath | None
    prior_development_config_checksum: str | None
    prior_development_manifest_path: PurePosixPath | None
    prior_development_manifest_checksum: str | None
    output_dir: PurePosixPath
    queries: tuple[DevelopmentQuery, ...]

    def __post_init__(self) -> None:
        if self.schema_version != "1" or self.revision not in {"r1", "r2"} or self.state != "frozen":
            raise DevelopmentQueryError("Development query config must be frozen")
        if len(self.queries) != 16 or len({query.query_id for query in self.queries}) != 16:
            raise DevelopmentQueryError("Development requires exactly sixteen unique queries")
        if sum(query.source == "reuse" for query in self.queries) != 8:
            raise DevelopmentQueryError("Development requires exactly eight pilot-reused queries")
        expected_generated = 8 if self.revision == "r1" else 1
        expected_prior = 0 if self.revision == "r1" else 7
        if sum(query.source == "generate" for query in self.queries) != expected_generated:
            raise DevelopmentQueryError("Development generated-query count is invalid")
        if sum(query.source == "reuse_prior" for query in self.queries) != expected_prior:
            raise DevelopmentQueryError("Development prior-reuse count is invalid")
        if any(
            not query.query_id.startswith("judged-")
            for query in self.queries
            if query.source == "reuse"
        ) or any(
            not query.query_id.startswith("dev-")
            for query in self.queries
            if query.source == "generate"
        ):
            raise DevelopmentQueryError("Development query sources must not include Test IDs")
        prior_values = (
            self.prior_development_config_path,
            self.prior_development_config_checksum,
            self.prior_development_manifest_path,
            self.prior_development_manifest_checksum,
        )
        if self.revision == "r1" and any(value is not None for value in prior_values):
            raise DevelopmentQueryError("r1 cannot reference a prior Development revision")
        if self.revision == "r2":
            if any(value is None for value in prior_values):
                raise DevelopmentQueryError("r2 must reference its prior Development revision")
            if not all(_is_checksum(value) for value in prior_values if isinstance(value, str)):
                raise DevelopmentQueryError("prior Development checksum is malformed")
        for value, label in (
            (self.content_checksum, "config"),
            (self.encoder_config_checksum, "encoder"),
            (self.source_pilot_config_checksum, "source pilot"),
            (self.source_matrix_manifest_checksum, "source matrix manifest"),
        ):
            if not _is_checksum(value):
                raise DevelopmentQueryError(f"{label} checksum is malformed")

    @classmethod
    def from_frozen(cls, config: FrozenConfig) -> DevelopmentQueryConfig:
        payload = config.payload
        raw_queries = payload.get("queries")
        if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
            raise DevelopmentQueryError("queries must be a list")
        queries: list[DevelopmentQuery] = []
        for raw in raw_queries:
            if not isinstance(raw, Mapping):
                raise DevelopmentQueryError("query must be an object")
            queries.append(
                DevelopmentQuery(
                    _string(raw, "query_id"), _string(raw, "text"), _string(raw, "source")
                )
            )
        return cls(
            schema_version=config.schema_version,
            config_id=config.config_id,
            state=config.state,
            content_checksum=config.content_checksum,
            revision=_string(payload, "revision"),
            encoder_config_id=_string(payload, "encoder_config_id"),
            encoder_config_checksum=_string(payload, "encoder_config_checksum"),
            source_pilot_config_path=PurePosixPath(_string(payload, "source_pilot_config_path")),
            source_pilot_config_checksum=_string(payload, "source_pilot_config_checksum"),
            source_matrix_manifest_path=PurePosixPath(
                _string(payload, "source_matrix_manifest_path")
            ),
            source_matrix_manifest_checksum=_string(payload, "source_matrix_manifest_checksum"),
            prior_development_config_path=_optional_path(payload, "prior_development_config_path"),
            prior_development_config_checksum=_optional_string(payload, "prior_development_config_checksum"),
            prior_development_manifest_path=_optional_path(payload, "prior_development_manifest_path"),
            prior_development_manifest_checksum=_optional_string(payload, "prior_development_manifest_checksum"),
            output_dir=PurePosixPath(_string(payload, "output_dir")),
            queries=tuple(queries),
        )

    def resolve_paths(self, root: Path) -> Mapping[str, Path]:
        paths: dict[str, Path] = {
                "source_pilot_config_path": root / Path(str(self.source_pilot_config_path)),
                "source_matrix_manifest_path": root / Path(str(self.source_matrix_manifest_path)),
                "output_dir": root / Path(str(self.output_dir)),
        }
        if self.prior_development_config_path is not None:
            paths["prior_development_config_path"] = root / Path(str(self.prior_development_config_path))
            paths["prior_development_manifest_path"] = root / Path(str(self.prior_development_manifest_path))
        return MappingProxyType(paths)


@dataclass(frozen=True, slots=True)
class DevelopmentQueryGenerationResult:
    status: str
    completed_generated_queries: int
    total_generated_queries: int
    output_dir: Path


@dataclass(frozen=True, slots=True)
class DevelopmentQueryVectors:
    query_ids: tuple[str, ...]
    vectors: tuple[tuple[float, ...], ...]
    generation_signature: str


def load_development_query_config(path: Path) -> DevelopmentQueryConfig:
    return DevelopmentQueryConfig.from_frozen(load_frozen_config(path))


def preflight_development_queries(
    *, config: DevelopmentQueryConfig, root: Path
) -> dict[str, object]:
    """Validate all reusable evidence without constructing Qwen."""

    reused = _load_reused_vectors(config=config, root=root) | _load_prior_vectors(config=config, root=root)
    reused_ids = {query.query_id for query in config.queries if query.source != "generate"}
    if set(reused) != reused_ids:
        raise DevelopmentQueryError("reused source vectors do not match the frozen queries")
    return {
        "status": "ready",
        "qwen_loaded": False,
        "development_query_count": len(config.queries),
        "reused_query_count": len(reused_ids),
        "generated_query_count": len(config.queries) - len(reused_ids),
        "output_dir": str(config.resolve_paths(root)["output_dir"]),
    }


def pending_generated_query_ids(
    *, config: DevelopmentQueryConfig, output_dir: Path
) -> tuple[str, ...]:
    """Return frozen generated IDs whose checksummed chunks are not yet reusable."""

    completed = _load_completed_chunks(config=config, output_dir=output_dir)
    return tuple(
        query.query_id
        for query in config.queries
        if query.source == "generate" and query.query_id not in completed
    )


def generate_development_queries(
    *,
    config: DevelopmentQueryConfig,
    encoder: EncoderAdapter,
    root: Path,
    output_dir: Path,
    stop_after_generated: int | None = None,
) -> DevelopmentQueryGenerationResult:
    """Resume generated query chunks, then publish one checksummed 16-row matrix."""

    if stop_after_generated is not None and stop_after_generated < 1:
        raise ValueError("stop_after_generated must be positive when provided")
    reused = _load_reused_vectors(config=config, root=root) | _load_prior_vectors(config=config, root=root)
    completed = _load_completed_chunks(config=config, output_dir=output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_progress(config=config, output_dir=output_dir, completed=completed, status="running")
    generated_this_attempt = 0
    for query in config.queries:
        if query.source != "generate" or query.query_id in completed:
            continue
        vector = validate_embedding_batch(encoder.encode_queries((query.text,)), 1)[0]
        chunk_path = _chunk_path(output_dir, query.query_id)
        _write_vector(chunk_path, vector)
        completed[query.query_id] = _file_checksum(chunk_path)
        generated_this_attempt += 1
        _write_progress(config=config, output_dir=output_dir, completed=completed, status="running")
        if stop_after_generated is not None and generated_this_attempt >= stop_after_generated:
            return DevelopmentQueryGenerationResult(
                "incomplete", len(completed), _generated_count(config), output_dir
            )
    vectors_by_id = reused | _load_generated_vectors(
        config=config, output_dir=output_dir, completed=completed
    )
    ordered_ids = tuple(query.query_id for query in config.queries)
    vectors = tuple(vectors_by_id[query_id] for query_id in ordered_ids)
    validate_embedding_batch(vectors, len(ordered_ids))
    signature = _generation_signature(config)
    _publish_final(
        config=config,
        output_dir=output_dir,
        query_ids=ordered_ids,
        vectors=vectors,
        completed=completed,
        runtime=_describe_runtime(encoder),
        signature=signature,
    )
    _write_progress(config=config, output_dir=output_dir, completed=completed, status="complete")
    return DevelopmentQueryGenerationResult(
        "complete", len(completed), _generated_count(config), output_dir
    )


def load_completed_development_queries(
    *, config: DevelopmentQueryConfig, output_dir: Path
) -> DevelopmentQueryVectors:
    """Load final vectors only when config, IDs, bytes and normalization agree."""

    manifest_path = output_dir / "development-query-manifest.json"
    manifest = _read_object(manifest_path)
    if (
        manifest.get("artifact_kind") != "full_catalog_development_query_vectors"
        or manifest.get("status") != "complete"
        or manifest.get("config_checksum") != config.content_checksum
        or manifest.get("encoder_config_id") != config.encoder_config_id
        or manifest.get("encoder_config_checksum") != config.encoder_config_checksum
        or manifest.get("generation_signature") != _generation_signature(config)
        or manifest.get("row_count") != 16
        or manifest.get("dimension") != EMBEDDING_DIMENSION
        or manifest.get("dtype") != "float32-le"
        or manifest.get("l2_normalized") is not True
    ):
        raise DevelopmentQueryError("final Development query manifest is inconsistent")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise DevelopmentQueryError("final Development query artifacts are malformed")
    for name in ("development-queries.f32", "query-ids.json"):
        checksum = artifacts.get(name)
        path = output_dir / name
        if not isinstance(checksum, str) or not path.is_file() or _file_checksum(path) != checksum:
            raise DevelopmentQueryError("final Development query checksum differs")
    query_ids = _read_object(output_dir / "query-ids.json").get("query_ids")
    expected_ids = tuple(query.query_id for query in config.queries)
    if not isinstance(query_ids, list) or tuple(query_ids) != expected_ids:
        raise DevelopmentQueryError("final Development query order differs")
    vectors = _read_vectors(output_dir / "development-queries.f32", len(expected_ids))
    return DevelopmentQueryVectors(expected_ids, vectors, _generation_signature(config))


def development_query_status(output_dir: Path) -> dict[str, object]:
    """Return compact progress without requiring config or an encoder."""

    final = output_dir / "development-query-manifest.json"
    if final.is_file():
        manifest = _read_object(final)
        return {
            "status": manifest.get("status"),
            "completed_generated_queries": 8,
            "total_generated_queries": 8,
            "output_dir": str(output_dir),
        }
    progress = output_dir / "progress.json"
    if not progress.is_file():
        return {"status": "not_started", "completed_generated_queries": 0, "total_generated_queries": 8, "output_dir": str(output_dir)}
    value = _read_object(progress)
    completed = value.get("completed_generated_queries")
    return {
        "status": value.get("status", "running_or_interrupted"),
        "completed_generated_queries": len(completed) if isinstance(completed, list) else 0,
        "total_generated_queries": 8,
        "output_dir": str(output_dir),
    }


def _load_reused_vectors(
    *, config: DevelopmentQueryConfig, root: Path
) -> dict[str, tuple[float, ...]]:
    paths = config.resolve_paths(root)
    pilot = load_frozen_config(paths["source_pilot_config_path"])
    if pilot.content_checksum != config.source_pilot_config_checksum:
        raise DevelopmentQueryError("source pilot config checksum differs")
    raw_queries = pilot.payload.get("queries")
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        raise DevelopmentQueryError("source pilot query contract is malformed")
    source_texts: dict[str, str] = {}
    for raw in raw_queries:
        if not isinstance(raw, Mapping):
            raise DevelopmentQueryError("source pilot query is malformed")
        source_texts[_string(raw, "query_id")] = _string(raw, "text")

    manifest_path = paths["source_matrix_manifest_path"]
    if _file_checksum(manifest_path) != config.source_matrix_manifest_checksum:
        raise DevelopmentQueryError("source query manifest checksum differs")
    manifest = _read_object(manifest_path)
    lineage = manifest.get("lineage")
    if (
        manifest.get("artifact_kind") != "text_retrieval_pilot_matrix"
        or manifest.get("artifact_id") != "queries"
        or manifest.get("row_count") != 16
        or manifest.get("dimension") != EMBEDDING_DIMENSION
        or manifest.get("dtype") != "float32-le"
        or not isinstance(lineage, Mapping)
        or lineage.get("pilot_config_checksum") != config.source_pilot_config_checksum
        or lineage.get("encoder_config_id") != config.encoder_config_id
        or lineage.get("encoder_config_checksum") != config.encoder_config_checksum
    ):
        raise DevelopmentQueryError("source query manifest lineage differs")
    raw_ids = manifest.get("row_ids")
    matrix_name = manifest.get("matrix_path")
    matrix_checksum = manifest.get("matrix_checksum")
    if (
        not isinstance(raw_ids, list)
        or not all(isinstance(value, str) for value in raw_ids)
        or len(raw_ids) != 16
        or not isinstance(matrix_name, str)
        or Path(matrix_name).name != matrix_name
        or not isinstance(matrix_checksum, str)
    ):
        raise DevelopmentQueryError("source query matrix identity is malformed")
    matrix_path = manifest_path.parent / matrix_name
    if not matrix_path.is_file() or _file_checksum(matrix_path) != matrix_checksum:
        raise DevelopmentQueryError("source query matrix checksum differs")
    vectors = _read_vectors(matrix_path, len(raw_ids))
    available = dict(zip(raw_ids, vectors, strict=True))
    reused: dict[str, tuple[float, ...]] = {}
    for query in config.queries:
        if query.source != "reuse":
            continue
        if source_texts.get(query.query_id) != query.text or query.query_id not in available:
            raise DevelopmentQueryError("reused query text or vector differs from source")
        reused[query.query_id] = available[query.query_id]
    return reused


def _load_prior_vectors(
    *, config: DevelopmentQueryConfig, root: Path
) -> dict[str, tuple[float, ...]]:
    if config.revision == "r1":
        return {}
    paths = config.resolve_paths(root)
    prior_config_path = paths["prior_development_config_path"]
    prior_manifest_path = paths["prior_development_manifest_path"]
    if (
        config.prior_development_config_checksum is None
        or config.prior_development_manifest_checksum is None
        or _file_checksum(prior_manifest_path) != config.prior_development_manifest_checksum
    ):
        raise DevelopmentQueryError("prior Development lineage checksum differs")
    prior_config = load_development_query_config(prior_config_path)
    if prior_config.content_checksum != config.prior_development_config_checksum:
        raise DevelopmentQueryError("prior Development config identity differs")
    prior = load_completed_development_queries(
        config=prior_config, output_dir=prior_config.resolve_paths(root)["output_dir"]
    )
    prior_texts = {query.query_id: query.text for query in prior_config.queries}
    available = dict(zip(prior.query_ids, prior.vectors, strict=True))
    reused: dict[str, tuple[float, ...]] = {}
    for query in config.queries:
        if query.source != "reuse_prior":
            continue
        if prior_texts.get(query.query_id) != query.text or query.query_id not in available:
            raise DevelopmentQueryError("prior Development query text or vector differs")
        reused[query.query_id] = available[query.query_id]
    return reused


def _load_completed_chunks(
    *, config: DevelopmentQueryConfig, output_dir: Path
) -> dict[str, str]:
    progress_path = output_dir / "progress.json"
    if not progress_path.is_file():
        return {}
    progress = _read_object(progress_path)
    if progress.get("config_checksum") != config.content_checksum:
        raise DevelopmentQueryError("query progress belongs to a different config")
    raw_completed = progress.get("completed_generated_queries")
    if not isinstance(raw_completed, list) or not all(isinstance(item, Mapping) for item in raw_completed):
        raise DevelopmentQueryError("query progress is malformed")
    permitted = {query.query_id for query in config.queries if query.source == "generate"}
    completed: dict[str, str] = {}
    for item in raw_completed:
        query_id = item.get("query_id")
        checksum = item.get("checksum")
        if (
            not isinstance(query_id, str)
            or query_id not in permitted
            or query_id in completed
            or not isinstance(checksum, str)
        ):
            raise DevelopmentQueryError("query progress entry is malformed")
        path = _chunk_path(output_dir, query_id)
        if not path.is_file() or _file_checksum(path) != checksum:
            raise DevelopmentQueryError("completed query chunk differs")
        _read_vectors(path, 1)
        completed[query_id] = checksum
    return completed


def _load_generated_vectors(
    *, config: DevelopmentQueryConfig, output_dir: Path, completed: Mapping[str, str]
) -> dict[str, tuple[float, ...]]:
    expected = {query.query_id for query in config.queries if query.source == "generate"}
    if set(completed) != expected:
        raise DevelopmentQueryError("not all generated query chunks are complete")
    return {query_id: _read_vectors(_chunk_path(output_dir, query_id), 1)[0] for query_id in completed}


def _publish_final(
    *,
    config: DevelopmentQueryConfig,
    output_dir: Path,
    query_ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    completed: Mapping[str, str],
    runtime: Mapping[str, str],
    signature: str,
) -> None:
    matrix_path = output_dir / "development-queries.f32"
    _write_vectors(matrix_path, vectors)
    ids_path = output_dir / "query-ids.json"
    _write_json(ids_path, {"schema_version": "1", "query_ids": list(query_ids)})
    manifest = {
        "schema_version": "1",
        "artifact_kind": "full_catalog_development_query_vectors",
        "status": "complete",
        "config_id": config.config_id,
        "config_checksum": config.content_checksum,
        "encoder_config_id": config.encoder_config_id,
        "encoder_config_checksum": config.encoder_config_checksum,
        "generation_signature": signature,
        "row_count": len(query_ids),
        "dimension": EMBEDDING_DIMENSION,
        "dtype": "float32-le",
        "l2_normalized": True,
        "reused_query_ids": [query.query_id for query in config.queries if query.source != "generate"],
        "generated_query_ids": [query.query_id for query in config.queries if query.source == "generate"],
        "source_pilot_config_checksum": config.source_pilot_config_checksum,
        "source_matrix_manifest_checksum": config.source_matrix_manifest_checksum,
        "generated_chunks": dict(sorted(completed.items())),
        "runtime": dict(runtime),
        "artifacts": {
            "development-queries.f32": _file_checksum(matrix_path),
            "query-ids.json": _file_checksum(ids_path),
        },
    }
    _write_json(output_dir / "development-query-manifest.json", manifest)


def _write_progress(
    *, config: DevelopmentQueryConfig, output_dir: Path, completed: Mapping[str, str], status: str
) -> None:
    _write_json(
        output_dir / "progress.json",
        {
            "schema_version": "1",
            "artifact_kind": "full_catalog_development_query_progress",
            "status": status,
            "config_checksum": config.content_checksum,
            "completed_generated_queries": [
                {"query_id": query_id, "checksum": checksum}
                for query_id, checksum in sorted(completed.items())
            ],
        },
    )


def _write_vector(path: Path, vector: Sequence[float]) -> None:
    _write_vectors(path, (vector,))


def _write_vectors(path: Path, vectors: Sequence[Sequence[float]]) -> None:
    validated = validate_embedding_batch(vectors, len(vectors))
    values = array("f", (value for vector in validated for value in vector))
    if values.itemsize != _FLOAT_SIZE:
        raise DevelopmentQueryError("platform float32 storage is unavailable")
    if sys.byteorder != "little":
        values.byteswap()
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("wb") as handle:
        values.tofile(handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _read_vectors(path: Path, rows: int) -> tuple[tuple[float, ...], ...]:
    expected_bytes = rows * EMBEDDING_DIMENSION * _FLOAT_SIZE
    if path.stat().st_size != expected_bytes:
        raise DevelopmentQueryError("query vector byte size is inconsistent")
    values = array("f")
    with path.open("rb") as handle:
        values.fromfile(handle, rows * EMBEDDING_DIMENSION)
    if sys.byteorder != "little":
        values.byteswap()
    vectors = tuple(
        tuple(values[start : start + EMBEDDING_DIMENSION])
        for start in range(0, len(values), EMBEDDING_DIMENSION)
    )
    return validate_embedding_batch(vectors, rows)


def _chunk_path(output_dir: Path, query_id: str) -> Path:
    return output_dir / "chunks" / f"{query_id}.f32"


def _generation_signature(config: DevelopmentQueryConfig) -> str:
    value = {
        "config_checksum": config.content_checksum,
        "encoder_config_checksum": config.encoder_config_checksum,
        "source_pilot_config_checksum": config.source_pilot_config_checksum,
        "source_matrix_manifest_checksum": config.source_matrix_manifest_checksum,
        "queries": [
            {"query_id": query.query_id, "text": query.text, "source": query.source}
            for query in config.queries
        ],
    }
    return "sha256:" + hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _describe_runtime(encoder: EncoderAdapter) -> Mapping[str, str]:
    describe = getattr(encoder, "describe_runtime", None)
    if not callable(describe):
        return {"adapter": "test"}
    value = describe()
    if not isinstance(value, Mapping) or not all(isinstance(key, str) and isinstance(item, str) for key, item in value.items()):
        raise DevelopmentQueryError("encoder runtime description is malformed")
    return dict(value)


def _generated_count(config: DevelopmentQueryConfig) -> int:
    return sum(query.source == "generate" for query in config.queries)


def _write_json(path: Path, value: object) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(path.suffix + ".incomplete")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _read_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DevelopmentQueryError(f"{path.name} must contain an object")
    return value


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _string(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DevelopmentQueryError(f"{key} must be a non-empty string")
    return value


def _optional_string(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DevelopmentQueryError(f"{key} must be a non-empty string when present")
    return value


def _optional_path(payload: Mapping[str, object], key: str) -> PurePosixPath | None:
    value = _optional_string(payload, key)
    if value is None:
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise DevelopmentQueryError(f"{key} must be a safe relative path")
    return path


def _is_checksum(value: str) -> bool:
    return len(value) == 71 and value.startswith("sha256:") and all(
        character in "0123456789abcdef" for character in value[7:]
    )
