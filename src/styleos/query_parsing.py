"""Frozen, local-only cultural fashion query-parser benchmark primitives."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from styleos.configuration import FrozenConfig, load_frozen_config


class QueryParserBenchmarkError(ValueError):
    """Raised when parser evidence cannot be reproduced or audited safely."""


FORMALITY_VALUES = frozenset(
    {"very_casual", "casual", "smart_casual", "formal", "unknown"}
)
REQUIRED_PARSE_KEYS = frozenset(
    {
        "intent_summary",
        "occasion",
        "aesthetic",
        "formality",
        "visual_cues",
        "product_cues",
        "avoid",
        "ambiguities",
        "confidence",
    }
)


class QueryParse(BaseModel):
    """The strict, English-only semantic contract emitted by the parser."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    intent_summary: str = Field(
        description="A short, faithful summary of the user's requested look without adding preferences."
    )
    occasion: list[str] | None = Field(
        max_length=3,
        description="One to three explicit or clearly implied use contexts. Use null when no use context can be determined."
    )
    aesthetic: list[str] = Field(
        min_length=1,
        max_length=5,
        description="Aesthetic concepts present in the query or inferred with high confidence; do not treat weak associations as facts.",
    )
    formality: Literal[
        "very_casual", "casual", "smart_casual", "formal", "unknown"
    ] = Field(
        description="One of very_casual, casual, smart_casual, formal, or unknown. Use unknown when formality cannot be determined."
    )
    visual_cues: list[str] = Field(
        max_length=6,
        description="Useful visual retrieval cues such as silhouette, volume, palette, texture, or contrast.",
    )
    product_cues: list[str] = Field(
        max_length=6,
        description="Garment or accessory types compatible with the request. Do not invent them when the query does not support an inference.",
    )
    avoid: list[str] = Field(
        max_length=5,
        description="Attributes that explicitly or clearly contradict the request. Absence of a preference is not a rejection.",
    )
    ambiguities: list[str] = Field(
        max_length=3,
        description="Relevant aspects with multiple plausible readings or insufficient evidence for a confident inference.",
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description="Confidence in the cultural interpretation, not in JSON syntax.",
    )


def load_benchmark_config(path: Path) -> FrozenConfig:
    """Load the one bounded parser-audit contract and validate its invariants."""

    config = load_frozen_config(path)
    payload = config.payload
    if config.config_id != "qwen35-query-parser-benchmark-r5" or config.state != "frozen":
        raise QueryParserBenchmarkError("query-parser benchmark must be frozen r5")
    if payload.get("model_id") != "Qwen/Qwen3.5-2B":
        raise QueryParserBenchmarkError("only the approved Qwen parser checkpoint is allowed")
    if not _is_commit(payload.get("model_revision")):
        raise QueryParserBenchmarkError("model_revision must be a full pinned commit")
    if payload.get("device") != "mps" or payload.get("dtype") != "bfloat16":
        raise QueryParserBenchmarkError("parser must target local MPS/bfloat16")
    if payload.get("local_files_only") is not True:
        raise QueryParserBenchmarkError("parser benchmark must not download during inference")
    if payload.get("do_sample") is not False or payload.get("temperature") != 0.0:
        raise QueryParserBenchmarkError("parser benchmark must be deterministic")
    if payload.get("thinking") is not False or payload.get("max_new_tokens") != 384:
        raise QueryParserBenchmarkError("parser output budget differs from the frozen contract")
    if payload.get("input_language") != "en" or payload.get("output_language") != "en":
        raise QueryParserBenchmarkError("parser benchmark must be English-only")
    if payload.get("schema_contract_id") != "styleos.query_parsing.QueryParse/v2":
        raise QueryParserBenchmarkError("parser schema contract differs")
    parser_prompt = payload.get("parser_prompt")
    if not isinstance(parser_prompt, str) or not parser_prompt.strip():
        raise QueryParserBenchmarkError("parser prompt is required")
    queries = payload.get("queries")
    if not isinstance(queries, list) or len(queries) != 14:
        raise QueryParserBenchmarkError("benchmark must contain exactly fourteen raw queries")
    ids: set[str] = set()
    for row in queries:
        if not isinstance(row, Mapping):
            raise QueryParserBenchmarkError("query must be an object")
        query_id, text = row.get("query_id"), row.get("text")
        if not isinstance(query_id, str) or not query_id or query_id in ids:
            raise QueryParserBenchmarkError("query ids must be unique non-empty strings")
        if not isinstance(text, str) or not text.strip():
            raise QueryParserBenchmarkError("query text is required")
        ids.add(query_id)
    return config


def checkpoint_path(config: FrozenConfig, root: Path) -> Path:
    """Return the exact snapshot directory without touching the network."""

    payload = config.payload
    model_id = _string(payload, "model_id")
    revision = _string(payload, "model_revision")
    return root / _string(payload, "checkpoint_cache_dir") / (
        "models--" + model_id.replace("/", "--")
    ) / "snapshots" / revision


def checkpoint_is_complete(config: FrozenConfig, root: Path) -> bool:
    """Verify every published weight shard exists before allowing a model load."""

    snapshot = checkpoint_path(config, root)
    if not snapshot.is_dir():
        return False
    index_path = snapshot / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
            shards = set(weight_map.values()) if isinstance(weight_map, Mapping) else set()
        except (OSError, json.JSONDecodeError):
            return False
        return bool(shards) and all(
            isinstance(shard, str) and (snapshot / shard).is_file() for shard in shards
        )
    return any(snapshot.glob("*.safetensors")) or any(snapshot.glob("*.bin"))


def schema_instruction(config: FrozenConfig) -> str:
    """Render the Pydantic-derived JSON Schema sent to the local model."""

    del config
    return json.dumps(QueryParse.model_json_schema(), ensure_ascii=False, sort_keys=True)


def validate_parse(value: object) -> dict[str, object]:
    """Reject loose, incomplete or over-sized model output before human audit."""

    try:
        parsed = QueryParse.model_validate(value)
    except ValidationError as error:
        raise QueryParserBenchmarkError(f"parse violates QueryParse: {error.errors(include_url=False)}") from error
    result = parsed.model_dump()
    if set(result) != REQUIRED_PARSE_KEYS:
        raise QueryParserBenchmarkError("parse must contain exactly the frozen schema keys")
    _nonempty_string(result["intent_summary"], "intent_summary")
    occasion = result["occasion"]
    if occasion is not None:
        _string_list(occasion, "occasion", minimum=1, maximum=3)
    for field, minimum, maximum in (
        ("aesthetic", 1, 5),
        ("visual_cues", 0, 6),
        ("product_cues", 0, 6),
        ("avoid", 0, 5),
        ("ambiguities", 0, 3),
    ):
        _string_list(result[field], field, minimum=minimum, maximum=maximum)
    if result["formality"] not in FORMALITY_VALUES:
        raise QueryParserBenchmarkError("formality is invalid")
    confidence = result["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1:
        raise QueryParserBenchmarkError("confidence must be a number from 0 to 1")
    return result


def deterministic_fake_parse(query_text: str) -> dict[str, object]:
    """Produce valid synthetic output solely for artifact-path testing."""

    token = hashlib.sha256(query_text.encode("utf-8")).hexdigest()[:8]
    return {
        "intent_summary": f"Synthetic parser check {token}",
        "occasion": None,
        "aesthetic": ["synthetic"],
        "formality": "unknown",
        "visual_cues": [],
        "product_cues": [],
        "avoid": [],
        "ambiguities": ["Synthetic output; not semantic evidence."],
        "confidence": 0.0,
    }


def extract_json_object(generated_text: str) -> dict[str, object]:
    """Extract exactly one JSON object, tolerating a markdown fence only."""

    text = generated_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or not lines[-1].strip().startswith("```"):
            raise QueryParserBenchmarkError("model JSON fence is incomplete")
        text = "\n".join(lines[1:-1]).strip()
    try:
        decoded: Any = json.loads(text)
    except json.JSONDecodeError as error:
        raise QueryParserBenchmarkError("model output is not valid JSON") from error
    return validate_parse(remove_schema_echo(decoded))


def remove_schema_echo(value: object) -> object:
    """Remove the one harmless JSON-Schema keyword Qwen may echo at top level.

    Every other unexpected field remains subject to strict Pydantic validation.
    """

    if not isinstance(value, dict) or value.get("additionalProperties") is not False:
        return value
    return {key: nested for key, nested in value.items() if key != "additionalProperties"}


def _is_commit(value: object) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(char in "0123456789abcdef" for char in value)


def _string(value: Mapping[str, object], key: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result:
        raise QueryParserBenchmarkError(f"{key} is required")
    return result


def _nonempty_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise QueryParserBenchmarkError(f"{name} must be a non-empty string")


def _string_list(value: object, name: str, *, minimum: int, maximum: int) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not minimum <= len(value) <= maximum:
        raise QueryParserBenchmarkError(f"{name} has an invalid size")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise QueryParserBenchmarkError(f"{name} must contain non-empty strings")
