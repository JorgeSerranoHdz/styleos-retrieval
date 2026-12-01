"""Tests for the bounded cultural query-parser benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from styleos.query_parsing import (
    QueryParserBenchmarkError,
    checkpoint_path,
    deterministic_fake_parse,
    extract_json_object,
    load_benchmark_config,
    remove_schema_echo,
    validate_parse,
)


def test_frozen_query_parser_contract_is_complete() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_benchmark_config(root / "configs/evaluation/qwen35-query-parser-benchmark-r5.json")

    assert config.payload["local_files_only"] is True
    queries = config.payload["queries"]
    assert isinstance(queries, list)
    assert len(queries) == 14
    assert checkpoint_path(config, root).name == "15852e8c16360a2fea060d615a32b45270f8a8fc"


def test_fake_parse_obeys_the_same_schema() -> None:
    parsed = deterministic_fake_parse("I want clothes for a tech-bro office.")

    assert validate_parse(parsed)["confidence"] == 0.0


def test_parser_accepts_multiple_explicit_occasions() -> None:
    parsed = deterministic_fake_parse("test")
    parsed["occasion"] = ["Casual day", "Weekend brunch"]

    assert validate_parse(parsed)["occasion"] == ["Casual day", "Weekend brunch"]


def test_parser_rejects_any_extra_or_non_json_output() -> None:
    parsed = deterministic_fake_parse("test")
    parsed["extra"] = "not allowed"
    with pytest.raises(QueryParserBenchmarkError, match="violates"):
        validate_parse(parsed)
    with pytest.raises(QueryParserBenchmarkError, match="valid JSON"):
        extract_json_object("explicación antes del json")
    assert extract_json_object("```json\n" + json.dumps(deterministic_fake_parse("test")) + "\n```")["formality"] == "unknown"


def test_schema_echo_normalization_only_removes_known_transport_artifact() -> None:
    parsed = deterministic_fake_parse("test")
    parsed["additionalProperties"] = False
    normalized = remove_schema_echo(parsed)
    assert isinstance(normalized, dict)
    assert "additionalProperties" not in normalized
    parsed["unexpected"] = "still rejected"
    with pytest.raises(QueryParserBenchmarkError, match="violates"):
        validate_parse(remove_schema_echo(parsed))
