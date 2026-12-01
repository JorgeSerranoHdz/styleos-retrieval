"""The expander cannot silently replace the original or relax its schema."""

from pathlib import Path

import pytest
from pydantic import ValidationError

import styleos.query_expansion as expansion_module
from styleos.configuration import load_frozen_config
from styleos.query_expansion import (
    Expansion,
    available_memory_gib,
    messages_for,
    parse_expansion,
    require_memory_headroom,
    retrieval_text,
)


def test_original_constraints_are_retained():
    query = "Preppy campus style, but no blazers."
    assert (
        retrieval_text(query, Expansion(brief="Soft knitwear."))
        == query + "\nSoft knitwear."
    )
    assert retrieval_text(query, Expansion(brief="")) == query


@pytest.mark.parametrize(
    "raw",
    [
        '{"brief": [], "avoid": []}',
        '{"brief":"ok","avoid":[]}',
        '{"brief":null}',
        'prose {"brief":"ok"}',
    ],
)
def test_invalid_outputs_are_rejected(raw):
    with pytest.raises(ValidationError):
        parse_expansion(raw)


def test_length_budget_and_unknown_reference():
    assert parse_expansion('{"brief":""}').brief == ""
    with pytest.raises(ValidationError):
        Expansion(brief="word " * 46)
    with pytest.raises(ValueError, match="18 words"):
        parse_expansion('{"brief":"' + "word " * 19 + '"}', max_words=18)


def test_examples_are_separate_messages_not_query_replacements():
    messages = messages_for(
        "actual query", "system", [{"query": "example", "brief": "answer"}]
    )
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"] == "actual query"


def test_memory_estimate_respects_page_size_and_rejects_missing_fields():
    snapshot = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 65536.\nPages inactive: 65536.\nPages speculative: 0.\n"
    )
    assert available_memory_gib(snapshot) == 2.0
    with pytest.raises(ValueError):
        available_memory_gib(snapshot.replace("Pages inactive:", "missing:"))
    with pytest.raises(ValueError):
        available_memory_gib("")


def test_memory_gate_blocks_before_loading(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        expansion_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout=(
                "page size of 16384 bytes\nPages free: 65536.\n"
                "Pages inactive: 0.\nPages speculative: 0.\n"
            )
        ),
    )
    with pytest.raises(RuntimeError, match="no model was loaded"):
        require_memory_headroom(13)
    assert require_memory_headroom(1) == 1.0


def test_four_billion_comparison_changes_checkpoint_not_prompt():
    configs = Path(__file__).resolve().parents[1] / "configs/evaluation"
    baseline = load_frozen_config(configs / "qwen35-query-expansion-r6.json")
    candidate = load_frozen_config(configs / "qwen35-query-expansion-r8.json")
    for key in (
        "system_prompt",
        "examples",
        "dtype",
        "device",
        "do_sample",
        "thinking",
        "max_new_tokens",
        "schema_contract_id",
        "runtime_project",
    ):
        assert candidate.payload[key] == baseline.payload[key]
    queries = baseline.payload["queries"]
    assert isinstance(queries, list)
    assert candidate.payload["queries"] == queries[:14]
    assert candidate.payload["minimum_available_memory_gib"] == 13
    assert candidate.payload["model_id"] == "Qwen/Qwen3.5-4B"
