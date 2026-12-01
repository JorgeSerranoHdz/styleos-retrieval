"""Exercise routing contracts, exact fallback and source isolation."""

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from styleos.retrieval.cultural_routing import (
    interpret,
    route_request,
    supported_plan,
)
from styleos.retrieval.cultural_sources import TextSources, excerpts, search_expression

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

QUERY = "Una chaqueta al estilo de Steve McQueen en los 60"
ROUTE = {
    "route": "dictionary",
    "reference": "Steve McQueen",
    "context": ["en los 60"],
    "constraints": ["Una chaqueta"],
    "question": "",
}
PASSAGES = [
    {"id": "p1", "text": "Steve McQueen wore a suede jacket in his personal life."}
]
PLAN = {
    "interpretation": "Source-backed",
    "searches": [{"description": "Suede jacket", "types": ["Jacket"], "basis": [0]}],
}
READ = {
    "observations": [
        {
            "passage_id": "p1",
            "quote": PASSAGES[0]["text"],
            "subject": "Steve McQueen",
            "cue": "suede jacket",
        }
    ],
    "plan": PLAN,
}


def validate(raw, vocabulary):
    plan = json.loads(raw)
    assert plan["searches"][0]["types"][0] in vocabulary
    return plan


def test_item_never_calls_model_or_sources():
    fail = Mock(side_effect=AssertionError("unexpected dependency"))
    result = interpret("Grey socks", "item", fail, fail, fail, fail, set(), validate)
    assert result["arms"]["A"] is result["arms"]["B"] is result["arms"]["C"]
    assert result["arms"]["C"]["kind"] == "direct"


def test_route_preserves_reference_context_and_constraints():
    assert route_request(QUERY, "ideas", lambda *_: json.dumps(ROUTE)) == ROUTE
    for key, value in [
        ("reference", "Normcore"),
        ("context", ["1970s"]),
        ("constraints", ["black"]),
        ("route", "invented"),
    ]:
        with pytest.raises(ValueError):
            route_request(
                QUERY, "ideas", lambda *_, k=key, v=value: json.dumps(ROUTE | {k: v})
            )


def test_invalid_router_exact_fallback():
    result = interpret(
        QUERY,
        "ideas",
        lambda *_: "bad JSON",
        lambda _: PLAN,
        Mock(),
        Mock(),
        {"Jacket"},
        validate,
    )
    assert result["arms"]["A"] is result["arms"]["C"]
    assert "error" in result["route"]


@pytest.mark.parametrize("dictionary", [[], PASSAGES])
def test_dictionary_then_web_with_insufficient_evidence(dictionary):
    generate = Mock(
        side_effect=[
            json.dumps(ROUTE),
            *(['{"observations": []}'] if dictionary else []),
            json.dumps(READ),
        ]
    )
    web = Mock(return_value=PASSAGES)
    result = interpret(
        QUERY,
        "ideas",
        generate,
        lambda _: PLAN,
        lambda _: dictionary,
        web,
        {"Jacket"},
        validate,
    )
    web.assert_called_once()
    assert result["arms"]["A"] is result["arms"]["B"]
    assert result["arms"]["C"]["observations"] == READ["observations"]


def test_fabricated_quote_rejected_and_no_recursive_retry():
    altered = json.loads(json.dumps(READ))
    altered["observations"][0]["quote"] = (
        "Steve McQueen wore an invented purple jacket."
    )
    generate = Mock(side_effect=[json.dumps(ROUTE), json.dumps(altered)])
    web = Mock(side_effect=TimeoutError("budget"))
    result = interpret(
        QUERY,
        "ideas",
        generate,
        lambda _: PLAN,
        lambda _: PASSAGES,
        web,
        {"Jacket"},
        validate,
    )
    assert result["arms"]["C"] is result["arms"]["B"]
    assert "invalid literal" in result["events"][0]["error"]
    assert len(result["events"]) == 2


def test_subject_must_be_named_in_cited_quote():
    altered = json.loads(json.dumps(READ))
    altered["observations"][0]["subject"] = "Another person"
    with pytest.raises(ValueError):
        supported_plan(json.dumps(altered), PASSAGES, {"Jacket"}, validate)


def test_replay_never_accesses_transport(monkeypatch):
    import styleos.retrieval.cultural_sources as sources

    fail = Mock(side_effect=AssertionError("network"))
    monkeypatch.setattr(sources, "fetch", fail)
    capture = {"search": search_expression(ROUTE), "passages": PASSAGES}
    provider = TextSources(Mock(), capture)
    assert provider.web(ROUTE) == PASSAGES
    with pytest.raises(ValueError):
        provider.web(ROUTE | {"reference": "Other"})
    fail.assert_not_called()


def test_missing_and_ambiguous_dictionary():
    provider = TextSources(lambda _: {"matches": [{"title": "A"}, {"title": "B"}]})
    assert provider.dictionary(ROUTE) == []
    provider.lookup = Mock(side_effect=OSError("missing index"))
    with pytest.raises(OSError):
        provider.dictionary(ROUTE)


def test_passages_keep_subject_and_clothing_paragraph():
    intro = "This page describes a subculture and its particular history."
    wardrobe = "Members wore suede jackets and shirts with trousers and boots."
    text = (
        intro
        + "\n"
        + "\n".join(["A long irrelevant music paragraph." * 2] * 5)
        + "\n"
        + wardrobe
    )
    assert any(wardrobe in excerpt for excerpt in excerpts(text))
    assert excerpts(text)[0].startswith(intro)


def test_web_budget_counts_failed_reads_and_preserves_order(monkeypatch):
    import styleos.retrieval.cultural_sources as sources

    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-token")
    calls = []

    def transport(url, deadline, headers=None):
        calls.append(url)
        if len(calls) == 1:
            return json.dumps(
                {
                    "web": {
                        "results": [
                            {"url": "https://first.example/a", "title": "First"},
                            {"url": "https://second.example/a", "title": "Second"},
                            {"url": "https://third.example/a", "title": "Third"},
                        ]
                    }
                }
            ).encode(), None
        raise OSError("HTTP 429")

    monkeypatch.setattr(sources, "fetch", transport)
    provider = TextSources(Mock(), live=True)
    assert provider.web(ROUTE) == []
    assert len(calls) == 3
    assert "first.example" in calls[1]
    assert "second.example" in calls[2]
    assert all("429" in event["error"] for event in provider.trace)


def test_long_single_paragraph_keeps_clothing_and_subject():
    text = (
        "Introduction about Preppy. "
        + "Music history. " * 600
        + "Preps wore tweed jackets and button-down shirts. "
        + "Other history. " * 600
    )
    assert any(
        "Preps wore tweed jackets and button-down shirts." in p for p in excerpts(text)
    )


def test_json_array_router_falls_back():
    result = interpret(
        QUERY,
        "ideas",
        lambda *_: "[]",
        lambda _: PLAN,
        Mock(),
        Mock(),
        {"Jacket"},
        validate,
    )
    assert result["arms"]["C"] is result["arms"]["A"]


def test_annotations_are_removed_before_existing_plan_validator():
    import importlib

    validate_plan = importlib.import_module("run_transfer_comparison").validate_plan

    payload = json.loads(json.dumps(READ))
    payload["plan"]["interpretation"] = (
        "Ordinary complements plus a documented suede jacket."
    )
    payload["plan"]["searches"] = [
        {"description": description, "types": [kind], "basis": basis}
        for description, kind, basis in [
            ("Suede jacket with a simple collar", "Jacket", [0]),
            ("Straight leg denim trousers", "Trousers", []),
            ("Plain cotton crewneck T-shirt", "T-shirt", []),
            ("Simple leather low shoes", "Flat shoe", []),
        ]
    ]
    vocab = {s["types"][0] for s in payload["plan"]["searches"]}
    result = supported_plan(json.dumps(payload), PASSAGES, vocab, validate_plan)
    assert result is not None
    assert (
        result["plan"]["searches"][0]["description"]
        == payload["plan"]["searches"][0]["description"]
    )
    assert "basis" not in result["plan"]["searches"][0]
    assert result["searches"][0]["basis"] == [0]


def test_blind_evaluator_handles_reversed_duplicate_pairs(tmp_path):
    import importlib

    review = importlib.import_module("review_cultural_routing")
    cases = [
        {
            "index": 0,
            "query": "request",
            "left_ids": ["a"],
            "right_ids": ["b"],
            "members": [{"id": "q-AB", "flip": False}, {"id": "q-AC", "flip": True}],
        },
        {
            "index": 1,
            "query": "request",
            "left_ids": ["b"],
            "right_ids": ["b"],
            "members": [{"id": "q-BC", "flip": False}],
        },
    ]
    key = {
        "q-AB": {"left": "A", "right": "B", "query": "q"},
        "q-AC": {"left": "C", "right": "A", "query": "q"},
        "q-BC": {"left": "B", "right": "C", "query": "q"},
    }
    votes = [
        {
            "index": 0,
            "left": True,
            "right": False,
            "preference": "left",
            "strength": "clear",
            "reason": "fixture",
        },
        {
            "index": 1,
            "left": False,
            "right": False,
            "preference": "neither",
            "reason": "fixture",
        },
    ]
    for name, value in [
        ("sheets", {"batch": "fixture", "cases": cases}),
        ("key", key),
        ("assistant-votes", {"batch": "fixture", "ratings": votes}),
    ]:
        (tmp_path / (name + ".json")).write_text(json.dumps(value))
    review.evaluate(tmp_path)
    result = json.loads((tmp_path / "assistant-evaluation.json").read_text())
    assert result["totals"]["AB"]["first"] == result["totals"]["AC"]["first"] == 1
    assert result["totals"]["BC"]["neither"] == 1
    assert result["useful"] == {"A": 1, "B": 0, "C": 0}


def test_source_title_resolves_full_name_outside_short_quote():
    payload = json.loads(json.dumps(READ))
    payload["observations"][0]["quote"] = (
        "Basquiat wore a patterned shirt with a leather jacket."
    )
    payload["observations"][0]["subject"] = "Jean-Michel Basquiat"
    passages = [
        {
            "id": "p1",
            "title": "How Jean-Michel Basquiat dressed",
            "text": payload["observations"][0]["quote"],
        }
    ]
    assert (
        supported_plan(json.dumps(payload), passages, {"Jacket"}, validate) is not None
    )


def test_subject_context_requires_whole_words():
    payload = json.loads(json.dumps(READ))
    payload["observations"][0]["subject"] = "men"
    payload["observations"][0]["quote"] = "We recommend that women wear this jacket."
    passages = [
        {"id": "p1", "title": "Fashion", "text": payload["observations"][0]["quote"]}
    ]
    with pytest.raises(ValueError):
        supported_plan(json.dumps(payload), passages, {"Jacket"}, validate)


def test_short_source_query_preserves_baseline_contract():
    import importlib

    validate = importlib.import_module("run_transfer_comparison").validate_plan
    plan = {
        "interpretation": "Simple garment names from a source.",
        "searches": [
            {"description": name, "types": [kind]}
            for name, kind in [
                ("Polo shirt", "Polo shirt"),
                ("Suede jacket", "Jacket"),
                ("White tee", "T-shirt"),
                ("Blue jeans", "Trousers"),
            ]
        ],
    }
    vocabulary = {s["types"][0] for s in plan["searches"]}
    with pytest.raises(ValueError):
        validate(json.dumps(plan), vocabulary)
    assert (
        validate(json.dumps(plan), vocabulary, source_descriptions=True)["searches"][0][
            "description"
        ]
        == "Polo shirt"
    )


def test_actual_missing_sqlite_preserves_local_fallback(tmp_path):
    import importlib

    lookup = importlib.import_module("lookup_aesthetic").lookup
    sources = TextSources(lambda term: lookup(term, tmp_path / "absent.sqlite"))
    result = interpret(
        QUERY,
        "ideas",
        lambda *_: json.dumps(ROUTE),
        lambda _: PLAN,
        sources.dictionary,
        lambda _: [],
        {"Jacket"},
        validate,
    )
    assert result["arms"]["C"] is result["arms"]["B"]
    assert "dictionary unavailable" in result["events"][0]["error"]


def test_alternative_model_checksum_is_checked_before_load(tmp_path, monkeypatch):
    import hashlib
    import importlib

    frozen = importlib.import_module("run_transfer_comparison")
    (tmp_path / "binary").write_bytes(b"binary")
    (tmp_path / "model").write_bytes(b"weights")
    cfg = {
        "binary_path": "binary",
        "model_path": "model",
        "binary_sha256": "sha256:" + hashlib.sha256(b"binary").hexdigest(),
        "model_sha256": "sha256:wrong",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(frozen, "ROOT", tmp_path)
    monkeypatch.setattr(
        frozen,
        "require_memory_headroom",
        Mock(side_effect=AssertionError("load boundary reached")),
    )
    with (
        pytest.raises(ValueError, match="unverified local model"),
        frozen.planner(tmp_path, False, {}, local_model=path),
    ):
        pytest.fail("unverified model was loaded")


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("parallel_slots", [None, 1])
@pytest.mark.parametrize("thinking", [False, True])
def test_reader_response_schema_reaches_runtime_without_changing_default(
    tmp_path, monkeypatch, constrained, parallel_slots, thinking
):
    import importlib

    from styleos.retrieval.cultural_routing import reader_schema
    from styleos.retrieval.local_generation import load_generation_profile

    frozen = importlib.import_module("run_transfer_comparison")
    monkeypatch.setattr(frozen, "load_bonsai_config", Mock(return_value={}))
    monkeypatch.setattr(frozen, "verify_artifacts", Mock(return_value={"ready": True}))
    monkeypatch.setattr(
        frozen,
        "artifact_paths",
        Mock(return_value={"binary": tmp_path / "bin", "model": tmp_path / "model"}),
    )
    monkeypatch.setattr(frozen, "require_memory_headroom", Mock(return_value=12.0))
    monkeypatch.setattr(frozen, "free_loopback_port", Mock(return_value=12345))
    monkeypatch.setattr(
        frozen, "server_command", Mock(side_effect=frozen.server_command)
    )
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(frozen.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(frozen, "wait_for_server", Mock())
    raw = json.dumps({"observations": [], "plan": None})
    request = Mock(
        return_value={
            "choices": [{"message": {"content": raw}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 12},
        }
    )
    monkeypatch.setattr(frozen, "request_json", request)
    runtime = {}
    schema = {
        "type": "json_object",
        "schema": reader_schema(PASSAGES, {"Jacket"}),
    }
    extra = {"response_format": schema} if constrained else {}
    profile = (
        load_generation_profile(
            Path(__file__).resolve().parents[2]
            / "configs/evaluation/qwen3-reader-thinking-r4.json"
        )
        if thinking
        else None
    )
    with frozen.planner(
        tmp_path,
        False,
        runtime,
        parallel_slots=parallel_slots,
        generation_profile=profile,
    ) as generate:
        assert generate("source packet", system="reader", **extra) == raw
    sent = request.call_args.args[1]
    assert ("response_format" in sent) == constrained
    if constrained:
        assert sent["response_format"] == schema
        assert sent["reasoning_format"] == "deepseek"
    elif not thinking:
        assert "reasoning_format" not in sent
    if thinking:
        assert sent["temperature"] == 0.6 and sent["max_tokens"] == 2048
        assert sent["top_p"] == 0.95 and sent["presence_penalty"] == 1.5
        assert request.call_args.args[2] == 120.0
        command = runtime["server_command"]
        assert command[command.index("-c") + 1] == "6144"
        assert command[command.index("--reasoning-budget") + 1] == "1024"
        assert (
            command[command.index("--chat-template-kwargs") + 1]
            == '{"enable_thinking":true}'
        )
    else:
        assert sent["temperature"] == 0 and sent["max_tokens"] == 1000
        assert "top_p" not in sent
        assert request.call_args.args[2] == 80
    assert sent["messages"][0]["content"] == "reader"
    assert runtime["calls"][0]["finish_reason"] == "stop"
    assert ("--parallel" in runtime["server_command"]) == (parallel_slots is not None)
    if parallel_slots is not None:
        assert runtime["server_command"][-2:] == ["--parallel", str(parallel_slots)]
    process.terminate.assert_called_once()


@pytest.mark.parametrize(
    "change",
    [
        {"max_tokens": 500},
        {"reasoning_budget": 2048},
        {"context_tokens": 4096},
        {"temperature": float("nan")},
        {"minimum_available_gib": 7.0},
        {"unknown": 1},
    ],
)
def test_generation_profiles_reject_unsafe_or_ambiguous_settings(tmp_path, change):
    from styleos.retrieval.local_generation import load_generation_profile

    path = (
        Path(__file__).resolve().parents[2]
        / "configs/evaluation/qwen3-reader-thinking-r4.json"
    )
    config = json.loads(path.read_text()) | change
    malformed = tmp_path / "profile.json"
    malformed.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_generation_profile(malformed)


@pytest.mark.parametrize("parallel_slots", [True, 0, 2, "1"])
def test_invalid_slot_count_fails_before_starting_runtime(tmp_path, parallel_slots):
    import importlib

    planner = importlib.import_module("run_transfer_comparison").planner
    with (
        pytest.raises(ValueError, match="slot count"),
        planner(tmp_path, True, {}, parallel_slots=parallel_slots),
    ):
        pytest.fail("invalid slot count reached generation")


@pytest.mark.parametrize("margin", [-1, 1, float("inf"), float("nan")])
def test_alternative_memory_margin_is_validated_before_load(
    tmp_path, monkeypatch, margin
):
    import hashlib
    import importlib

    frozen = importlib.import_module("run_transfer_comparison")
    config = {"minimum_available_gib": margin}
    for name in ("binary", "model"):
        (tmp_path / name).write_bytes(name.encode())
        config[name + "_path"] = name
        config[name + "_sha256"] = "sha256:" + hashlib.sha256(name.encode()).hexdigest()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(frozen, "ROOT", tmp_path)
    monkeypatch.setattr(
        frozen,
        "require_memory_headroom",
        Mock(side_effect=AssertionError("load boundary reached")),
    )
    with (
        pytest.raises(ValueError, match="memory margin"),
        frozen.planner(tmp_path, False, {}, local_model=path),
    ):
        pytest.fail("invalid memory margin reached loading")


def test_rejected_negative_plan_is_not_counted_as_semantic_abstention():
    import importlib

    summarize = importlib.import_module("review_cultural_readers").control_summary
    rows = [
        {
            "expected": False,
            "accepted": False,
            "raw": '{"observations": [], "plan": null}',
        },
        {
            "expected": False,
            "accepted": False,
            "raw": json.dumps(READ),
            "error": "no search uses evidence",
        },
        {
            "expected": False,
            "accepted": False,
            "raw": '{"observations": [], "plan": {"interpretation": "No evidence"}}',
        },
    ]
    summary = summarize(rows)
    assert summary["negative_explicit_abstentions"] == 1
    assert summary["negative_rejections_with_error"] == 1
    assert summary["negative_empty_observation_plans_discarded"] == 1


def test_reader_review_preserves_model_identity_and_sealed_votes(tmp_path):
    import importlib

    review = importlib.import_module("review_cultural_readers")
    models = {name: tmp_path / name for name in ("first", "second")}
    for name, path in models.items():
        path.mkdir()
        payloads = {
            "inputs": {
                "fake": False,
                "cases": [
                    {"id": "case", "query": "query", "passages": [], "expected": None}
                ],
                "prompt": "shared",
                "types": [],
            },
            "results": [
                {
                    "id": "case",
                    "expected": None,
                    "accepted": name == "first",
                    "raw": "{}",
                    "seconds": 1,
                }
            ],
            "runtime": {"load_seconds": 1},
        }
        for file, value in payloads.items():
            (path / (file + ".json")).write_text(json.dumps(value))
    second_input = models["second"] / "inputs.json"
    altered = json.loads(second_input.read_text())
    second_input.write_text(
        json.dumps(altered | {"runtime_controls": {"parallel_slots": 1}})
    )
    with pytest.raises(ValueError, match="runtime_controls"):
        review.build(tmp_path / "mismatched", models)
    second_input.write_text(json.dumps(altered))
    directory = tmp_path / "review"
    review.build(directory, models)
    key = json.loads((directory / "key.json").read_text())
    ratings: dict[str, Any] = {"id": "case"}
    for side, model in key["case"].items():
        ratings[side] = {
            "fidelity": "pass" if model == "first" else "fail",
            "retrieval_ready": model == "first",
            "role_error": model == "second",
            "era_error": False,
            "unsupported_detail": False,
            "reason": "fixture",
        }
    path = directory / "assistant-votes.json"
    path.write_text(json.dumps({"cases": [ratings]}))
    scores = review.evaluate(directory)
    assert scores["first"]["real_retrieval_ready"] == 1
    assert scores["second"]["real_fidelity_failures"] == 1
    ratings["left"]["reason"] = "changed"
    path.write_text(json.dumps({"cases": [ratings]}))
    with pytest.raises(ValueError, match="sealed judgments changed"):
        review.evaluate(directory)


@pytest.mark.parametrize("custom", [False, True])
def test_reader_cli_sends_and_records_exact_selected_prompt(
    tmp_path, monkeypatch, custom
):
    import importlib
    from contextlib import contextmanager

    comparison = importlib.import_module("compare_cultural_readers")
    monkeypatch.setattr(comparison.demo, "ROOT", tmp_path)
    monkeypatch.setattr(
        comparison.demo,
        "catalog",
        lambda: {"one": {"product_type_name": "Jacket"}},
    )
    monkeypatch.setattr(
        comparison,
        "cases",
        lambda: [{"id": "case", "query": "query", "passages": [], "expected": None}],
    )
    for file in (
        "src/styleos/retrieval/cultural_routing.py",
        "scripts/run_transfer_comparison.py",
    ):
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture source")
    generate = Mock(return_value='{"observations": [], "plan": null}')

    @contextmanager
    def fake_planner(*args, **kwargs):
        yield generate

    monkeypatch.setattr(comparison.demo, "planner", fake_planner)
    output = tmp_path / "run"
    arguments = ["compare_cultural_readers.py", "--output", str(output)]
    prompt = comparison.READER_PROMPT
    if custom:
        prompt = "Exact alternate prompt with an accent: café.\n"
        path = tmp_path / "prompt.txt"
        path.write_text(prompt)
        arguments.extend(["--prompt", str(path)])
    monkeypatch.setattr(sys, "argv", arguments)
    comparison.main()
    saved = json.loads((output / "inputs.json").read_text())
    assert saved["prompt"] == generate.call_args.kwargs["system"] == prompt
    assert ("prompt_sha256" in saved) == custom


@pytest.mark.parametrize(
    "changed",
    [None, "model_config", "runner_sha256", "core_sha256", "runtime_controls"],
)
def test_prompt_contrast_allows_only_prompt_difference(tmp_path, changed):
    import importlib

    review = importlib.import_module("review_cultural_readers")
    conditions = {name: tmp_path / name for name in ("original", "clarified")}
    for name, path in conditions.items():
        path.mkdir()
        inputs = {
            "fake": False,
            "cases": [],
            "prompt": name,
            "types": ["Jacket"],
            "model_config": {"id": "fixed"},
            "core_sha256": "fixed",
            "runner_sha256": "fixed",
            "runtime_controls": {"parallel_slots": 1},
        }
        if name == "clarified" and changed:
            inputs[changed] = "different"
        for file, value in (("inputs", inputs), ("results", []), ("runtime", {})):
            (path / (file + ".json")).write_text(json.dumps(value))
    with pytest.raises(ValueError, match="conditions differ"):
        review.build(tmp_path / "wrong-mode", conditions)
    if changed:
        with pytest.raises(ValueError, match=changed):
            review.build(tmp_path / "review", conditions, contrast="prompt")
    else:
        directory = tmp_path / "review"
        review.build(directory, conditions, contrast="prompt")
        assert json.loads((directory / "conditions.json").read_text()) == {
            "contrast": "prompt"
        }
