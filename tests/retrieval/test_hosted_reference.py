"""External requests stay explicit, bounded and reject non-final output."""

import json
from unittest.mock import Mock

import pytest

from styleos.retrieval.hosted_reference import HostedReference, ReferenceConfig


def config(**changes):
    return ReferenceConfig(
        **(
            {
                "model": "gpt-6.2-sol",
                "reasoning_effort": "medium",
                "max_calls": 1,
                "max_total_usd": 1.0,
                "max_input_bytes": 16000,
                "max_output_tokens": 2048,
                "timeout_seconds": 30.0,
            }
            | changes
        )
    )


def completed():
    return {
        "model": "returned-snapshot",
        "status": "completed",
        "usage": {"input_tokens": 10, "output_tokens": 20},
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "content": [{"type": "output_text", "text": '{"queries": []}'}],
            },
        ],
    }


FORMAT = {"type": "json_object", "schema": {"type": "object"}}


def test_request_is_source_bound_and_key_never_saved(tmp_path):
    transport = Mock(return_value=completed())
    generate = HostedReference(tmp_path, config(), transport=transport)
    assert (
        generate("public text", system="instructions", response_format=FORMAT)
        == '{"queries": []}'
    )
    payload, _, _ = transport.call_args.args
    assert payload["store"] is False
    assert payload["text"]["format"]["schema"] == FORMAT["schema"]
    assert payload["reasoning"] == {"effort": "medium"}
    assert all("injected-test-key" not in p.read_text() for p in tmp_path.iterdir())
    with pytest.raises(ValueError, match="budget exhausted"):
        generate("more", system="instructions", response_format=FORMAT)
    assert transport.call_count == 1


@pytest.mark.parametrize(
    "response",
    [
        completed() | {"status": "incomplete"},
        completed()
        | {"output": [{"type": "message", "content": [{"type": "refusal"}]}]},
        completed() | {"output": []},
    ],
)
def test_refusal_and_incomplete_never_admit_but_keep_reservation(tmp_path, response):
    generate = HostedReference(
        tmp_path, config(), transport=Mock(return_value=response)
    )
    with pytest.raises(ValueError):
        generate("public", system="instructions", response_format=FORMAT)
    assert len(json.loads((tmp_path / "api-ledger.json").read_text())) == 1


def test_missing_key_and_overlarge_inputs_do_not_reach_transport(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="absent"):
        HostedReference(tmp_path, config())
    transport = Mock(side_effect=AssertionError("unexpected request"))
    generate = HostedReference(tmp_path, config(), transport=transport)
    with pytest.raises(ValueError, match="byte budget"):
        generate("x" * 17000, system="instructions", response_format=FORMAT)
    assert not (tmp_path / "api-ledger.json").exists()


def test_dollar_limit_and_concurrent_job_fail_before_network(tmp_path):
    transport = Mock(side_effect=AssertionError("unexpected request"))
    generate = HostedReference(
        tmp_path, config(max_total_usd=0.001), transport=transport
    )
    with pytest.raises(BlockingIOError):
        HostedReference(tmp_path, config(), transport=transport)
    with pytest.raises(ValueError, match="budget exhausted"):
        generate("public", system="instructions", response_format=FORMAT)
    assert not (tmp_path / "api-ledger.json").exists()
