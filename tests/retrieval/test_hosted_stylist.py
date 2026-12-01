import fcntl
import json
from pathlib import Path

import pytest

from styleos.retrieval.hosted_stylist import (
    StylistConfig,
    StylistLedger,
    decode_response,
    payload_for,
    validate_decision,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def config():
    return StylistConfig.model_validate_json(
        (ROOT / "configs/evaluation/generalist-api-r15.json").read_text()
    )


def message(decision, *, status="completed"):
    return {
        "status": status,
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": json.dumps({"decision": decision})}
                ],
            }
        ],
    }


def test_optional_web_payload_uses_provider_limit(config):
    plain = payload_for(config, "query", "prompt", {"Shirt"}, web=False)
    web = payload_for(config, "query", "prompt", {"Shirt"}, web=True)
    assert plain == {key: value for key, value in web.items() if key in plain}
    assert set(web) - set(plain) == {
        "tools",
        "tool_choice",
        "max_tool_calls",
        "include",
    }
    assert web["max_tool_calls"] == 1
    assert web["tool_choice"] == "auto"
    assert web["store"] is False


def test_decisions_validate_source_and_delegate_plan():
    url = "https://example.org/fashion"
    response = message(
        {
            "kind": "plan",
            "plan": {"searches": []},
            "citations": [{"claim": "Observed feature", "url": url}],
        }
    )
    with pytest.raises(ValueError, match="unobserved"):
        validate_decision(decode_response(response, 1), json.loads)
    response["output"].append(
        {
            "type": "web_search_call",
            "action": {"type": "search", "sources": [{"url": url}]},
        }
    )
    with pytest.raises(ValueError, match="wrong type"):

        def reject(_):
            raise ValueError("wrong type")

        validate_decision(decode_response(response, 1), reject)
    assert (
        validate_decision(decode_response(response, 1), json.loads)["citations"][0][
            "url"
        ]
        == url
    )
    assert decode_response(response, 0)["error"] == "tool_limit_exceeded"
    clarifies = message({"kind": "clarify", "question": "¿Qué corte prefieres?"})
    assert validate_decision(decode_response(clarifies, 0), json.loads) == {
        "question": "¿Qué corte prefieres?"
    }
    assert "error" in decode_response(message({}, status="incomplete"), 1)


def test_missing_key_fails_before_transport(tmp_path, config, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="absent"):
        StylistLedger(tmp_path, config)
    assert not list(tmp_path.iterdir())


def test_concurrency_and_timeout_reservation_survive_reopen(tmp_path, config):
    payload = payload_for(config, "query", "prompt", {"Shirt"}, web=True)
    attempts = []

    def transport(_payload, _key, _timeout):
        attempts.append(True)
        raise TimeoutError("secret")

    limited = config.model_copy(update={"max_searches": 1})
    ledger = StylistLedger(tmp_path, limited, transport=transport)
    with (tmp_path / "api-run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            ledger.call("first", payload)
    assert ledger.call("first", payload)["error"] == "TimeoutError"
    resumed = StylistLedger(tmp_path, limited, transport=transport)
    assert resumed.call("first", payload)["resumed"] is True
    with pytest.raises(ValueError, match="budget"):
        resumed.call("second", payload)
    with pytest.raises(ValueError, match="differs"):
        resumed.call("first", payload | {"input": "other query"})
    assert attempts == [True]
    assert "secret" not in (tmp_path / "api-ledger.json").read_text()


def test_dollar_budget_blocks_before_request(tmp_path, config):
    payload = payload_for(config, "query", "prompt", {"Shirt"}, web=True)
    tiny = config.model_copy(update={"max_total_usd": 0.001})

    def unexpected(*_args):
        pytest.fail("attempted request despite reservation")

    with pytest.raises(ValueError, match="budget"):
        StylistLedger(tmp_path, tiny, transport=unexpected).call("first", payload)
