"""Budgeted stylist transport and validation for the Responses API experiment."""

import fcntl
import hashlib
import json
import os
import time
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from styleos.retrieval.hosted_reference import post_response


class StylistConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    model: str = Field(pattern=r"^gpt-6-luna$")
    reasoning_effort: str = Field(pattern=r"^low$")
    max_calls: int = Field(ge=1, le=30)
    max_searches: int = Field(ge=0, le=15)
    max_total_usd: float = Field(gt=0, le=2)
    max_input_bytes: int = Field(ge=1000, le=16000)
    max_output_tokens: int = Field(ge=512, le=1500)
    timeout_seconds: int = Field(ge=10, le=90)
    input_usd_per_million: float = Field(gt=0)
    output_usd_per_million: float = Field(gt=0)
    search_usd_per_call: float = Field(gt=0)
    context_upper_bound: int = Field(ge=128000, le=128000)
    pricing_checked: str = Field(pattern=r"^\d{4}-\d\d-\d\d$")


def object_schema(**fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def payload_for(config, query, prompt, vocabulary, *, web):
    string = {"type": "string"}
    plan = object_schema(
        interpretation=string,
        searches={
            "type": "array",
            "items": object_schema(
                description=string,
                types={
                    "type": "array",
                    "items": {"type": "string", "enum": sorted(vocabulary)},
                },
            ),
        },
    )
    citations = {"type": "array", "items": object_schema(claim=string, url=string)}
    schema = object_schema(
        decision={
            "anyOf": [
                object_schema(
                    kind={"type": "string", "enum": ["plan"]},
                    plan=plan,
                    citations=citations,
                ),
                object_schema(
                    kind={"type": "string", "enum": ["clarify"]}, question=string
                ),
            ]
        }
    )
    payload = {
        "model": config.model,
        "reasoning": {"effort": config.reasoning_effort},
        "input": query,
        "instructions": prompt,
        "store": False,
        "service_tier": "default",
        "max_output_tokens": config.max_output_tokens,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "stylist",
                "strict": True,
                "schema": schema,
            }
        },
    }
    if web:
        payload.update(
            tools=[{"type": "web_search"}],
            tool_choice="auto",
            max_tool_calls=1,
            include=["web_search_call.action.sources"],
        )
    if len(json.dumps(payload).encode()) > config.max_input_bytes:
        raise ValueError("input byte budget exceeded")
    return payload


def cost(config, input_tokens, output_tokens, searches):
    return (
        input_tokens * config.input_usd_per_million
        + output_tokens * config.output_usd_per_million
    ) / 1_000_000 + searches * config.search_usd_per_call


def reservation(config, payload):
    searches = payload.get("max_tool_calls", 0)
    # Reserve a full model search window and an extra search window for
    # tool-internal context accounting. This is a local estimate.
    tokens = (
        config.context_upper_bound * 2
        if searches
        else len(json.dumps(payload).encode()) + 2048
    )
    return cost(config, tokens, config.max_output_tokens, searches)


def decode_response(response, max_searches) -> dict[str, Any]:
    calls = []
    sources = {}
    annotations = []
    final = []
    refused = False
    for item in response.get("output", []):
        if item.get("type") == "web_search_call":
            action = item.get("action") or {}
            calls.append(
                {
                    "id": item.get("id"),
                    "status": item.get("status"),
                    "action": action.get("type"),
                }
            )
            for source in action.get("sources") or []:
                if isinstance(source.get("url"), str):
                    sources[source["url"]] = {
                        "url": source["url"],
                        "title": source.get("title"),
                    }
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "refusal":
                    refused = True
                if part.get("type") == "output_text":
                    final.append(part["text"])
                    annotations.extend(
                        {
                            key: a[key]
                            for key in (
                                "type",
                                "url",
                                "title",
                                "start_index",
                                "end_index",
                            )
                            if key in a
                        }
                        for a in part.get("annotations", [])
                        if a.get("type") == "url_citation"
                    )
    for annotation in annotations:
        if isinstance(annotation.get("url"), str):
            sources.setdefault(
                annotation["url"],
                {"url": annotation["url"], "title": annotation.get("title")},
            )
    audit = {
        key: response.get(key)
        for key in ("id", "model", "status", "usage", "incomplete_details")
    }
    audit.update(
        web_calls=calls, sources=list(sources.values()), annotations=annotations
    )
    if len(calls) > max_searches:
        audit["error"] = "tool_limit_exceeded"
    elif refused or response.get("status") != "completed" or len(final) != 1:
        audit["error"] = "refusal" if refused else "incomplete_or_missing_json"
    else:
        audit["final_text"] = final[0]
    return audit


def validate_decision(audit, validate_plan) -> dict[str, Any]:
    decoded = json.loads(audit["final_text"])
    if not isinstance(decoded, dict) or set(decoded) != {"decision"}:
        raise ValueError("invalid decision envelope")
    value = decoded["decision"]
    if (
        isinstance(value, dict)
        and value.get("kind") == "clarify"
        and set(value) == {"kind", "question"}
    ):
        question = value["question"]
        if isinstance(question, str) and 0 < len(question.strip()) <= 350:
            return {"question": question.strip()}
    if (
        not isinstance(value, dict)
        or value.get("kind") != "plan"
        or set(value) != {"kind", "plan", "citations"}
    ):
        raise ValueError("invalid decision")
    citations = value["citations"]
    observed = {s["url"] for s in audit["sources"]} if audit["web_calls"] else set()
    if not isinstance(citations, list) or len(citations) > 8:
        raise ValueError("invalid citations")
    for item in citations:
        if not isinstance(item, dict) or set(item) != {"claim", "url"}:
            raise ValueError("invalid citation")
        url, claim = item["url"], item["claim"]
        if (
            not isinstance(url, str)
            or url not in observed
            or urlsplit(url).scheme not in {"http", "https"}
        ):
            raise ValueError("unobserved source")
        if not isinstance(claim, str) or not 1 <= len(claim.strip()) <= 350:
            raise ValueError("invalid cited claim")
    return {"plan": validate_plan(json.dumps(value["plan"])), "citations": citations}


class StylistLedger:
    """Persistent reservations survive timeouts and interruptions."""

    def __init__(self, directory: Path, config, *, transport=None):
        self.directory = directory
        self.config = config
        self.transport = post_response if transport is None else transport
        self.key = (
            os.environ.get("OPENAI_API_KEY") if transport is None else "simulated"
        )
        if not self.key:
            raise ValueError("OPENAI_API_KEY is absent")
        self.path = directory / "api-ledger.json"

    def save(self, records):
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w") as file:
            json.dump(records, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(self.path)

    def call(self, identifier, payload):
        serialized = json.dumps(payload, sort_keys=True).encode()
        with (self.directory / "api-run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            records = json.loads(self.path.read_text()) if self.path.exists() else {}
            request_digest = hashlib.sha256(serialized).hexdigest()
            if identifier in records:
                record = records[identifier]
                if record["request_sha256"] != request_digest:
                    raise ValueError("previous request differs")
                return record.get("response", {"error": "interrupted_call"}) | {
                    "resumed": True
                }
            if any(
                r.get("response", {}).get("error")
                in {"reservation_exceeded", "tool_limit_exceeded"}
                for r in records.values()
            ):
                raise ValueError("previous response violated a budget assumption")
            reserved = reservation(self.config, payload)
            searches = payload.get("max_tool_calls", 0)
            if (
                len(records) >= self.config.max_calls
                or sum(r["reserved_searches"] for r in records.values()) + searches
                > self.config.max_searches
                or sum(r["reserved_usd"] for r in records.values()) + reserved
                > self.config.max_total_usd
            ):
                raise ValueError("r15 budget exhausted")
            record = {
                "request_sha256": request_digest,
                "reserved_searches": searches,
                "reserved_usd": reserved,
            }
            records[identifier] = record
            self.save(records)
            started = time.monotonic()
            try:
                result: dict[str, Any] = decode_response(
                    self.transport(payload, self.key, self.config.timeout_seconds),
                    searches,
                )
            except (
                OSError,
                HTTPException,
                TypeError,
                ValueError,
                KeyError,
                AttributeError,
            ) as error:
                # Provider response bodies and request headers may contain secrets.
                result = {"error": type(error).__name__}
            result["seconds"] = time.monotonic() - started
            usage = result.get("usage")
            if isinstance(usage, dict) and all(
                type(usage.get(k)) is int and usage[k] >= 0
                for k in ("input_tokens", "output_tokens")
            ):
                result["estimated_usd"] = cost(
                    self.config,
                    usage["input_tokens"],
                    usage["output_tokens"],
                    len(result["web_calls"]),
                )
                if result["estimated_usd"] > reserved:
                    result["error"] = "reservation_exceeded"
            record["response"] = result
            self.save(records)
            return result
