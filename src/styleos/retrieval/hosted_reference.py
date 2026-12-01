"""Optional, budgeted Responses API reference; never used by the local demo."""

import fcntl
import json
import os
import time
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field


class ReferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    model: str = Field(pattern=r"^gpt-6\.2-sol$")
    reasoning_effort: str = Field(pattern="^medium$")
    max_calls: int = Field(ge=1, le=10)
    max_total_usd: float = Field(gt=0, le=1)
    max_input_bytes: int = Field(ge=1000, le=16000)
    max_output_tokens: int = Field(ge=768, le=2048)
    timeout_seconds: float = Field(ge=10, le=90)


def request_payload(config, text, system, response_format):
    if response_format.get("type") != "json_object" or "schema" not in response_format:
        raise ValueError("a source-bound JSON schema is required")
    payload = {
        "model": config.model,
        "instructions": system,
        "input": text,
        "store": False,
        "service_tier": "default",
        "reasoning": {"effort": config.reasoning_effort},
        "max_output_tokens": config.max_output_tokens,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "garment_queries",
                "strict": True,
                "schema": response_format["schema"],
            }
        },
    }
    size = len(json.dumps(payload, ensure_ascii=False).encode())
    if size > config.max_input_bytes:
        raise ValueError("hosted input byte budget exceeded")
    return payload


def reserve_usd(config, payload):
    # Deliberately overestimate: one token per UTF-8 byte plus protocol overhead.
    # $2.50 input covers the published $2 rate and optional 30m cache-write rate;
    # $10 output includes reasoning tokens. Rates checked 2026-11-24.
    tokens = len(json.dumps(payload, ensure_ascii=False).encode()) + 2048
    return (tokens * 2.5 + config.max_output_tokens * 10) / 1_000_000


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("API redirect refused")


def post_response(payload, key, timeout):
    request = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        body = response.read(1_000_001)
        if len(body) > 1_000_000:
            raise ValueError("hosted response exceeds byte budget")
        return json.loads(body)


class HostedReference:
    def __init__(self, directory: Path, config, *, transport=None):
        self.directory, self.config = directory, config
        self.transport = transport or post_response
        self.key = (
            os.environ.get("OPENAI_API_KEY")
            if transport is None
            else "injected-test-key"
        )
        if not self.key:
            raise ValueError("OPENAI_API_KEY is absent; no API request was made")
        self.lock = (directory / "api-run.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.path = directory / "api-ledger.json"
        self.calls = json.loads(self.path.read_text()) if self.path.exists() else []

    def save(self):
        path = self.path.with_suffix(".tmp")
        path.write_text(json.dumps(self.calls, ensure_ascii=False, indent=2) + "\n")
        path.replace(self.path)

    def __call__(self, text, *, system, response_format):
        payload = request_payload(self.config, text, system, response_format)
        reserved = reserve_usd(self.config, payload)
        if (
            len(self.calls) >= self.config.max_calls
            or sum(c["reserved_usd"] for c in self.calls) + reserved
            > self.config.max_total_usd
        ):
            raise ValueError("hosted call or dollar budget exhausted")
        call = {"reserved_usd": reserved, "status": "started"}
        index = len(self.calls)
        self.calls.append(call)
        self.save()  # Failures retain reservation; never automatically retry billing.
        (self.directory / f"api-request-{index:02}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        )
        start = time.monotonic()
        try:
            response = self.transport(payload, self.key, self.config.timeout_seconds)
            call.update(
                {
                    k: response.get(k)
                    for k in ("id", "model", "status", "usage", "incomplete_details")
                }
            )
            final = []
            for item in response.get("output", []):
                if item.get("type") == "message":
                    for part in item.get("content", []):
                        if part.get("type") == "refusal":
                            raise ValueError("hosted reference refused")
                        if part.get("type") == "output_text":
                            final.append(part["text"])
            if response.get("status") != "completed" or len(final) != 1:
                raise ValueError("hosted response incomplete or missing final JSON")
            call["final_text"] = final[0]
            return final[0]
        except Exception as exc:
            call["error_type"] = type(exc).__name__
            raise
        finally:
            call["seconds"] = time.monotonic() - start
            self.save()
