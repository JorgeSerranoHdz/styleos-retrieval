"""Compact query expansion; the original query remains authoritative."""

from __future__ import annotations

import json
import re
import subprocess

from pydantic import BaseModel, ConfigDict, Field, field_validator


def available_memory_gib(vm_stat: str) -> float:
    """Conservative macOS estimate: free + inactive + speculative pages.

    This is a pre-load guard, not a guarantee of maximum inference memory.
    Missing or malformed readings fail closed.
    """
    page_size = re.search(r"page size of (\d+) bytes", vm_stat)
    if page_size is None:
        raise ValueError("cannot determine macOS page size")
    pages = 0
    for field in ("free", "inactive", "speculative"):
        match = re.search(rf"^Pages {field}:\s+(\d+)\.", vm_stat, re.MULTILINE)
        if match is None:
            raise ValueError(f"cannot determine {field} pages")
        pages += int(match[1])
    return pages * int(page_size[1]) / 2**30


def require_memory_headroom(minimum_gib: float) -> float:
    """Refuse model loading when the configured safety margin is unavailable."""
    snapshot = subprocess.run(
        ["/usr/bin/vm_stat"], check=True, capture_output=True, text=True, timeout=5
    )
    available = available_memory_gib(snapshot.stdout)
    if available < minimum_gib:
        raise RuntimeError(
            f"memory gate: {available:.2f} GiB available; {minimum_gib} GiB required. "
            "Close unused applications and retry; no model was loaded."
        )
    return available


class Expansion(BaseModel):
    """A supplemental search description, never a replacement query or filter."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    brief: str = Field(
        max_length=600,
        description="An English menswear search sentence, at most 45 words. Empty if uncertain.",
    )

    @field_validator("brief")
    @classmethod
    def limit_words(cls, value: str) -> str:
        if len(value.split()) > 45:
            raise ValueError("brief exceeds 45 words")
        return value


def parse_expansion(raw: str, *, max_words: int = 45) -> Expansion:
    """Validate the raw response without silently repairing semantic content."""
    expansion = Expansion.model_validate_json(raw)
    if len(expansion.brief.split()) > max_words:
        raise ValueError(f"brief exceeds {max_words} words")
    return expansion


def retrieval_text(query: str, expansion: Expansion) -> str:
    """Retain the original even when a supplemental description is available."""

    return query if not expansion.brief else f"{query}\n{expansion.brief}"


def messages_for(
    query: str, system: str, examples: list[dict[str, str]]
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system}]
    for example in examples:
        messages.extend(
            [
                {"role": "user", "content": example["query"]},
                {
                    "role": "assistant",
                    "content": json.dumps({"brief": example["brief"]}),
                },
            ]
        )
    messages.append({"role": "user", "content": query})
    return messages
