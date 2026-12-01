"""Canonical bytes for deterministic identities of JSON-like content."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from decimal import Decimal


def canonical_content_bytes(value: object) -> bytes:
    """Serialize JSON-like content with stable keys and numeric rendering."""

    return _render(value).encode("utf-8")


def _render(value: object) -> str:
    if isinstance(value, Mapping):
        members: list[str] = []
        for key in sorted(value):
            if not isinstance(key, str):
                raise TypeError("canonical mappings require string keys")
            members.append(
                f"{json.dumps(key, ensure_ascii=False)}:{_render(value[key])}"
            )
        return "{" + ",".join(members) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_render(item) for item in value) + "]"
    if isinstance(value, (set, frozenset)):
        raise TypeError("unordered collections are not canonical content")
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical content requires finite numbers")
        return _render_decimal(Decimal(str(value)))
    if isinstance(value, Decimal):
        return _render_decimal(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise TypeError(f"unsupported canonical content type: {type(value).__name__}")


def _render_decimal(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError("canonical content requires finite numbers")
    if value.is_zero():
        return "0"
    return format(value.normalize(), "f")
