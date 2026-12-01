"""Deterministic, checksum-protected configuration contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


class ConfigValidationError(ValueError):
    """Raised when a config is malformed, mutable, or checksum-inconsistent."""


@dataclass(frozen=True, slots=True)
class FrozenConfig:
    """An immutable config whose ID and content checksum are validated together."""

    schema_version: str
    config_id: str
    state: str
    payload: Mapping[str, object]
    content_checksum: str

    def __post_init__(self) -> None:
        if not self.schema_version.strip() or not self.config_id.strip():
            raise ConfigValidationError("schema_version and config_id must be non-empty")
        if self.state not in {"draft", "frozen"}:
            raise ConfigValidationError("state must be draft or frozen")
        expected = config_checksum(
            {
                "schema_version": self.schema_version,
                "config_id": self.config_id,
                "state": self.state,
                **dict(self.payload),
            }
        )
        if self.content_checksum != expected:
            raise ConfigValidationError("content_checksum does not match config content")
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> FrozenConfig:
        required = {"schema_version", "config_id", "state", "content_checksum"}
        missing = sorted(required - set(value))
        if missing:
            raise ConfigValidationError(f"config missing required fields: {', '.join(missing)}")
        payload = {key: nested for key, nested in value.items() if key not in required}
        fields = {key: value[key] for key in required}
        if not all(isinstance(item, str) for item in fields.values()):
            raise ConfigValidationError("core config fields must be strings")
        return cls(payload=payload, **fields)  # type: ignore[arg-type]


def config_checksum(value_without_checksum: Mapping[str, object]) -> str:
    """Return the prefixed SHA-256 checksum of canonical JSON config bytes."""

    rendered = json.dumps(
        value_without_checksum,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(rendered).hexdigest()}"


def load_frozen_config(path: Path) -> FrozenConfig:
    """Load one JSON config and reject non-object JSON or stale content."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigValidationError("config root must be a JSON object")
    return FrozenConfig.from_mapping(value)
