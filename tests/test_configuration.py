"""Tests for checksum-protected frozen configs."""

from __future__ import annotations

import pytest

from styleos.configuration import ConfigValidationError, FrozenConfig, config_checksum


def test_frozen_config_requires_its_exact_content_checksum() -> None:
    value = {
        "schema_version": "1",
        "config_id": "source-r1",
        "state": "frozen",
        "source_revision": "abc123",
    }
    config = FrozenConfig.from_mapping(value | {"content_checksum": config_checksum(value)})

    assert config.payload["source_revision"] == "abc123"


def test_config_rejects_stale_checksum() -> None:
    with pytest.raises(ConfigValidationError, match="content_checksum"):
        FrozenConfig.from_mapping(
            {
                "schema_version": "1",
                "config_id": "source-r1",
                "state": "frozen",
                "source_revision": "abc123",
                "content_checksum": "sha256:" + "0" * 64,
            }
        )
