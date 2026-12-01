"""Focused checks for deterministic JSON-like content identity."""

from __future__ import annotations

import pytest

from styleos.canonical import canonical_content_bytes


def test_mapping_order_does_not_change_canonical_bytes() -> None:
    first = {"b": [2, 1], "a": "á"}
    second = {"a": "á", "b": [2, 1]}

    assert canonical_content_bytes(first) == canonical_content_bytes(second)
    assert canonical_content_bytes(first) == b'{"a":"\xc3\xa1","b":[2,1]}'


@pytest.mark.parametrize("value", [{"unordered"}, float("inf"), float("nan")])
def test_non_canonical_values_are_rejected(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        canonical_content_bytes(value)
