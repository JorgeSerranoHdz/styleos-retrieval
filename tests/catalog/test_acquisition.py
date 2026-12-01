"""Tests for validated and resumable H&M image acquisition."""

from __future__ import annotations

import io
import urllib.error
from email.message import Message
from pathlib import Path

from PIL import Image

from styleos.catalog.acquisition import HmImageAcquirer, HttpImageResponse
from styleos.catalog.contracts import CanonicalProduct


def _product() -> CanonicalProduct:
    return CanonicalProduct(
        canonical_id="hm:0012345001",
        source_key="hm",
        source_revision="r1",
        source_order=0,
        article_id="0012345001",
        product_code="0012345",
        product_name="Test shirt",
        product_type_name=None,
        product_group_name=None,
        graphical_appearance_name=None,
        colour_group_name=None,
        perceived_colour_value_name=None,
        perceived_colour_master_name=None,
        department_name=None,
        index_name=None,
        index_group_name="Menswear",
        section_name=None,
        garment_group_name=None,
        detail_description=None,
        main_image_reference="https://example.test/001/0012345001.jpg",
        raw_metadata_checksum="sha256:" + "0" * 64,
    )


def _jpeg(size: tuple[int, int] = (128, 160)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, "blue").save(output, format="JPEG")
    return output.getvalue()


def test_acquisition_retries_then_persists_exact_original_and_resumes(tmp_path: Path) -> None:
    calls = 0

    def fetch(url: str, timeout: float) -> HttpImageResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError
        return HttpImageResponse(_jpeg(), "image/jpeg")

    acquirer = HmImageAcquirer(tmp_path, fetch=fetch)
    outcome = acquirer.acquire(_product())
    resumed = acquirer.acquire(_product())

    assert outcome.status == "success"
    assert outcome.attempts == 2
    assert (tmp_path / "0012345001.jpg").read_bytes() == _jpeg()
    assert resumed.status == "success"
    assert resumed.attempts == 0
    assert resumed.reason == "resumed_valid_file"


def test_acquisition_classifies_not_found_without_writing(tmp_path: Path) -> None:
    def fetch(url: str, timeout: float) -> HttpImageResponse:
        raise urllib.error.HTTPError(url, 404, "missing", Message(), None)

    outcome = HmImageAcquirer(tmp_path, fetch=fetch).acquire(_product())

    assert outcome.status == "not_found"
    assert not tuple(tmp_path.iterdir()) if tmp_path.exists() else True
