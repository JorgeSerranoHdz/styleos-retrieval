"""Resumable, validated acquisition of the canonical H&M main images."""

from __future__ import annotations

import io
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError

from styleos.catalog.contracts import CanonicalProduct

AcquisitionStatus = Literal[
    "success",
    "not_found",
    "timeout",
    "transport_error",
    "invalid_content_type",
    "decode_error",
    "too_small",
]


@dataclass(frozen=True, slots=True)
class HttpImageResponse:
    """Transport-neutral response used by the downloader and its tests."""

    content: bytes
    content_type: str | None


@dataclass(frozen=True, slots=True)
class AcquisitionOutcome:
    """The immutable outcome for one exact canonical product image."""

    canonical_id: str
    article_id: str
    requested_url: str
    status: AcquisitionStatus
    attempts: int
    byte_checksum: str | None = None
    width: int | None = None
    height: int | None = None
    local_path: str | None = None
    reason: str | None = None


def fetch_http(url: str, timeout: float) -> HttpImageResponse:
    """Fetch bounded H&M image bytes without following alternate references."""

    request = urllib.request.Request(url, headers={"User-Agent": "StyleOS/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return HttpImageResponse(response.read(), response.headers.get("Content-Type"))


class HmImageAcquirer:
    """Store validated originals at a stable article-ID path and safely resume."""

    def __init__(
        self,
        image_dir: Path,
        *,
        fetch: Callable[[str, float], HttpImageResponse] = fetch_http,
        timeout_seconds: float = 30.0,
        max_attempts: int = 3,
        min_dimension: int = 128,
    ) -> None:
        self._image_dir = image_dir
        self._fetch = fetch
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._min_dimension = min_dimension

    def acquire(self, product: CanonicalProduct) -> AcquisitionOutcome:
        """Fetch exactly the canonical URL, or reuse a locally valid original."""

        destination = self._image_dir / f"{product.article_id}.jpg"
        existing = self._valid_existing(destination)
        if existing is not None:
            checksum, width, height = existing
            return AcquisitionOutcome(
                product.canonical_id,
                product.article_id,
                product.main_image_reference,
                "success",
                0,
                checksum,
                width,
                height,
                str(destination),
                "resumed_valid_file",
            )

        last_status: AcquisitionStatus = "transport_error"
        last_reason = "unknown"
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._fetch(product.main_image_reference, self._timeout_seconds)
            except urllib.error.HTTPError as error:
                last_status = "not_found" if error.code == 404 else "transport_error"
                last_reason = f"http_{error.code}"
            except TimeoutError:
                last_status, last_reason = "timeout", "timeout"
            except (OSError, urllib.error.URLError) as error:
                last_status, last_reason = "transport_error", type(error).__name__
            else:
                media_type = (response.content_type or "").split(";", 1)[0].strip().lower()
                if not media_type.startswith("image/"):
                    return self._failure(product, "invalid_content_type", attempt, media_type)
                try:
                    width, height = _dimensions(response.content)
                except (UnidentifiedImageError, OSError, ValueError) as error:
                    return self._failure(product, "decode_error", attempt, type(error).__name__)
                if min(width, height) < self._min_dimension:
                    return self._failure(product, "too_small", attempt, f"{width}x{height}")
                self._image_dir.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".jpg.incomplete")
                temporary.write_bytes(response.content)
                os.replace(temporary, destination)
                checksum = f"sha256:{sha256(response.content).hexdigest()}"
                return AcquisitionOutcome(
                    product.canonical_id,
                    product.article_id,
                    product.main_image_reference,
                    "success",
                    attempt,
                    checksum,
                    width,
                    height,
                    str(destination),
                )
            if attempt < self._max_attempts:
                time.sleep(0.25 * attempt)
        return self._failure(product, last_status, self._max_attempts, last_reason)

    def acquire_many(
        self, products: Iterable[CanonicalProduct], *, workers: int = 8
    ) -> tuple[AcquisitionOutcome, ...]:
        """Acquire a deterministic input sequence with bounded parallelism."""

        if workers < 1:
            raise ValueError("workers must be positive")
        product_list = tuple(products)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return tuple(executor.map(self.acquire, product_list))

    def _valid_existing(self, destination: Path) -> tuple[str, int, int] | None:
        if not destination.is_file():
            return None
        try:
            content = destination.read_bytes()
            width, height = _dimensions(content)
        except (OSError, UnidentifiedImageError, ValueError):
            return None
        if min(width, height) < self._min_dimension:
            return None
        return f"sha256:{sha256(content).hexdigest()}", width, height

    @staticmethod
    def _failure(
        product: CanonicalProduct,
        status: AcquisitionStatus,
        attempts: int,
        reason: str,
    ) -> AcquisitionOutcome:
        return AcquisitionOutcome(
            product.canonical_id,
            product.article_id,
            product.main_image_reference,
            status,
            attempts,
            reason=reason,
        )


def _dimensions(content: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(content)) as image:
        image.verify()
    with Image.open(io.BytesIO(content)) as image:
        return image.size
