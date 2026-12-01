"""Optional real-encoder adapters kept import-safe before local model approval."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from styleos.embeddings.config import EncoderConfig
from styleos.embeddings.contracts import validate_embedding_batch


class EncoderDependencyError(RuntimeError):
    """Raised when approved optional runtime packages are not installed."""


class EncoderRuntimeError(RuntimeError):
    """Raised when the exact approved runtime cannot be honored."""


class Qwen3VLEmbeddingAdapter:
    """Sentence Transformers wrapper for one pinned Qwen multimodal checkpoint."""

    def __init__(
        self,
        config: EncoderConfig,
        *,
        batch_size: int,
        project_root: Path,
        visual_token_budget: int | None = None,
    ) -> None:
        config.require_approved()
        if config.adapter != "qwen3_vl_official_local":
            raise EncoderRuntimeError(
                "real adapter requires the official local Qwen embedding wrapper"
            )
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if visual_token_budget is not None:
            if (
                config.allowed_visual_token_budgets
                and visual_token_budget not in config.allowed_visual_token_budgets
            ):
                raise EncoderRuntimeError("visual token budget is not approved")
            max_pixels = visual_token_budget * 1024
            if max_pixels > config.max_pixels:
                raise EncoderRuntimeError("visual token budget exceeds encoder limit")
        else:
            max_pixels = config.max_pixels
        try:
            torch = importlib.import_module("torch")
            huggingface_hub = importlib.import_module("huggingface_hub")
        except ModuleNotFoundError as error:
            raise EncoderDependencyError(
                "local encoder dependencies are not installed; stop at setup approval"
            ) from error

        _require_exact_dependency_versions(config.dependency_versions)

        if not torch.backends.mps.is_available():
            raise EncoderRuntimeError("approved MPS device is unavailable")
        try:
            torch_dtype = getattr(torch, config.dtype)
        except AttributeError as error:
            raise EncoderRuntimeError("approved torch dtype is unavailable") from error

        cache_dir = project_root / Path(config.checkpoint_cache_dir)
        snapshot_path = Path(
            huggingface_hub.snapshot_download(
                repo_id=config.model_id,
                revision=config.model_revision,
                cache_dir=str(cache_dir),
                local_files_only=config.local_files_only,
            )
        )
        model_class = _load_official_embedder(snapshot_path)
        self._model = model_class(
            model_name_or_path=str(snapshot_path),
            dtype=torch_dtype,
            min_pixels=config.min_pixels,
            max_pixels=max_pixels,
        )
        self._model.model.to(config.device)
        self._model.model.eval()
        self._torch = torch
        self._config = config
        self._batch_size = batch_size
        self._max_pixels = max_pixels
        self._visual_token_budget = visual_token_budget

    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return self._encode(tuple(texts), self._config.prompts["query"])

    def encode_product_texts(
        self, texts: Sequence[str]
    ) -> tuple[tuple[float, ...], ...]:
        return self._encode(tuple(texts), self._config.prompts["product_text"])

    def encode_product_images(
        self, paths: Sequence[Path]
    ) -> tuple[tuple[float, ...], ...]:
        return self._encode(
            tuple(str(path.resolve()) for path in paths),
            self._config.prompts["product_image"],
            modality="image",
        )

    def describe_runtime(self) -> dict[str, str]:
        packages = {
            package: _installed_version(package)
            for package in self._config.dependency_versions
        }
        return {
            "adapter": self._config.adapter,
            "model_id": self._config.model_id,
            "model_revision": self._config.model_revision,
            "checkpoint_cache_dir": str(self._config.checkpoint_cache_dir),
            "device": self._config.device,
            "dtype": self._config.dtype,
            "output_dimension": str(self._config.output_dimension),
            "min_pixels": str(self._config.min_pixels),
            "max_pixels": str(self._max_pixels),
            "configured_max_visual_tokens": str(self._max_pixels // 1024),
            "visual_token_budget": (
                str(self._visual_token_budget)
                if self._visual_token_budget is not None
                else "default"
            ),
            **{
                f"package:{name}": version for name, version in sorted(packages.items())
            },
        }

    def describe_image_inputs(self, paths: Sequence[Path]) -> list[dict[str, int]]:
        """Expose bounded encoder-input telemetry without modifying source JPEGs."""

        try:
            from PIL import Image
        except ModuleNotFoundError as error:  # pragma: no cover - setup boundary
            raise EncoderDependencyError("Pillow is required for image telemetry") from error
        telemetry: list[dict[str, int]] = []
        for path in paths:
            with Image.open(path) as image:
                width, height = image.size
            bounded_width, bounded_height = _bounded_image_dimensions(
                width, height, self._max_pixels
            )
            telemetry.append(
                {
                    "source_width": width,
                    "source_height": height,
                    "bounded_width": bounded_width,
                    "bounded_height": bounded_height,
                    "bounded_pixels": bounded_width * bounded_height,
                    "bounded_visual_tokens": (bounded_width * bounded_height) // 1024,
                }
            )
        return telemetry

    def _encode(
        self, inputs: Sequence[Any], prompt: str, *, modality: str = "text"
    ) -> tuple[tuple[float, ...], ...]:
        vectors: list[list[float]] = []
        with self._torch.inference_mode():
            for start in range(0, len(inputs), self._batch_size):
                batch = inputs[start : start + self._batch_size]
                matrix = self._model.process(
                    [{"instruction": prompt, modality: value} for value in batch],
                    normalize=True,
                )
                matrix = self._torch.nn.functional.normalize(
                    matrix.to(dtype=self._torch.float32), p=2, dim=-1
                )
                vectors.extend(matrix.to(device="cpu").tolist())
        return validate_embedding_batch(vectors, len(inputs))


def _installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError as error:
        raise EncoderRuntimeError(
            f"approved dependency {package} is missing"
        ) from error


def _require_exact_dependency_versions(required: Mapping[str, str]) -> None:
    for package, expected in required.items():
        observed = _installed_version(package)
        if observed != expected:
            raise EncoderRuntimeError(
                f"approved dependency {package} is {observed}, expected {expected}"
            )


def _load_official_embedder(snapshot_path: Path) -> type[Any]:
    script_path = snapshot_path / "scripts" / "qwen3_vl_embedding.py"
    if not script_path.is_file():
        raise EncoderRuntimeError("official Qwen embedding wrapper is missing")
    spec = importlib.util.spec_from_file_location(
        "styleos_qwen3_vl_embedding", script_path
    )
    if spec is None or spec.loader is None:
        raise EncoderRuntimeError("official Qwen embedding wrapper cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    embedder = getattr(module, "Qwen3VLEmbedder", None)
    if embedder is None:
        raise EncoderRuntimeError("official Qwen embedding wrapper is malformed")
    return embedder


def _bounded_image_dimensions(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """Return a 32-pixel-aligned upper-bound resize used for telemetry.

    The checkpoint's own processor performs the actual transform. This conservative
    calculation is intentionally reported as bounded telemetry rather than claiming
    an exact processor output.
    """

    if width < 1 or height < 1:
        raise EncoderRuntimeError("image dimensions must be positive")
    source_pixels = width * height
    scale = min(1.0, (max_pixels / source_pixels) ** 0.5)
    bounded_width = max(32, int(width * scale) // 32 * 32)
    bounded_height = max(32, int(height * scale) // 32 * 32)
    while bounded_width * bounded_height > max_pixels:
        if bounded_width >= bounded_height and bounded_width > 32:
            bounded_width -= 32
        elif bounded_height > 32:
            bounded_height -= 32
        else:  # pragma: no cover - impossible for approved budgets
            raise EncoderRuntimeError("pixel budget cannot fit one visual token")
    return bounded_width, bounded_height
