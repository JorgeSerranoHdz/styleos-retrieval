"""Lazy local adapter for the approved Qwen3-VL reranker checkpoint."""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Mapping, Sequence
from pathlib import Path

from styleos.reranking.config import RerankerConfig
from styleos.reranking.contracts import RerankerProduct, validate_reranker_scores


class RerankerDependencyError(RuntimeError):
    """Raised before any model download/load when local setup is incomplete."""


class RerankerRuntimeError(RuntimeError):
    """Raised when the exact frozen reranker runtime cannot be honored."""


class Qwen3VLRerankerAdapter:
    """Pointwise Qwen cross-encoder using a local-only pinned checkpoint.

    The checkpoint is intentionally loaded only on construction.  All ordinary
    imports, tests and preflight calls remain model-free.
    """

    def __init__(self, config: RerankerConfig, *, project_root: Path) -> None:
        try:
            torch = importlib.import_module("torch")
            hub = importlib.import_module("huggingface_hub")
            transformers = importlib.import_module("transformers")
            vision = importlib.import_module("qwen_vl_utils")
        except ModuleNotFoundError as error:
            raise RerankerDependencyError(
                "local reranker dependencies are not installed; stop at setup approval"
            ) from error
        _require_exact_dependency_versions(config.dependency_versions)
        if not torch.backends.mps.is_available():
            raise RerankerRuntimeError("approved MPS device is unavailable")
        dtype = getattr(torch, config.dtype, None)
        if dtype is None:
            raise RerankerRuntimeError("approved torch dtype is unavailable")
        snapshot = Path(
            hub.snapshot_download(
                repo_id=config.model_id,
                revision=config.model_revision,
                cache_dir=str(project_root / Path(config.checkpoint_cache_dir)),
                local_files_only=config.local_files_only,
            )
        )
        if not (snapshot / "config.json").is_file():
            raise RerankerRuntimeError("reranker checkpoint is incomplete")
        try:
            model_class = transformers.Qwen3VLForConditionalGeneration
            processor_class = transformers.AutoProcessor
        except AttributeError as error:
            raise RerankerRuntimeError("approved transformers build lacks Qwen3-VL support") from error
        language_model = model_class.from_pretrained(
            str(snapshot),
            # Transformers 4.57 emits a deprecation warning, but this spelling is
            # the Qwen/MPS path proven by the accepted finite-score smoke run.
            torch_dtype=dtype,
            local_files_only=True,
            trust_remote_code=True,
        ).to(config.device)
        processor = processor_class.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=True, padding_side="left"
        )
        vocabulary = processor.tokenizer.get_vocab()
        if "yes" not in vocabulary or "no" not in vocabulary:
            raise RerankerRuntimeError("reranker tokenizer lacks the frozen yes/no score tokens")
        self._torch = torch
        self._process_vision_info = vision.process_vision_info
        self._model = language_model.model.eval()
        self._processor = processor
        self._yes_minus_no = (
            language_model.lm_head.weight.data[vocabulary["yes"]]
            - language_model.lm_head.weight.data[vocabulary["no"]]
        ).detach().to(config.device, dtype=self._model.dtype)
        self._config = config

    def score_pairs(
        self,
        query_text: str,
        products: Sequence[RerankerProduct],
        *,
        batch_size: int | None = None,
    ) -> tuple[float, ...]:
        if not query_text.strip():
            raise RerankerRuntimeError("reranker query text is required")
        effective_batch_size = self._config.batch_size if batch_size is None else batch_size
        if effective_batch_size < 1:
            raise RerankerRuntimeError("reranker batch size must be positive")
        # Preserve the exact r1 batch-one path that passed the finite-score smoke.
        # The latency benchmark compares experimental multi-item batches to it.
        if effective_batch_size == 1:
            return self._score_pairs_serial(query_text=query_text, products=products)
        scores: list[float] = []
        with self._torch.inference_mode():
            for start in range(0, len(products), effective_batch_size):
                batch = products[start : start + effective_batch_size]
                pairs = [self._pair(query_text=query_text, product=product) for product in batch]
                texts = self._processor.apply_chat_template(
                    pairs, tokenize=False, add_generation_prompt=True
                )
                images, videos, video_kwargs = self._process_vision_info(
                    pairs,
                    image_patch_size=16,
                    return_video_kwargs=True,
                    return_video_metadata=True,
                )
                video_metadata = None
                if videos is not None:
                    videos, video_metadata = zip(*videos)
                    videos, video_metadata = list(videos), list(video_metadata)
                encoded = self._processor(
                    text=texts,
                    images=images,
                    videos=videos,
                    video_metadata=video_metadata,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                    do_resize=False,
                    **video_kwargs,
                )
                if int(encoded["input_ids"].shape[1]) > self._config.max_sequence_length:
                    raise RerankerRuntimeError("reranker batch exceeds frozen sequence length")
                encoded = encoded.to(self._config.device)
                hidden = self._model(**encoded).last_hidden_state[:, -1]
                batch_scores = self._torch.sigmoid(hidden @ self._yes_minus_no)
                # `.item()` is the MPS conversion path validated by the original
                # finite-score smoke; `.tolist()` produced non-finite values here.
                scores.extend(float(score.item()) for score in batch_scores)
        return validate_reranker_scores(scores, expected_count=len(products))

    def _score_pairs_serial(
        self, *, query_text: str, products: Sequence[RerankerProduct]
    ) -> tuple[float, ...]:
        scores: list[float] = []
        with self._torch.inference_mode():
            for product in products:
                pair = self._pair(query_text=query_text, product=product)
                text = self._processor.apply_chat_template(
                    [pair], tokenize=False, add_generation_prompt=True
                )
                images, videos, video_kwargs = self._process_vision_info(
                    [pair],
                    image_patch_size=16,
                    return_video_kwargs=True,
                    return_video_metadata=True,
                )
                video_metadata = None
                if videos is not None:
                    videos, video_metadata = zip(*videos)
                    videos, video_metadata = list(videos), list(video_metadata)
                encoded = self._processor(
                    text=text,
                    images=images,
                    videos=videos,
                    video_metadata=video_metadata,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                    do_resize=False,
                    **video_kwargs,
                )
                if int(encoded["input_ids"].shape[1]) > self._config.max_sequence_length:
                    raise RerankerRuntimeError("reranker pair exceeds frozen sequence length")
                encoded = encoded.to(self._config.device)
                hidden = self._model(**encoded).last_hidden_state[:, -1]
                score = self._torch.sigmoid(hidden @ self._yes_minus_no).item()
                scores.append(float(score))
        return validate_reranker_scores(scores, expected_count=len(products))

    def describe_runtime(self) -> dict[str, str]:
        return {
            "adapter": self._config.adapter,
            "model_loaded": "true",
            "model_id": self._config.model_id,
            "model_revision": self._config.model_revision,
            "device": self._config.device,
            "dtype": self._config.dtype,
            "visual_token_budget": str(self._config.visual_token_budget),
            "max_sequence_length": str(self._config.max_sequence_length),
            "batch_size": str(self._config.batch_size),
            "smoke_pair_count": str(self._config.smoke_pair_count),
            **{
                f"package:{name}": _installed_version(name)
                for name in sorted(self._config.dependency_versions)
            },
        }

    def _pair(self, *, query_text: str, product: RerankerProduct) -> list[dict[str, object]]:
        max_pixels = self._config.visual_token_budget * 1024
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Judge whether the Document meets the requirements based on "
                            "the Query and the Instruct provided. Answer only yes or no."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"<Instruct>: {self._config.instruction}"},
                    {"type": "text", "text": "<Query>:"},
                    {"type": "text", "text": query_text},
                    {"type": "text", "text": "\n<Document>:"},
                    {
                        "type": "image",
                        "image": f"file://{product.image_path.resolve()}",
                        "min_pixels": 4096,
                        "max_pixels": max_pixels,
                    },
                    {"type": "text", "text": product.document},
                ],
            },
        ]


def _installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError as error:
        raise RerankerRuntimeError(f"approved dependency {package} is missing") from error


def _require_exact_dependency_versions(required: Mapping[str, str]) -> None:
    for package, expected in required.items():
        observed = _installed_version(package)
        if observed != expected:
            raise RerankerRuntimeError(
                f"approved dependency {package} is {observed}, expected {expected}"
            )
