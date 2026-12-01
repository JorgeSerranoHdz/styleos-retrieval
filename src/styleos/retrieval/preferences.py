"""Build separate visual and textual preference vectors from explicit product IDs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from styleos.configuration import config_checksum
from styleos.retrieval.full_catalog_fusion import ProductMatrices

FORMULA = "normalized-positive-minus-normalized-negative-r1"


class PreferenceEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    description: str = ""
    provenance: str = Field(min_length=1)
    catalogue_revision: str = Field(min_length=1)
    embedding_revision: str = Field(min_length=1)
    order_checksum: str = Field(min_length=1)
    liked: tuple[str, ...] = Field(min_length=8)
    disliked: tuple[str, ...] = ()
    benchmark: bool = False

    @model_validator(mode="after")
    def validate_ids(self):
        seeds = self.liked + self.disliked
        if any(not i.strip() for i in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError(
                "liked and disliked IDs must be nonempty, unique and disjoint"
            )
        if self.benchmark and (len(self.liked) != 8 or len(self.disliked) != 4):
            raise ValueError("benchmark profiles require eight likes and four dislikes")
        return self

    @property
    def checksum(self) -> str:
        return config_checksum(
            {
                **self.model_dump(),
                "liked": sorted(self.liked),
                "disliked": sorted(self.disliked),
            }
        )


@dataclass(frozen=True, slots=True)
class PreferenceVectors:
    image: NDArray[np.float32]
    text: NDArray[np.float32]
    seed_ids: frozenset[str]
    revision: str


def order_checksum(ids: tuple[str, ...]) -> str:
    return config_checksum({"canonical_ids": ids})


def _unit(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("degenerate preference vector")
    return vector / norm


def build_preferences(
    evidence: PreferenceEvidence, matrices: ProductMatrices, *, catalogue_revision: str
) -> PreferenceVectors:
    if (
        evidence.catalogue_revision != catalogue_revision
        or evidence.embedding_revision != matrices.generation_signature
        or evidence.order_checksum != order_checksum(matrices.canonical_ids)
    ):
        raise ValueError(
            "preference evidence belongs to another catalogue, order or embedding revision"
        )
    index = {item: n for n, item in enumerate(matrices.canonical_ids)}
    seeds = frozenset(evidence.liked + evidence.disliked)
    if not seeds.issubset(index):
        raise ValueError("preference seed missing from admitted product matrices")
    likes = [index[i] for i in sorted(evidence.liked)]
    dislikes = [index[i] for i in sorted(evidence.disliked)]

    def profile(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
        positive = _unit(matrix[likes].mean(axis=0, dtype=np.float64))
        if dislikes:
            positive = _unit(
                positive - _unit(matrix[dislikes].mean(axis=0, dtype=np.float64))
            )
        result = positive.astype(np.float32)
        result.setflags(write=False)
        return result

    return PreferenceVectors(
        profile(matrices.image),
        profile(matrices.text),
        seeds,
        config_checksum({"formula": FORMULA, "evidence": evidence.checksum}),
    )
