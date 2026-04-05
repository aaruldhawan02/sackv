"""Shared SACKV feature contract used by offline training and runtime scoring.

The feature order defined here is canonical and must stay identical across:
1. offline supervision generation and training
2. runtime MLP scoring during live vLLM serving

This module intentionally depends only on primitive feature fields so the same
builder can accept both runtime request objects and offline artifact rows.
"""

from __future__ import annotations

from typing import Final, Protocol, Sequence

FEATURE_VERSION: Final[str] = "sackv-features/v2"
UTILITY_FORMULA_VERSION: Final[str] = "sackv-utility/v1"
FEATURE_NAMES: Final[tuple[str, ...]] = (
    "retrieval_score",
    "recent_attention",
    "decode_recency_norm",
    "chunk_length_norm",
    "position_in_ctx",
    "intra_chunk_diversity",
    "inter_chunk_diversity",
)
DECODE_RECENCY_DENOM: Final[float] = 512.0
CHUNK_LENGTH_DENOM: Final[float] = 512.0
UTILITY_COEFFICIENT_NAMES: Final[tuple[str, ...]] = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "eta",
    "theta",
)


class FeatureSource(Protocol):
    """Minimal attribute contract required by the shared feature builder."""

    retrieval_score: float
    recent_attention: float
    decode_recency: int
    chunk_length: int
    position_in_ctx: float
    intra_chunk_diversity: float
    inter_chunk_diversity: float


class UtilityConfigLike(Protocol):
    alpha: float
    beta: float
    gamma: float
    delta: float
    eta: float
    theta: float


def build_feature_vector(
    source: FeatureSource,
) -> tuple[float, float, float, float, float, float, float]:
    """Build the canonical 7-element SACKV feature vector.

    Feature order is fixed:
    [retrieval_score, recent_attention, decode_recency_norm,
     chunk_length_norm, position_in_ctx,
     intra_chunk_diversity, inter_chunk_diversity]

    Notes:
    - `decode_recency_norm` is clamped to 1.0 to preserve existing runtime
      behavior.
    - `chunk_length_norm` intentionally preserves the current
      `chunk_length / 512.0` behavior used by runtime scoring.
    - `intra_chunk_diversity` and `inter_chunk_diversity` are both in [0, 1]
      and computed at chunk time by the SemanticChunker.
    """
    return (
        float(source.retrieval_score),
        float(source.recent_attention),
        min(float(source.decode_recency) / DECODE_RECENCY_DENOM, 1.0),
        float(source.chunk_length) / CHUNK_LENGTH_DENOM,
        float(source.position_in_ctx),
        float(source.intra_chunk_diversity),
        float(source.inter_chunk_diversity),
    )


def compute_utility_score(
    source: FeatureSource,
    config: UtilityConfigLike,
) -> float:
    """Compute the parameterized utility score from the canonical feature source."""
    return compute_utility_score_from_vector(build_feature_vector(source), config)


def compute_utility_score_from_vector(
    features: Sequence[float],
    config: UtilityConfigLike,
) -> float:
    """Compute the parameterized utility score from the canonical feature vector."""
    (
        retrieval_score,
        recent_attention,
        decode_recency_norm,
        chunk_length_norm,
        _position_in_ctx,
        intra_chunk_diversity,
        inter_chunk_diversity,
    ) = [float(value) for value in features]
    return (
        float(config.alpha) * retrieval_score
        + float(config.beta) * recent_attention
        + float(config.gamma) * (1.0 - decode_recency_norm)
        - float(config.delta) * chunk_length_norm
        + float(config.eta) * intra_chunk_diversity
        + float(config.theta) * inter_chunk_diversity
    )
