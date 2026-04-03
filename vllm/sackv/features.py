"""Shared SACKV feature contract used by offline training and runtime scoring.

The feature order defined here is canonical and must stay identical across:
1. offline supervision generation and training
2. runtime MLP scoring during live vLLM serving

This module intentionally depends only on primitive feature fields so the same
builder can accept both runtime request objects and offline artifact rows.
"""

from __future__ import annotations

from typing import Final, Protocol

FEATURE_VERSION: Final[str] = "sackv-features/v2"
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


class FeatureSource(Protocol):
    """Minimal attribute contract required by the shared feature builder."""

    retrieval_score: float
    recent_attention: float
    decode_recency: int
    chunk_length: int
    position_in_ctx: float
    intra_chunk_diversity: float
    inter_chunk_diversity: float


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

