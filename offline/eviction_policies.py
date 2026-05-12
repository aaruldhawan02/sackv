"""Eviction policy scorers for SACKV simulation eval.

Each policy produces a score per chunk. Lower score = evicted first.
"""

from __future__ import annotations

import random as _random
from typing import Any

from offline.schemas import ChunkTraceSummary

FEATURE_NAMES = (
    "retrieval_score",
    "recent_attention",
    "decode_recency_norm",
    "chunk_length_norm",
    "position_in_ctx",
    "intra_chunk_diversity",
    "inter_chunk_diversity",
)
_DECODE_RECENCY_DENOM = 512.0
_CHUNK_LENGTH_DENOM = 512.0


def _build_feature_vector(
    summary: ChunkTraceSummary,
    meta: dict,
    feature_subset: tuple[str, ...] = FEATURE_NAMES,
) -> list[float]:
    full = {
        "retrieval_score": float(summary.retrieval_score),
        "recent_attention": float(summary.recent_attention_final),
        "decode_recency_norm": min(float(summary.decode_recency_final) / _DECODE_RECENCY_DENOM, 1.0),
        "chunk_length_norm": float(meta.get("chunk_length", 0)) / _CHUNK_LENGTH_DENOM,
        "position_in_ctx": float(meta.get("position_in_ctx", 0.0)),
        "intra_chunk_diversity": float(meta.get("intra_chunk_diversity", 0.0)),
        "inter_chunk_diversity": float(meta.get("inter_chunk_diversity", 0.0)),
    }
    return [full[name] if name in feature_subset else 0.0 for name in FEATURE_NAMES]


def score_chunks(
    summaries: list[ChunkTraceSummary],
    chunk_metas: dict[int, dict],
    *,
    policy: str,
    utility_config: Any = None,
    logreg_data: dict | None = None,
    seed: int | None = None,
    feature_subset: tuple[str, ...] = FEATURE_NAMES,
) -> dict[int, float]:
    """Score all chunks under the given policy. Lower score = evict first.

    Args:
        summaries: Chunk trace summaries at the eviction trigger step.
        chunk_metas: {chunk_id: dict} with chunk_length, position_in_ctx, diversity fields.
        policy: One of "sackv", "logreg", "recency_only", "random", "no_eviction".
        utility_config: Required for "sackv". Must have alpha/beta/gamma/delta/eta/theta.
        logreg_data: Required for "logreg". Dict with coeff_std_list, intercept,
                     scaler_mean, scaler_std from logreg_<strategy>.json "full" section.
        seed: Optional RNG seed for "random" policy.
        feature_subset: Feature names to use; others are zeroed. Default: all 7.
    """
    if policy == "no_eviction":
        return {s.chunk_id: 1.0 for s in summaries}

    if policy == "recency_only":
        return {s.chunk_id: float(s.decode_recency_final) for s in summaries}

    if policy == "random":
        rng = _random.Random(seed)
        return {s.chunk_id: rng.random() for s in summaries}

    if policy == "sackv":
        if utility_config is None:
            raise ValueError("utility_config is required for sackv policy")
        scores: dict[int, float] = {}
        for s in summaries:
            meta = chunk_metas.get(s.chunk_id, {})
            feats = _build_feature_vector(s, meta, feature_subset)
            (
                retrieval_score,
                recent_attention,
                decode_recency_norm,
                chunk_length_norm,
                _position,
                intra_div,
                inter_div,
            ) = feats
            scores[s.chunk_id] = (
                float(utility_config.alpha) * retrieval_score
                + float(utility_config.beta) * recent_attention
                + float(utility_config.gamma) * (1.0 - decode_recency_norm)
                - float(utility_config.delta) * chunk_length_norm
                + float(utility_config.eta) * intra_div
                + float(utility_config.theta) * inter_div
            )
        return scores

    if policy == "logreg":
        if logreg_data is None:
            raise ValueError("logreg_data is required for logreg policy")
        import numpy as np
        coeff = np.array(logreg_data["coeff_std_list"], dtype=np.float64)
        intercept = float(logreg_data["intercept"])
        mean = np.array(logreg_data["scaler_mean"], dtype=np.float64)
        std = np.array(logreg_data["scaler_std"], dtype=np.float64)
        std = np.where(std == 0, 1.0, std)

        scores = {}
        for s in summaries:
            meta = chunk_metas.get(s.chunk_id, {})
            feats = np.array(_build_feature_vector(s, meta), dtype=np.float64)
            feats_std = (feats - mean) / std
            log_odds = float(np.dot(coeff, feats_std) + intercept)
            scores[s.chunk_id] = 1.0 / (1.0 + np.exp(-log_odds))
        return scores

    raise ValueError(f"Unknown policy: {policy!r}")


def select_chunks_to_evict(
    scores: dict[int, float],
    n_to_evict: int,
) -> list[int]:
    """Return chunk_ids of the n_to_evict lowest-scored chunks, sorted ascending by score."""
    if n_to_evict <= 0:
        return []
    sorted_ids = sorted(scores, key=lambda cid: scores[cid])
    return sorted_ids[:n_to_evict]
