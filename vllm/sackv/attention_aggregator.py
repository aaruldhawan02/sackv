"""SACKV AttentionAggregator — P2 component.

Updates recent_attention (EMA) and decode_recency for every ChunkMeta in a
ChunkMap after each decode step. Must run before sackv_maybe_evict within
each decode step.

Decode loop order (strictly enforced):
    1. Attention forward pass
    2. AttentionAggregator.update(attn_weights, chunk_map)   <- this module
    3. KVCacheManager.sackv_maybe_evict(...)                 <- P4
"""
from __future__ import annotations

import torch

from vllm.v1.core.kv_cache_utils import ChunkMap


class AttentionAggregator:
    """Updates chunk attention statistics in-place after each decode step.

    Args:
        ema_lambda: EMA decay factor. Matches --sackv-ema-lambda (default 0.9).
                    Higher = more weight on history; 0.0 = always replace.
    """

    def __init__(self, ema_lambda: float = 0.9) -> None:
        self.ema_lambda = ema_lambda
        self._step: int = 0

    def update(self, attn_weights: torch.Tensor, chunk_map: ChunkMap) -> None:
        """Update recent_attention and decode_recency for all active chunks.

        Args:
            attn_weights: Float tensor of shape (..., context_len).
                          The last dimension is the key/token dimension.
                          Sliced along the last axis using
                          [token_start : token_end_real] per chunk.
            chunk_map: Active ChunkMap for one request. Mutated in-place.
                       Chunks evicted by P4 in the previous step are absent
                       from the map — they are naturally skipped.
        """
        self._step += 1
        alpha = self.ema_lambda

        for meta in chunk_map.values():
            # Use token_end_real, not token_end — token_end is block-padded.
            attn_slice = attn_weights[..., meta.token_start : meta.token_end_real]
            new_attn = float(attn_slice.mean())
            meta.recent_attention = alpha * meta.recent_attention + (1.0 - alpha) * new_attn
            meta.decode_recency = self._step
