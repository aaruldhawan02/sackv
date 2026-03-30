"""SACKV SemanticEvictor — loads frozen MLP and scores chunks for eviction.

Loaded once at vLLM server startup via --sackv-evictor-path.
Called each decode step by KVCacheManager.sackv_maybe_evict() after P2's
AttentionAggregator has updated recent_attention and decode_recency on every
ChunkMeta in the request's ChunkMap.

Execution order within each decode step (strictly enforced in decode loop):
    1. Attention forward pass
    2. AttentionAggregator.update()  [P2 — updates recent_attention, decode_recency]
    3. KVCacheManager.sackv_maybe_evict()  [P4 — reads those fields, may evict]
"""

from __future__ import annotations

import os

import torch

from vllm.sackv.mlp_model import SACKVMlpModel
from vllm.v1.core.kv_cache_utils import ChunkMap, ChunkMeta

# Normalization denominators (must match P3's offline training pipeline)
_DECODE_RECENCY_DENOM: float = 512.0
_CHUNK_LENGTH_DENOM: float = 512.0


class SemanticEvictor:
    """Scores active chunks by P(needed=1) using a frozen MLP.

    Higher score = more important to keep. Lowest-scored chunks are evicted
    first when KV cache budget is exceeded.

    Args:
        evictor_path: Absolute path to evictor.pt produced by P3's
                      offline/train_evictor.py. File is validated at init;
                      a FileNotFoundError is raised immediately if missing
                      (mirrors the --sackv-evictor-path validation in arg_utils).
    """

    def __init__(self, evictor_path: str) -> None:
        if not os.path.isfile(evictor_path):
            raise FileNotFoundError(
                f"SACKV evictor weights not found: {evictor_path!r}. "
                "Run the offline training pipeline (P3) to produce evictor.pt, "
                "or check --sackv-evictor-path."
            )
        self._model = SACKVMlpModel()
        state = torch.load(evictor_path, map_location="cpu", weights_only=True)
        self._model.load_state_dict(state)
        self._model.eval()

    # ── Internal ─────────────────────────────────────────────────────────────

    def _features(self, meta: ChunkMeta) -> torch.Tensor:
        """Build the normalized 5-element feature vector for one chunk.

        All values are in [0, 1] — must match the normalization used in P3's
        offline training (offline/train_evictor.py).
        """
        return torch.tensor(
            [
                meta.retrieval_score,                                    # [0,1] from cosine sim
                meta.recent_attention,                                   # [0,1] from EMA
                min(meta.decode_recency / _DECODE_RECENCY_DENOM, 1.0),  # clamped at 512 steps
                meta.chunk_length / _CHUNK_LENGTH_DENOM,                # normalized by 512 tokens
                meta.position_in_ctx,                                    # [0,1] from token_start
            ],
            dtype=torch.float32,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def score_all(self, chunk_map: ChunkMap) -> dict[int, float]:
        """Score every chunk in one batched forward pass.

        Args:
            chunk_map: Active chunks for one request.

        Returns:
            {chunk_id: P(needed=1)}.  Higher = more important to keep.
            Empty dict if chunk_map is empty.
        """
        if not chunk_map:
            return {}

        chunk_ids = list(chunk_map.keys())
        batch = torch.stack([self._features(chunk_map[cid]) for cid in chunk_ids])

        with torch.no_grad():
            scores = self._model(batch).squeeze(1)  # (N,)

        return {cid: float(s) for cid, s in zip(chunk_ids, scores)}

    def select_candidates(
        self, chunk_map: ChunkMap, eviction_target: int
    ) -> list[int]:
        """Return chunk_ids to evict, ordered lowest-utility first.

        Selects the fewest lowest-utility chunks whose combined block count
        meets eviction_target. The last selected chunk may push past the
        target — chunks are atomic and are never partially evicted.

        Args:
            chunk_map: Active chunks for one request.
            eviction_target: Minimum number of KV blocks to free.

        Returns:
            Ordered list of chunk_ids to evict (lowest utility first).
            Empty list if eviction_target <= 0 or chunk_map is empty.
        """
        if not chunk_map or eviction_target <= 0:
            return []

        scores = self.score_all(chunk_map)
        ranked = sorted(scores, key=lambda cid: scores[cid])  # ascending = evict first

        to_evict: list[int] = []
        freed = 0
        for cid in ranked:
            if freed >= eviction_target:
                break
            to_evict.append(cid)
            freed += len(chunk_map[cid].blocks)

        return to_evict
