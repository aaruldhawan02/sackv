"""SemanticChunker — segments RAG context into chunks and produces a ChunkMap.

Called once per request at ingestion time, before prefill.
System prompt and user query tokens are NOT passed in — callers strip them first.
The resulting ChunkMap is attached to the request and lives until completion.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from vllm.v1.core.kv_cache_utils import ChunkMeta, ChunkMap


class SemanticChunker:
    """Segments tokenized RAG context into chunks and produces a ChunkMap.

    Args:
        tokenizer: HuggingFace tokenizer used to decode token IDs to text
                   (needed for MiniLM embedding and paragraph splitting).
        strategy: "fixed" | "retrieval" | "paragraph"
        block_size: Must match vLLM's KV block size (default 16).
        fixed_window_size: Token window size for strategy="fixed".
        embed_model: SentenceTransformer model name for retrieval_score.
    """

    def __init__(
        self,
        tokenizer,
        strategy: str = "paragraph",
        block_size: int = 16,
        fixed_window_size: int = 256,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.block_size = block_size
        self.fixed_window_size = fixed_window_size
        self._embed_model_name = embed_model
        self._embedder: Optional[SentenceTransformer] = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self._embed_model_name)
        return self._embedder

    def chunk(
        self,
        tokens: List[int],
        query_embedding: np.ndarray,
        doc_boundaries: Optional[List[Tuple[int, int]]] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> ChunkMap:
        """Chunk the RAG context tokens and return a ChunkMap.

        Args:
            tokens: Token IDs for the RAG context portion of the prompt only.
                    System prompt and query tokens must be stripped by the caller.
            query_embedding: Precomputed unit-vector embedding of the query.
                             Used to compute retrieval_score for each chunk.
            doc_boundaries: Required for strategy="retrieval". List of
                            (token_start, token_end_real) tuples from the retriever.
            doc_ids: Required for strategy="retrieval". Document ID per passage.
        """
        if self.strategy == "fixed":
            spans = self._chunk_fixed(tokens)
        elif self.strategy == "retrieval":
            if doc_boundaries is None or doc_ids is None:
                raise ValueError(
                    "strategy='retrieval' requires doc_boundaries and doc_ids"
                )
            spans = self._chunk_retrieval(tokens, doc_boundaries, doc_ids)
        elif self.strategy == "paragraph":
            spans = self._chunk_paragraph(tokens)
        else:
            raise ValueError(
                f"Unknown strategy '{self.strategy}'. "
                "Use 'fixed', 'retrieval', or 'paragraph'."
            )

        return self._build_chunk_map(spans, tokens, query_embedding)

    # ── Private: strategy methods ────────────────────────────────────────────

    def _chunk_fixed(self, tokens: List[int]) -> List[Tuple[int, int, str]]:
        """Split tokens into fixed-size windows. Last chunk gets the remainder."""
        spans = []
        n = len(tokens)
        i = 0
        while i < n:
            end = min(i + self.fixed_window_size, n)
            spans.append((i, end, f"fixed_{len(spans)}"))
            i = end
        return spans

    def _chunk_retrieval(
        self,
        tokens: List[int],
        doc_boundaries: List[Tuple[int, int]],
        doc_ids: List[str],
    ) -> List[Tuple[int, int, str]]:
        """Use RAG retriever passage boundaries directly as chunk spans.
        Each retrieved passage becomes one chunk. Boundaries and doc_ids
        are provided by P3's offline pipeline or the online serving path.
        """
        return [
            (start, end, doc_id)
            for (start, end), doc_id in zip(doc_boundaries, doc_ids)
        ]

    def _chunk_paragraph(self, tokens: List[int]) -> List[Tuple[int, int, str]]:
        """Split on \\n\\n paragraph boundaries.

        Approach: decode full token sequence to text, split on \\n\\n, re-encode
        each paragraph to get its token count, track cumulative token offset.

        Paragraphs shorter than MIN_CHUNK_TOKENS are merged with the next one
        to avoid tiny fragments that produce noisy attention signals.

        Note: This approach approximates token offsets by re-encoding individual
        paragraphs. With real BPE tokenizers, cumulative drift is possible
        (typically ±1-2 tokens at boundaries). The final span is clamped to
        len(tokens) to prevent _build_chunk_map's assertion from firing.
        Intermediate boundaries are approximate but acceptable for chunking.
        """
        MIN_CHUNK_TOKENS = 50

        full_text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        raw_paragraphs = full_text.split("\n\n")

        spans: List[Tuple[int, int, str]] = []
        chunk_start = 0
        pending_len = 0

        for para_text in raw_paragraphs:
            if not para_text.strip():
                continue

            para_tokens = self.tokenizer.encode(para_text, add_special_tokens=False)
            para_len = len(para_tokens)
            pending_len += para_len

            if pending_len >= MIN_CHUNK_TOKENS:
                token_end_real = chunk_start + pending_len
                spans.append((chunk_start, token_end_real, f"para_{len(spans)}"))
                chunk_start = token_end_real
                pending_len = 0

        # Flush any remaining tokens (last paragraph below threshold)
        if pending_len > 0:
            token_end_real = chunk_start + pending_len
            spans.append((chunk_start, token_end_real, f"para_{len(spans)}"))

        # Clamp final span to actual token count to absorb BPE re-encoding drift
        if spans:
            last = spans[-1]
            spans[-1] = (last[0], len(tokens), last[2])

        return spans

    # ── Private: shared post-processing ─────────────────────────────────────

    def _build_chunk_map(
        self,
        spans: List[Tuple[int, int, str]],
        tokens: List[int],
        query_embedding: np.ndarray,
    ) -> ChunkMap:
        """Convert raw spans to a ChunkMap with block alignment and retrieval scores.

        For each span (token_start, token_end_real, doc_id):
        - token_end is rounded UP to the nearest block_size multiple
        - retrieval_score = cosine_sim(embed(chunk_text), query_embedding), clipped to [0, 1]
        - blocks starts empty; P4's Block Manager populates it during prefill
        """
        total_tokens = len(tokens)
        chunk_map: ChunkMap = {}

        for chunk_id, (token_start, token_end_real, doc_id) in enumerate(spans, start=1):
            assert token_end_real <= total_tokens, (
                f"span {chunk_id}: token_end_real={token_end_real} exceeds total_tokens={total_tokens}"
            )

            # Block-align: round token_end_real UP to the nearest block boundary
            token_end = math.ceil(token_end_real / self.block_size) * self.block_size

            # Embed chunk text for retrieval_score
            chunk_tokens = tokens[token_start:token_end_real]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunk_embedding = self.embedder.encode(chunk_text)

            # Cosine similarity, clipped to [0, 1] (cosine can be negative)
            denom = (
                np.linalg.norm(chunk_embedding) * np.linalg.norm(query_embedding) + 1e-8
            )
            similarity = float(np.dot(chunk_embedding, query_embedding) / denom)
            retrieval_score = max(0.0, min(1.0, similarity))

            chunk_map[chunk_id] = ChunkMeta(
                chunk_id=chunk_id,
                token_start=token_start,
                token_end=token_end,
                token_end_real=token_end_real,
                doc_id=doc_id,
                retrieval_score=retrieval_score,
                recent_attention=0.0,
                decode_recency=0,
                chunk_length=token_end_real - token_start,
                position_in_ctx=token_start / total_tokens if total_tokens > 0 else 0.0,
                blocks=[],  # P4 Block Manager fills this in during prefill
            )

        return chunk_map
