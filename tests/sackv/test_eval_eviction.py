"""Tests for offline/eval_eviction.py simulation core."""
from offline.eval_eviction import (
    get_chunk_features_at_step,
    reconstruct_truncated_input_ids,
)
from offline.schemas import ChunkTraceSummary, ChunkedExample, OfflineChunkRecord


def _make_chunked_example(
    input_ids: list[int],
    context_offset: int,
    total_context: int,
    chunks: list[dict],
) -> ChunkedExample:
    offline_chunks = [
        OfflineChunkRecord(
            chunk_id=c["chunk_id"],
            doc_id="doc0",
            text="text",
            retrieval_score=0.5,
            context_relative_start=c["start"],
            context_relative_end=c["end"],
            prompt_relative_start=context_offset + c["start"],
            prompt_relative_end=context_offset + c["end"],
            token_end_real=c["end"],
            token_end_block_aligned=c["end"],
        )
        for c in chunks
    ]
    return ChunkedExample(
        example_id="test-0",
        dataset="test",
        source_split="test",
        source_file=None,
        strategy="fixed",
        prompt="",
        input_ids=input_ids,
        context_token_offset=context_offset,
        total_context_tokens=total_context,
        runtime_chunk_map={},
        offline_chunks=offline_chunks,
    )


# ── reconstruct_truncated_input_ids ──────────────────────────────────────────

def test_reconstruct_removes_evicted_spans():
    # input_ids: [prefix=0,1] [context=2,3,4,5,6,7] [suffix=8,9]
    # chunk 0: context[0:3] = tokens [2,3,4]
    # chunk 1: context[3:6] = tokens [5,6,7]
    input_ids = list(range(10))
    chunked = _make_chunked_example(
        input_ids=input_ids,
        context_offset=2,
        total_context=6,
        chunks=[{"chunk_id": 0, "start": 0, "end": 3}, {"chunk_id": 1, "start": 3, "end": 6}],
    )
    truncated = reconstruct_truncated_input_ids(chunked, evicted_chunk_ids=[1])
    # prefix [0,1] + chunk0 [2,3,4] + suffix [8,9]
    assert truncated == [0, 1, 2, 3, 4, 8, 9]


def test_reconstruct_no_eviction_returns_original():
    input_ids = list(range(10))
    chunked = _make_chunked_example(
        input_ids=input_ids,
        context_offset=2,
        total_context=6,
        chunks=[{"chunk_id": 0, "start": 0, "end": 3}, {"chunk_id": 1, "start": 3, "end": 6}],
    )
    truncated = reconstruct_truncated_input_ids(chunked, evicted_chunk_ids=[])
    assert truncated == list(range(10))


def test_reconstruct_all_evicted_returns_prefix_and_suffix():
    input_ids = list(range(10))
    chunked = _make_chunked_example(
        input_ids=input_ids,
        context_offset=2,
        total_context=6,
        chunks=[{"chunk_id": 0, "start": 0, "end": 3}, {"chunk_id": 1, "start": 3, "end": 6}],
    )
    truncated = reconstruct_truncated_input_ids(chunked, evicted_chunk_ids=[0, 1])
    # prefix [0,1] + suffix [8,9]
    assert truncated == [0, 1, 8, 9]


def test_reconstruct_preserves_chunk_order():
    # Evict middle chunk, keep first and last
    input_ids = list(range(12))
    chunked = _make_chunked_example(
        input_ids=input_ids,
        context_offset=1,
        total_context=9,
        chunks=[
            {"chunk_id": 0, "start": 0, "end": 3},
            {"chunk_id": 1, "start": 3, "end": 6},
            {"chunk_id": 2, "start": 6, "end": 9},
        ],
    )
    truncated = reconstruct_truncated_input_ids(chunked, evicted_chunk_ids=[1])
    # prefix [0] + chunk0 [1,2,3] + chunk2 [7,8,9] + suffix [10,11]
    assert truncated == [0, 1, 2, 3, 7, 8, 9, 10, 11]


# ── get_chunk_features_at_step ────────────────────────────────────────────────

def _make_summary(n_steps: int = 10) -> ChunkTraceSummary:
    return ChunkTraceSummary(
        chunk_id=0,
        retrieval_score=0.9,
        mean_attention_over_steps=0.5,
        recent_attention_final=0.9,
        decode_recency_final=n_steps,
        generation_steps_observed=n_steps,
        recent_attention_curve=[0.1 * i for i in range(n_steps)],
        decode_recency_curve=list(range(n_steps)),
    )


def test_get_features_at_step_reads_correct_index():
    summary = _make_summary(10)
    feats = get_chunk_features_at_step(summary, step=4)
    assert feats["recent_attention"] == 0.1 * 4
    assert feats["decode_recency"] == 4


def test_get_features_at_step_clamps_to_last():
    summary = _make_summary(5)
    feats = get_chunk_features_at_step(summary, step=99)
    assert feats["recent_attention"] == 0.1 * 4
    assert feats["decode_recency"] == 4


def test_get_features_at_step_zero():
    summary = _make_summary(10)
    feats = get_chunk_features_at_step(summary, step=0)
    assert feats["recent_attention"] == 0.0
    assert feats["decode_recency"] == 0


def test_get_features_empty_curves_returns_zeros():
    summary = ChunkTraceSummary(
        chunk_id=0,
        retrieval_score=0.5,
        mean_attention_over_steps=0.0,
        recent_attention_final=0.0,
        decode_recency_final=0,
        generation_steps_observed=0,
        recent_attention_curve=[],
        decode_recency_curve=[],
    )
    feats = get_chunk_features_at_step(summary, step=5)
    assert feats["recent_attention"] == 0.0
    assert feats["decode_recency"] == 0
