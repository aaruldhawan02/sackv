"""Tests for AttentionAggregator (P2).

All tests run on CPU — no GPU required.
"""
import math

import torch
import pytest

from vllm.sackv.attention_aggregator import AttentionAggregator
from vllm.v1.core.kv_cache_utils import ChunkMeta


def _meta(chunk_id=1, token_start=0, token_end_real=8, token_end=16, recent_attention=0.0):
    return ChunkMeta(
        chunk_id=chunk_id,
        token_start=token_start,
        token_end=token_end,
        token_end_real=token_end_real,
        doc_id=f"doc{chunk_id}",
        retrieval_score=0.5,
        recent_attention=recent_attention,
        decode_recency=0,
        chunk_length=token_end_real - token_start,
        position_in_ctx=0.0,
        blocks=[0, 1],
    )


# ── EMA update ───────────────────────────────────────────────────────────────

class TestEMA:
    def test_first_step_from_zero(self):
        agg = AttentionAggregator(ema_lambda=0.9)
        meta = _meta(token_start=0, token_end_real=4)
        attn = torch.ones(1, 16)
        agg.update(attn, {1: meta})
        # 0.9*0.0 + 0.1*1.0 = 0.1
        assert math.isclose(meta.recent_attention, 0.1, rel_tol=1e-5)

    def test_second_step_accumulates(self):
        agg = AttentionAggregator(ema_lambda=0.9)
        meta = _meta(token_start=0, token_end_real=4)
        attn = torch.ones(1, 16)
        agg.update(attn, {1: meta})  # → 0.1
        agg.update(attn, {1: meta})  # → 0.9*0.1 + 0.1*1.0 = 0.19
        assert math.isclose(meta.recent_attention, 0.19, rel_tol=1e-5)

    def test_lambda_zero_always_replaces(self):
        agg = AttentionAggregator(ema_lambda=0.0)
        meta = _meta(token_start=0, token_end_real=4)
        attn = torch.full((1, 16), 0.5)
        agg.update(attn, {1: meta})
        assert math.isclose(meta.recent_attention, 0.5, rel_tol=1e-5)
        agg.update(torch.full((1, 16), 0.8), {1: meta})
        assert math.isclose(meta.recent_attention, 0.8, rel_tol=1e-5)

    def test_lambda_one_never_updates(self):
        agg = AttentionAggregator(ema_lambda=1.0)
        meta = _meta(token_start=0, token_end_real=4, recent_attention=0.0)
        agg.update(torch.ones(1, 16), {1: meta})
        assert math.isclose(meta.recent_attention, 0.0, rel_tol=1e-5)


# ── Attention slicing ─────────────────────────────────────────────────────────

class TestSlicing:
    def test_uses_token_end_real_not_token_end(self):
        # token_end_real=4, token_end=16 — only first 4 tokens are hot
        agg = AttentionAggregator(ema_lambda=0.0)
        meta = _meta(token_start=0, token_end_real=4, token_end=16)
        attn = torch.zeros(1, 32)
        attn[..., :4] = 1.0
        agg.update(attn, {1: meta})
        # mean([0:4]) = 1.0; mean([0:16]) would be 0.25
        assert math.isclose(meta.recent_attention, 1.0, rel_tol=1e-5)

    def test_respects_token_start_offset(self):
        agg = AttentionAggregator(ema_lambda=0.0)
        meta = _meta(token_start=8, token_end_real=12, token_end=16)
        attn = torch.zeros(1, 32)
        attn[..., 8:12] = 1.0
        agg.update(attn, {1: meta})
        assert math.isclose(meta.recent_attention, 1.0, rel_tol=1e-5)

    def test_multidim_heads_query_seq(self):
        # Shape: (num_heads=4, query_len=1, seq_len=16)
        agg = AttentionAggregator(ema_lambda=0.0)
        meta = _meta(token_start=0, token_end_real=4)
        attn = torch.zeros(4, 1, 16)
        attn[..., :4] = 1.0
        agg.update(attn, {1: meta})
        assert math.isclose(meta.recent_attention, 1.0, rel_tol=1e-5)

    def test_two_chunks_get_independent_slices(self):
        agg = AttentionAggregator(ema_lambda=0.0)
        meta1 = _meta(chunk_id=1, token_start=0, token_end_real=4)
        meta2 = _meta(chunk_id=2, token_start=4, token_end_real=8)
        attn = torch.zeros(1, 16)
        attn[..., :4] = 1.0
        attn[..., 4:8] = 0.5
        agg.update(attn, {1: meta1, 2: meta2})
        assert math.isclose(meta1.recent_attention, 1.0, rel_tol=1e-5)
        assert math.isclose(meta2.recent_attention, 0.5, rel_tol=1e-5)


# ── decode_recency ────────────────────────────────────────────────────────────

class TestDecodeRecency:
    def test_recency_set_on_first_step(self):
        agg = AttentionAggregator()
        meta = _meta()
        agg.update(torch.ones(1, 16), {1: meta})
        assert meta.decode_recency == 1

    def test_recency_increments_each_step(self):
        agg = AttentionAggregator()
        meta = _meta()
        attn = torch.ones(1, 16)
        for expected_step in range(1, 5):
            agg.update(attn, {1: meta})
            assert meta.decode_recency == expected_step

    def test_all_chunks_get_same_step(self):
        agg = AttentionAggregator()
        meta1 = _meta(chunk_id=1, token_start=0, token_end_real=4)
        meta2 = _meta(chunk_id=2, token_start=4, token_end_real=8)
        agg.update(torch.ones(1, 16), {1: meta1, 2: meta2})
        assert meta1.decode_recency == meta2.decode_recency == 1


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_chunk_map_no_crash(self):
        agg = AttentionAggregator()
        agg.update(torch.ones(1, 16), {})

    def test_step_increments_even_on_empty_map(self):
        agg = AttentionAggregator()
        agg.update(torch.ones(1, 16), {})
        meta = _meta()
        agg.update(torch.ones(1, 16), {1: meta})
        assert meta.decode_recency == 2

    def test_evicted_chunk_not_updated(self):
        # Simulate P4 removing a chunk from the map between steps
        agg = AttentionAggregator()
        meta = _meta()
        chunk_map = {1: meta}
        attn = torch.ones(1, 16)
        agg.update(attn, chunk_map)
        recency_after_step1 = meta.decode_recency
        attn_after_step1 = meta.recent_attention
        del chunk_map[1]  # P4 evicts
        agg.update(attn, chunk_map)
        assert meta.decode_recency == recency_after_step1
        assert meta.recent_attention == attn_after_step1
