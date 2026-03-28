from typing import List
import pytest


def test_chunk_meta_can_be_instantiated():
    from vllm.v1.core.kv_cache_utils import ChunkMeta

    meta = ChunkMeta(
        chunk_id=1,
        token_start=0,
        token_end=16,
        token_end_real=12,
        doc_id="wiki_42",
        retrieval_score=0.85,
        recent_attention=0.0,
        decode_recency=0,
        chunk_length=12,
        position_in_ctx=0.0,
        blocks=[0, 1],
    )
    assert meta.chunk_id == 1
    assert meta.token_start == 0
    assert meta.token_end == 16
    assert meta.token_end_real == 12
    assert meta.doc_id == "wiki_42"
    assert meta.retrieval_score == 0.85
    assert meta.recent_attention == 0.0
    assert meta.decode_recency == 0
    assert meta.chunk_length == 12
    assert meta.position_in_ctx == 0.0
    assert meta.blocks == [0, 1]


def test_chunk_map_is_dict_of_chunk_meta():
    from vllm.v1.core.kv_cache_utils import ChunkMeta, ChunkMap

    meta = ChunkMeta(
        chunk_id=1, token_start=0, token_end=16, token_end_real=12,
        doc_id="doc", retrieval_score=0.5, recent_attention=0.0,
        decode_recency=0, chunk_length=12, position_in_ctx=0.0, blocks=[],
    )
    chunk_map: ChunkMap = {1: meta}
    assert chunk_map[1].chunk_id == 1


def test_chunk_meta_fields_are_mutable():
    from vllm.v1.core.kv_cache_utils import ChunkMeta

    meta = ChunkMeta(
        chunk_id=1, token_start=0, token_end=16, token_end_real=12,
        doc_id="doc", retrieval_score=0.5, recent_attention=0.0,
        decode_recency=0, chunk_length=12, position_in_ctx=0.0, blocks=[],
    )
    # P2 updates these fields in-place every decode step
    meta.recent_attention = 0.31
    meta.decode_recency = 5
    assert meta.recent_attention == 0.31
    assert meta.decode_recency == 5


def test_kv_cache_block_has_chunk_id_defaulting_to_none():
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    block = KVCacheBlock(block_id=0)
    assert hasattr(block, "chunk_id")
    assert block.chunk_id is None


def test_kv_cache_block_chunk_id_can_be_assigned():
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    block = KVCacheBlock(block_id=0)
    block.chunk_id = 3
    assert block.chunk_id == 3
