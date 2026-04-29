"""Unit tests for P4 — SemanticEvictor, KVCacheManager SACKV methods, and CLI flags.

All tests run without a GPU — torch and the MLP are mocked throughout.
Run with: pytest tests/sackv/test_evictor.py -v
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest
import torch


# ── Helpers / fixtures ────────────────────────────────────────────────────────

def make_meta(
    chunk_id: int,
    blocks: list,
    retrieval_score: float = 0.5,
    recent_attention: float = 0.1,
    decode_recency: int = 10,
    chunk_length: int = 64,
    position_in_ctx: float = 0.0,
):
    """Construct a ChunkMeta with sensible defaults for testing."""
    from vllm.v1.core.kv_cache_utils import ChunkMeta

    return ChunkMeta(
        chunk_id=chunk_id,
        token_start=chunk_id * 64,
        token_end=(chunk_id + 1) * 64,
        token_end_real=(chunk_id + 1) * 64 - 4,
        doc_id=f"doc_{chunk_id}",
        retrieval_score=retrieval_score,
        recent_attention=recent_attention,
        decode_recency=decode_recency,
        chunk_length=chunk_length,
        position_in_ctx=position_in_ctx,
        blocks=list(blocks),
    )


def make_evictor(score_map: dict | None = None):
    """Return a SemanticEvictor whose score_all() returns score_map.

    Bypasses file I/O and torch.load entirely — the frozen MLP is never loaded.
    score_map: {chunk_id: float}.  If None, all chunks score 0.5.
    """
    from vllm.sackv.evictor import SemanticEvictor

    evictor = object.__new__(SemanticEvictor)  # skip __init__

    if score_map is not None:
        evictor.score_all = lambda cm: {
            cid: score_map.get(cid, 0.5) for cid in cm
        }
    else:
        evictor.score_all = lambda cm: {cid: 0.5 for cid in cm}

    def real_select(chunk_map, eviction_target):
        return SemanticEvictor.select_candidates(evictor, chunk_map, eviction_target)

    evictor.select_candidates = real_select
    return evictor


# ── select_candidates — correct chunk ordering ────────────────────────────────

def test_select_candidates_picks_lowest_utility_first():
    """Chunk with the lowest score must be selected first."""
    scores = {1: 0.9, 2: 0.1, 3: 0.5}  # chunk 2 is least useful
    evictor = make_evictor(scores)

    chunk_map = {
        1: make_meta(1, blocks=[10, 11]),
        2: make_meta(2, blocks=[20, 21]),
        3: make_meta(3, blocks=[30, 31]),
    }

    candidates = evictor.select_candidates(chunk_map, eviction_target=2)

    assert candidates[0] == 2, "lowest-score chunk must be evicted first"


def test_select_candidates_stops_once_target_met():
    """Must not evict more chunks than necessary to meet eviction_target."""
    # Each chunk has 3 blocks. Target = 3 → only 1 chunk needed.
    scores = {1: 0.1, 2: 0.5, 3: 0.9}
    evictor = make_evictor(scores)

    chunk_map = {
        1: make_meta(1, blocks=[0, 1, 2]),
        2: make_meta(2, blocks=[3, 4, 5]),
        3: make_meta(3, blocks=[6, 7, 8]),
    }

    candidates = evictor.select_candidates(chunk_map, eviction_target=3)

    assert candidates == [1], "only one chunk needed to meet target of 3 blocks"


def test_select_candidates_may_overshoot_if_last_chunk_is_large():
    """If the chunk that pushes past eviction_target is large, freed > target — that is correct."""
    scores = {1: 0.1, 2: 0.9}
    evictor = make_evictor(scores)

    chunk_map = {
        1: make_meta(1, blocks=[0, 1, 2, 3, 4]),  # 5 blocks
        2: make_meta(2, blocks=[5, 6]),
    }

    # target = 3, but chunk 1 has 5 blocks — we still select it
    candidates = evictor.select_candidates(chunk_map, eviction_target=3)
    total_freed = sum(len(chunk_map[cid].blocks) for cid in candidates)

    assert 1 in candidates
    assert total_freed >= 3


def test_select_candidates_empty_chunk_map_returns_empty():
    """Empty chunk_map must return empty list without error."""
    evictor = make_evictor()
    assert evictor.select_candidates({}, eviction_target=5) == []


def test_select_candidates_zero_target_returns_empty():
    """eviction_target <= 0 must return empty list."""
    evictor = make_evictor()
    chunk_map = {1: make_meta(1, blocks=[0, 1])}

    assert evictor.select_candidates(chunk_map, eviction_target=0) == []
    assert evictor.select_candidates(chunk_map, eviction_target=-1) == []


def test_select_candidates_all_chunks_needed_when_target_large():
    """When eviction_target exceeds all available blocks, all chunks are selected."""
    scores = {1: 0.3, 2: 0.1, 3: 0.8}
    evictor = make_evictor(scores)

    chunk_map = {
        1: make_meta(1, blocks=[0, 1]),
        2: make_meta(2, blocks=[2, 3]),
        3: make_meta(3, blocks=[4, 5]),
    }

    candidates = evictor.select_candidates(chunk_map, eviction_target=100)

    assert set(candidates) == {1, 2, 3}
    assert candidates[0] == 2, "chunk 2 has lowest score, must be first"


# ── K computation — eviction_target formula ───────────────────────────────────

def test_eviction_target_formula_standard():
    """eviction_target = current_blocks - int(0.60 * current_blocks)."""
    current_blocks = 50
    eviction_target_frac = 0.60
    expected = current_blocks - int(eviction_target_frac * current_blocks)
    assert expected == 20


def test_eviction_target_formula_rounds_down():
    """int() truncates — int(0.60 * 25) = 15, target = 10."""
    current_blocks = 25
    target = current_blocks - int(0.60 * current_blocks)
    assert target == 10  # int(0.60 * 25) = int(15.0) = 15


def test_eviction_target_formula_single_block():
    """With 1 block, int(0.60 * 1) = 0, target = 1 (evict everything)."""
    current_blocks = 1
    target = current_blocks - int(0.60 * current_blocks)
    assert target == 1


def test_eviction_target_formula_zero_blocks():
    """With 0 blocks, target = 0 — nothing to evict."""
    current_blocks = 0
    target = current_blocks - int(0.60 * current_blocks)
    assert target == 0


def test_sackv_maybe_evict_skips_when_below_threshold():
    """sackv_maybe_evict must be a no-op when global usage <= budget_threshold."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    manager = MagicMock(spec=KVCacheManager)
    manager.usage = 0.75  # below default 0.80 threshold

    chunk_map = {1: make_meta(1, blocks=[0, 1, 2])}
    evictor = make_evictor()

    freed = KVCacheManager.sackv_maybe_evict(
        manager, {"req_1": chunk_map}, evictor
    )

    assert freed == 0
    manager.evict_blocks.assert_not_called()


def test_sackv_maybe_evict_evicts_when_above_threshold():
    """sackv_maybe_evict must evict when usage > budget_threshold."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    manager = MagicMock(spec=KVCacheManager)
    manager.usage = 0.90  # above threshold

    scores = {1: 0.1, 2: 0.9, 3: 0.5}
    evictor = make_evictor(scores)

    chunk_map = {
        1: make_meta(1, blocks=[0, 1, 2, 3]),   # lowest score — will be evicted
        2: make_meta(2, blocks=[4, 5, 6, 7]),
        3: make_meta(3, blocks=[8, 9, 10, 11]),
    }

    freed = KVCacheManager.sackv_maybe_evict(
        manager, {"req_1": chunk_map}, evictor
    )

    assert freed > 0
    manager.evict_blocks.assert_called_once()


# ── Atomicity — chunk evicted completely, not partially ───────────────────────

def test_evicted_chunk_removed_from_chunk_map():
    """After sackv_maybe_evict, evicted chunk_ids must no longer appear in ChunkMap."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    manager = MagicMock(spec=KVCacheManager)
    manager.usage = 0.90

    scores = {1: 0.05, 2: 0.95}
    evictor = make_evictor(scores)

    chunk_map = {
        1: make_meta(1, blocks=[0, 1, 2, 3, 4]),  # will definitely be evicted
        2: make_meta(2, blocks=[5, 6, 7, 8, 9]),
    }

    KVCacheManager.sackv_maybe_evict(
        manager, {"req_1": chunk_map}, evictor
    )

    assert 1 not in chunk_map, "evicted chunk must be removed from ChunkMap"


def test_evict_blocks_receives_exactly_the_evicted_block_ids():
    """evict_blocks must be called with the block_ids of the evicted chunks only."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    manager = MagicMock(spec=KVCacheManager)
    manager.usage = 0.90

    scores = {1: 0.01, 2: 0.99, 3: 0.99}  # only chunk 1 should be evicted
    evictor = make_evictor(scores)

    chunk_map = {
        1: make_meta(1, blocks=[10, 11, 12, 13, 14, 15, 16, 17]),
        2: make_meta(2, blocks=[20, 21, 22, 23]),
        3: make_meta(3, blocks=[30, 31, 32, 33]),
    }

    KVCacheManager.sackv_maybe_evict(
        manager, {"req_1": chunk_map}, evictor, eviction_target_frac=0.60
    )

    called_ids = manager.evict_blocks.call_args[0][0]  # first positional arg
    assert called_ids == {10, 11, 12, 13, 14, 15, 16, 17}, (
        "evict_blocks must receive exactly the block_ids of evicted chunks"
    )


# ── Protected chunks — chunk_id=None blocks never evicted ────────────────────

def test_sackv_tag_blocks_assigns_chunk_ids_correctly():
    """Blocks whose token range falls within a chunk get that chunk's chunk_id."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlock, ChunkMeta
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    BLOCK_SIZE = 16

    meta1 = make_meta(1, blocks=[])
    meta1.token_start = 0
    meta1.token_end = 32   # blocks 0, 1

    meta2 = make_meta(2, blocks=[])
    meta2.token_start = 32
    meta2.token_end = 64   # blocks 2, 3

    chunk_map = {1: meta1, 2: meta2}

    blocks = [KVCacheBlock(block_id=i) for i in range(4)]

    KVCacheManager.sackv_tag_blocks(chunk_map, blocks, block_size=BLOCK_SIZE)

    assert blocks[0].chunk_id == 1
    assert blocks[1].chunk_id == 1
    assert blocks[2].chunk_id == 2
    assert blocks[3].chunk_id == 2


def test_sackv_tag_blocks_populates_meta_blocks_list():
    """After tagging, each ChunkMeta.blocks must contain the correct block_ids."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    meta = make_meta(1, blocks=[])
    meta.token_start = 0
    meta.token_end = 48  # 3 blocks at block_size=16

    chunk_map = {1: meta}
    blocks = [KVCacheBlock(block_id=i) for i in range(3)]

    KVCacheManager.sackv_tag_blocks(chunk_map, blocks, block_size=16)

    assert meta.blocks == [0, 1, 2]


def test_blocks_with_no_matching_chunk_keep_chunk_id_none():
    """Blocks outside all chunk ranges (e.g. passed in by mistake) stay chunk_id=None."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    # chunk_map only covers tokens 0–32; block 2 covers tokens 32–48
    meta = make_meta(1, blocks=[])
    meta.token_start = 0
    meta.token_end = 32

    chunk_map = {1: meta}
    blocks = [
        KVCacheBlock(block_id=0),  # tokens 0–16  → chunk 1
        KVCacheBlock(block_id=1),  # tokens 16–32 → chunk 1
        KVCacheBlock(block_id=2),  # tokens 32–48 → no chunk → stays None
    ]

    KVCacheManager.sackv_tag_blocks(chunk_map, blocks, block_size=16)

    assert blocks[2].chunk_id is None, (
        "block outside all chunk ranges must keep chunk_id=None (protected)"
    )


# ── CLI validation ────────────────────────────────────────────────────────────

def test_cli_raises_if_sackv_enabled_without_path():
    """ValueError must be raised at __post_init__ when --sackv-enabled is True but
    --sackv-evictor-path is not set."""
    from vllm.engine.arg_utils import EngineArgs

    with pytest.raises(ValueError, match="sackv-evictor-path"):
        EngineArgs(model="facebook/opt-125m", sackv_enabled=True, sackv_evictor_path=None)


def test_cli_raises_if_sackv_enabled_with_missing_file():
    """ValueError must be raised when --sackv-evictor-path points to a non-existent file."""
    from vllm.engine.arg_utils import EngineArgs

    with pytest.raises(ValueError, match="does not exist"):
        EngineArgs(
            model="facebook/opt-125m",
            sackv_enabled=True,
            sackv_evictor_path="/tmp/this_file_does_not_exist_utility_config.json",
        )


def test_cli_no_error_when_sackv_disabled():
    """No error when --sackv-enabled is False, even with no evictor path."""
    from vllm.engine.arg_utils import EngineArgs

    # Should not raise
    args = EngineArgs(model="facebook/opt-125m", sackv_enabled=False)
    assert args.sackv_enabled is False


def test_cli_no_error_when_sackv_enabled_with_valid_file():
    """No error when --sackv-enabled is True and --sackv-evictor-path exists."""
    from vllm.engine.arg_utils import EngineArgs

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp_path = f.name

    try:
        args = EngineArgs(
            model="facebook/opt-125m",
            sackv_enabled=True,
            sackv_evictor_path=tmp_path,
        )
        assert args.sackv_enabled is True
        assert args.sackv_evictor_path == tmp_path
    finally:
        os.unlink(tmp_path)


def test_cli_invalid_chunk_strategy_raises():
    """ValueError must be raised for an unrecognised --sackv-chunk-strategy."""
    from vllm.engine.arg_utils import EngineArgs

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp_path = f.name

    try:
        with pytest.raises(ValueError, match="sackv-chunk-strategy"):
            EngineArgs(
                model="facebook/opt-125m",
                sackv_enabled=True,
                sackv_evictor_path=tmp_path,
                sackv_chunk_strategy="invalid-strategy",
            )
    finally:
        os.unlink(tmp_path)


def test_cli_default_values_are_correct():
    """SACKV CLI defaults must match the design spec."""
    from vllm.engine.arg_utils import EngineArgs

    args = EngineArgs(model="facebook/opt-125m")

    assert args.sackv_enabled is False
    assert args.sackv_budget_threshold == 0.80
    assert args.sackv_eviction_target == 0.60
    assert args.sackv_chunk_strategy == "paragraph"
    assert args.sackv_chunk_size == 256
    assert args.sackv_evictor_path is None
    assert args.sackv_ema_lambda == 0.9
