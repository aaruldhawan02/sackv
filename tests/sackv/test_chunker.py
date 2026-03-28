"""Unit tests for SemanticChunker. All tests run without a GPU — MiniLM is mocked."""
import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_embedder():
    """SentenceTransformer mock. Returns random normalized 384-dim vectors."""
    mock = MagicMock()

    def fake_encode(texts, **kwargs):
        if isinstance(texts, str):
            vecs = np.random.default_rng(seed=42).standard_normal((1, 384))
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return (vecs / norms)[0]  # return 1D (384,) for single string
        vecs = np.random.default_rng(seed=42).standard_normal((len(texts), 384))
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / norms  # return 2D (N, 384) for list

    mock.encode.side_effect = fake_encode
    return mock


@pytest.fixture
def mock_tokenizer():
    """HF tokenizer mock. decode returns space-joined token ids as strings.
    encode re-tokenizes by splitting on whitespace."""
    mock = MagicMock()

    def fake_decode(tokens, **kwargs):
        return " ".join(str(t) for t in tokens)

    def fake_encode(text, **kwargs):
        parts = text.strip().split()
        return list(range(len(parts)))

    mock.decode.side_effect = fake_decode
    mock.encode.side_effect = fake_encode
    return mock


@pytest.fixture
def paragraph_tokenizer():
    """Tokenizer mock that inserts \n\n every 60 tokens when decoding.
    Used by Task 7 paragraph-strategy tests."""
    mock = MagicMock()

    def fake_decode(tokens, **kwargs):
        words = []
        for i, t in enumerate(tokens):
            if i > 0 and i % 60 == 0:
                words.append("\n\n")
            words.append(str(t))
        return " ".join(words)

    def fake_encode(text, **kwargs):
        clean = text.replace("\n\n", " ").replace("  ", " ").strip()
        parts = clean.split()
        return list(range(len(parts)))

    mock.decode.side_effect = fake_decode
    mock.encode.side_effect = fake_encode
    return mock


def make_query_embedding():
    """Deterministic unit-vector query embedding for tests."""
    rng = np.random.default_rng(seed=0)
    v = rng.standard_normal(384)
    return v / np.linalg.norm(v)


# ── _build_chunk_map tests ───────────────────────────────────────────────────

def test_build_chunk_map_block_aligns_token_end(mock_embedder, mock_tokenizer):
    """token_end must be a multiple of block_size for every chunk."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer,
            strategy="fixed",
            block_size=16,
            fixed_window_size=50,
        )

    tokens = list(range(200))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    for meta in chunk_map.values():
        assert meta.token_end % 16 == 0, (
            f"chunk {meta.chunk_id}: token_end={meta.token_end} is not block-aligned"
        )
        assert meta.token_end_real <= meta.token_end, (
            f"chunk {meta.chunk_id}: token_end_real={meta.token_end_real} > token_end={meta.token_end}"
        )


def test_build_chunk_map_retrieval_score_in_range(mock_embedder, mock_tokenizer):
    """retrieval_score must be in [0.0, 1.0] for every chunk."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer,
            strategy="fixed",
            block_size=16,
        )

    tokens = list(range(300))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    for meta in chunk_map.values():
        assert 0.0 <= meta.retrieval_score <= 1.0, (
            f"chunk {meta.chunk_id}: retrieval_score={meta.retrieval_score} out of [0,1]"
        )


def test_build_chunk_map_initializes_dynamic_fields(mock_embedder, mock_tokenizer):
    """recent_attention=0.0 and decode_recency=0 on fresh ChunkMeta."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer, strategy="fixed", block_size=16
        )

    tokens = list(range(100))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    for meta in chunk_map.values():
        assert meta.recent_attention == 0.0
        assert meta.decode_recency == 0
        assert meta.blocks == []


def test_build_chunk_map_chunk_length_matches_real_span(mock_embedder, mock_tokenizer):
    """chunk_length must equal token_end_real - token_start."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer, strategy="fixed", block_size=16
        )

    tokens = list(range(200))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    for meta in chunk_map.values():
        assert meta.chunk_length == meta.token_end_real - meta.token_start


def test_build_chunk_map_position_in_ctx_range(mock_embedder, mock_tokenizer):
    """position_in_ctx must be in [0.0, 1.0]."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer, strategy="fixed", block_size=16
        )

    tokens = list(range(200))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    for meta in chunk_map.values():
        assert 0.0 <= meta.position_in_ctx <= 1.0


# ── Fixed-size strategy ──────────────────────────────────────────────────────

def test_fixed_spans_are_contiguous(mock_embedder, mock_tokenizer):
    """Chunks must cover the full token range with no gaps and no overlaps."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer,
            strategy="fixed",
            block_size=16,
            fixed_window_size=64,
        )

    tokens = list(range(200))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    metas = sorted(chunk_map.values(), key=lambda m: m.token_start)
    assert metas[0].token_start == 0
    for i in range(len(metas) - 1):
        assert metas[i].token_end_real == metas[i + 1].token_start, (
            f"Gap or overlap between chunk {metas[i].chunk_id} and {metas[i+1].chunk_id}"
        )
    assert metas[-1].token_end_real == len(tokens)


def test_fixed_correct_number_of_chunks(mock_embedder, mock_tokenizer):
    """200 tokens with window=64 → 4 chunks (64, 64, 64, 8)."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer,
            strategy="fixed",
            block_size=16,
            fixed_window_size=64,
        )

    tokens = list(range(200))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())
    assert len(chunk_map) == 4  # ceil(200/64) = 4


def test_fixed_exact_window_size_produces_equal_chunks(mock_embedder, mock_tokenizer):
    """256 tokens with window=64 → 4 equal chunks."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer,
            strategy="fixed",
            block_size=16,
            fixed_window_size=64,
        )

    tokens = list(range(256))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())
    assert len(chunk_map) == 4
    for meta in chunk_map.values():
        assert meta.chunk_length == 64


# ── Retrieval-unit aligned strategy ─────────────────────────────────────────

def test_retrieval_uses_provided_boundaries(mock_embedder, mock_tokenizer):
    """Chunk spans must exactly match the provided doc_boundaries."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer, strategy="retrieval", block_size=16
        )

    tokens = list(range(500))
    boundaries = [(0, 180), (180, 340), (340, 500)]
    doc_ids = ["wiki_42", "wiki_07", "wiki_15"]
    query_emb = make_query_embedding()

    chunk_map = chunker.chunk(
        tokens=tokens,
        query_embedding=query_emb,
        doc_boundaries=boundaries,
        doc_ids=doc_ids,
    )

    assert len(chunk_map) == 3
    metas = sorted(chunk_map.values(), key=lambda m: m.token_start)
    assert metas[0].token_start == 0
    assert metas[0].token_end_real == 180
    assert metas[0].doc_id == "wiki_42"
    assert metas[1].token_start == 180
    assert metas[1].token_end_real == 340
    assert metas[1].doc_id == "wiki_07"
    assert metas[2].token_start == 340
    assert metas[2].token_end_real == 500
    assert metas[2].doc_id == "wiki_15"


def test_retrieval_missing_boundaries_raises(mock_embedder, mock_tokenizer):
    """Must raise ValueError if doc_boundaries is not provided."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer, strategy="retrieval", block_size=16
        )

    with pytest.raises(ValueError, match="doc_boundaries"):
        chunker.chunk(tokens=list(range(100)), query_embedding=make_query_embedding())


def test_retrieval_block_alignment(mock_embedder, mock_tokenizer):
    """Block alignment applies to retrieval strategy too."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=mock_tokenizer, strategy="retrieval", block_size=16
        )

    tokens = list(range(400))
    boundaries = [(0, 90), (90, 250), (250, 400)]
    doc_ids = ["d1", "d2", "d3"]

    chunk_map = chunker.chunk(
        tokens=tokens,
        query_embedding=make_query_embedding(),
        doc_boundaries=boundaries,
        doc_ids=doc_ids,
    )

    for meta in chunk_map.values():
        assert meta.token_end % 16 == 0
        assert meta.token_end_real <= meta.token_end


# ── Paragraph strategy ───────────────────────────────────────────────────────

def test_paragraph_produces_multiple_chunks(mock_embedder, paragraph_tokenizer):
    """paragraph_tokenizer inserts \\n\\n every 60 tokens — expect multiple chunks."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=paragraph_tokenizer,
            strategy="paragraph",
            block_size=16,
        )

    # 240 tokens → paragraph_tokenizer inserts \n\n at positions 60, 120, 180
    tokens = list(range(240))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    # Should produce more than 1 chunk
    assert len(chunk_map) > 1


def test_paragraph_spans_contiguous(mock_embedder, paragraph_tokenizer):
    """Paragraph chunks must cover the full token range with no gaps."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=paragraph_tokenizer,
            strategy="paragraph",
            block_size=16,
        )

    tokens = list(range(240))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    metas = sorted(chunk_map.values(), key=lambda m: m.token_start)
    assert metas[0].token_start == 0
    for i in range(len(metas) - 1):
        assert metas[i].token_end_real == metas[i + 1].token_start
    assert metas[-1].token_end_real == len(tokens)


def test_paragraph_short_paragraphs_merged(mock_embedder, mock_tokenizer):
    """Paragraphs shorter than MIN_CHUNK_TOKENS (50) are merged with the next."""
    from vllm.sackv.chunker import SemanticChunker
    from unittest.mock import MagicMock

    # Tokenizer that inserts \n\n after every 20 tokens (below merge threshold)
    short_para_tokenizer = MagicMock()

    def fake_decode_short(tokens, **kwargs):
        words = []
        for i, t in enumerate(tokens):
            if i > 0 and i % 20 == 0:
                words.append("\n\n")
            words.append(str(t))
        return " ".join(words)

    def fake_encode_short(text, **kwargs):
        clean = text.replace("\n\n", " ").replace("  ", " ").strip()
        return list(range(len(clean.split())))

    short_para_tokenizer.decode.side_effect = fake_decode_short
    short_para_tokenizer.encode.side_effect = fake_encode_short

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=short_para_tokenizer,
            strategy="paragraph",
            block_size=16,
        )

    # 200 tokens, \n\n every 20 → 10 raw paragraphs of 20 tokens each
    # All are below MIN_CHUNK_TOKENS=50, so they should be merged
    tokens = list(range(200))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    # Should have fewer chunks than raw paragraph count
    assert 1 <= len(chunk_map) < 10


def test_paragraph_block_alignment(mock_embedder, paragraph_tokenizer):
    """All paragraph chunks must be block-aligned."""
    from vllm.sackv.chunker import SemanticChunker

    with patch("vllm.sackv.chunker.SentenceTransformer", return_value=mock_embedder):
        chunker = SemanticChunker(
            tokenizer=paragraph_tokenizer,
            strategy="paragraph",
            block_size=16,
        )

    tokens = list(range(240))
    chunk_map = chunker.chunk(tokens=tokens, query_embedding=make_query_embedding())

    for meta in chunk_map.values():
        assert meta.token_end % 16 == 0
        assert meta.token_end_real <= meta.token_end
