"""Tests for offline eviction policy scorers."""
from offline.eviction_policies import score_chunks, select_chunks_to_evict
from offline.schemas import ChunkTraceSummary


def _summary(chunk_id: int, retrieval_score: float, recent_attention: float, decode_recency: int) -> ChunkTraceSummary:
    return ChunkTraceSummary(
        chunk_id=chunk_id,
        retrieval_score=retrieval_score,
        mean_attention_over_steps=recent_attention,
        recent_attention_final=recent_attention,
        decode_recency_final=decode_recency,
        generation_steps_observed=10,
        recent_attention_curve=[recent_attention] * 10,
        decode_recency_curve=[decode_recency] * 10,
    )


def _meta(chunk_id: int, chunk_length: int = 100, position: float = 0.5) -> dict:
    return {
        "chunk_id": chunk_id,
        "chunk_length": chunk_length,
        "position_in_ctx": position,
        "intra_chunk_diversity": 0.5,
        "inter_chunk_diversity": 0.5,
    }


def test_recency_evicts_stalest_first():
    summaries = [
        _summary(0, 0.9, 0.8, decode_recency=5),
        _summary(1, 0.1, 0.1, decode_recency=1),  # stalest
        _summary(2, 0.5, 0.5, decode_recency=3),
    ]
    metas = {i: _meta(i) for i in range(3)}
    scores = score_chunks(summaries, metas, policy="recency_only")
    evicted = select_chunks_to_evict(scores, n_to_evict=1)
    assert evicted == [1]


def test_no_eviction_returns_empty():
    summaries = [_summary(i, 0.5, 0.5, 5) for i in range(3)]
    metas = {i: _meta(i) for i in range(3)}
    scores = score_chunks(summaries, metas, policy="no_eviction")
    evicted = select_chunks_to_evict(scores, n_to_evict=0)
    assert evicted == []


def test_random_evicts_correct_count():
    summaries = [_summary(i, 0.5, 0.5, 5) for i in range(5)]
    metas = {i: _meta(i) for i in range(5)}
    scores = score_chunks(summaries, metas, policy="random", seed=42)
    evicted = select_chunks_to_evict(scores, n_to_evict=2)
    assert len(evicted) == 2
    assert len(set(evicted)) == 2


def test_random_is_deterministic_with_seed():
    summaries = [_summary(i, 0.5, 0.5, 5) for i in range(5)]
    metas = {i: _meta(i) for i in range(5)}
    scores_a = score_chunks(summaries, metas, policy="random", seed=42)
    scores_b = score_chunks(summaries, metas, policy="random", seed=42)
    assert scores_a == scores_b


def test_sackv_evicts_low_utility_chunk():
    # chunk 0: high retrieval + attention → high utility → kept
    # chunk 1: low retrieval + attention → low utility → evicted
    summaries = [
        _summary(0, retrieval_score=0.9, recent_attention=0.9, decode_recency=8),
        _summary(1, retrieval_score=0.1, recent_attention=0.1, decode_recency=1),
    ]
    metas = {i: _meta(i) for i in range(2)}

    class MockConfig:
        alpha = 0.35
        beta = 0.35
        gamma = 0.1
        delta = 0.05
        eta = 0.1
        theta = 0.1

    scores = score_chunks(summaries, metas, policy="sackv", utility_config=MockConfig())
    evicted = select_chunks_to_evict(scores, n_to_evict=1)
    assert evicted == [1]


def test_sackv_requires_utility_config():
    summaries = [_summary(0, 0.5, 0.5, 5)]
    metas = {0: _meta(0)}
    try:
        score_chunks(summaries, metas, policy="sackv")
        assert False, "should have raised"
    except ValueError:
        pass


def test_logreg_requires_logreg_data():
    summaries = [_summary(0, 0.5, 0.5, 5)]
    metas = {0: _meta(0)}
    try:
        score_chunks(summaries, metas, policy="logreg")
        assert False, "should have raised"
    except ValueError:
        pass


def test_logreg_scores_all_chunks():
    import numpy as np
    summaries = [_summary(i, 0.5, 0.5, 5) for i in range(3)]
    metas = {i: _meta(i) for i in range(3)}
    logreg_data = {
        "coeff_std_list": [0.1] * 7,
        "intercept": 0.0,
        "scaler_mean": [0.0] * 7,
        "scaler_std": [1.0] * 7,
    }
    scores = score_chunks(summaries, metas, policy="logreg", logreg_data=logreg_data)
    assert len(scores) == 3
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_select_zero_evicts_nothing():
    scores = {0: 0.1, 1: 0.9, 2: 0.5}
    assert select_chunks_to_evict(scores, n_to_evict=0) == []


def test_select_returns_lowest_scored_first():
    scores = {0: 0.9, 1: 0.1, 2: 0.5}
    evicted = select_chunks_to_evict(scores, n_to_evict=2)
    assert evicted == [1, 2]


def test_unknown_policy_raises():
    summaries = [_summary(0, 0.5, 0.5, 5)]
    metas = {0: _meta(0)}
    try:
        score_chunks(summaries, metas, policy="bogus")
        assert False, "should have raised"
    except ValueError:
        pass
