"""Canonical offline schemas for the SACKV replay-based utility tuning pipeline.

Offline transformation chain:
    OfflineExample -> ChunkedExample -> TraceBundle -> ReplayEvaluationRow -> UtilityConfig

Span conventions:
    - all token spans use half-open intervals [start, end)
    - token_end_real is the true non-rounded token end
    - token_end is reserved for rounded/block-aligned ownership when needed

Boundary note:
    - these dataclasses are offline approximation artifacts only
    - runtime request objects used during live serving remain in `vllm.*`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from offline.constants import (
    FEATURE_VERSION,
    PROMPT_TEMPLATE_VERSION,
    SCHEMA_VERSION,
    UTILITY_FORMULA_VERSION,
)

OFFLINE_TRANSFORMATION_CHAIN: tuple[str, ...] = (
    "OfflineExample",
    "ChunkedExample",
    "TraceBundle",
    "ReplayEvaluationRow",
    "UtilityConfig",
)


@dataclass
class ContextDoc:
    """Normalized retrieved context document."""

    doc_id: str
    title: str | None
    text: str


@dataclass
class OfflineExample:
    """Normalized input example written before chunking."""

    example_id: str
    dataset: str
    query: str
    answers: list[str]
    contexts: list[ContextDoc]
    source_split: str = "unknown"
    source_file: str | None = None
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION
    schema_version: str = SCHEMA_VERSION


@dataclass
class OfflineChunkRecord:
    """Offline-only chunk metadata with richer alignment/debug fields."""

    chunk_id: int
    doc_id: str
    text: str
    retrieval_score: float
    context_relative_start: int
    context_relative_end: int
    prompt_relative_start: int
    prompt_relative_end: int
    token_end_real: int
    token_end_block_aligned: int | None


@dataclass
class ChunkedExample:
    """Offline artifact produced after prompt construction and chunking.

    `runtime_chunk_map` mirrors the serving-time chunk semantics from the shared
    runtime chunker. `offline_chunks` adds alignment/debug fields used only by
    the offline pipeline.
    """

    example_id: str
    dataset: str
    source_split: str
    source_file: str | None
    strategy: str
    prompt: str
    input_ids: list[int]
    context_token_offset: int
    total_context_tokens: int
    runtime_chunk_map: dict[int, Any]
    offline_chunks: list[OfflineChunkRecord]
    chunker_metadata: dict[str, Any] = field(default_factory=dict)
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION
    schema_version: str = SCHEMA_VERSION


@dataclass
class ChunkTraceSummary:
    """Per-chunk trace summary derived from offline attention observations."""

    chunk_id: int
    retrieval_score: float
    mean_attention_over_steps: float
    recent_attention_final: float
    decode_recency_final: int
    generation_steps_observed: int
    recent_attention_curve: list[float] = field(default_factory=list)
    decode_recency_curve: list[int] = field(default_factory=list)


@dataclass
class TraceBundle:
    """One offline trace row written per example."""

    example_id: str
    dataset: str
    strategy: str
    model_name: str
    tokenizer_name: str
    decode_mode: str
    max_new_tokens: int
    eos_token_id: int | None
    attention_reduction_rule: str
    attention_epsilon: float
    context_token_offset: int
    chunk_summaries: list[ChunkTraceSummary] = field(default_factory=list)
    baseline_output_text: str = ""
    baseline_output_token_ids: list[int] | None = None
    baseline_generation_length: int = 0
    baseline_qa_score: float | None = None
    raw_decode_settings: dict[str, Any] = field(default_factory=dict)
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION
    schema_version: str = SCHEMA_VERSION


@dataclass
class UtilityConfig:
    """Parameterized runtime utility formula selected offline."""

    alpha: float
    beta: float
    gamma: float
    delta: float
    eta: float
    theta: float
    budget_threshold: float
    strategy: str
    feature_order: list[str] = field(default_factory=list)
    feature_version: str = FEATURE_VERSION
    utility_formula_version: str = UTILITY_FORMULA_VERSION
    schema_version: str = SCHEMA_VERSION
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION
    attention_reduction_rule: str = ""
    attention_epsilon: float = 0.0
    max_new_tokens: int = 0
    selection_source: str = "replay"


@dataclass
class ReplayEvaluationRow:
    """Replay-evaluation row for one example under one utility configuration."""

    example_id: str
    dataset: str
    strategy: str
    utility_config: dict[str, float]
    chunk_scores: dict[int, float] = field(default_factory=dict)
    eviction_order: list[int] = field(default_factory=list)
    chunks_evicted: list[int] = field(default_factory=list)
    estimated_memory_saved: float = 0.0
    estimated_chunks_evicted: int = 0
    replay_score: float = 0.0
    quality_proxy_score: float | None = None
    feature_version: str = FEATURE_VERSION
    utility_formula_version: str = UTILITY_FORMULA_VERSION
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION
    schema_version: str = SCHEMA_VERSION


@dataclass
class EvalResult:
    """One evaluation result row: one example × one policy × one budget level."""

    example_id: str
    dataset: str
    strategy: str
    policy: str
    budget_fraction: float
    evicted_chunk_ids: list[int]
    n_chunks_total: int
    n_chunks_evicted: int
    generated_text: str
    exact_match: float
    f1: float
    baseline_exact_match: float
    baseline_f1: float
    feature_subset: str = "all_7"
    schema_version: str = SCHEMA_VERSION


@dataclass
class FinalConfigSummary:
    """Summary of the final selected utility configuration."""

    strategy: str
    utility_config: dict[str, Any]
    replay_score: float | None
    validation_score: float | None
    selection_source: str
    dataset: str
    notes: str | None = None
    utility_formula_version: str = UTILITY_FORMULA_VERSION
    schema_version: str = SCHEMA_VERSION

