"""Shared constants for the SACKV offline pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Final

SCHEMA_VERSION: Final[str] = "sackv-offline/v1"
# Keep in sync with `vllm.sackv.features.FEATURE_VERSION` without importing
# the full `vllm` package into lightweight offline metadata modules.
FEATURE_VERSION: Final[str] = "sackv-features/v2"
PROMPT_TEMPLATE_VERSION: Final[str] = "sackv-prompt/v1"
UTILITY_FORMULA_VERSION: Final[str] = "sackv-utility/v1"
DEFAULT_CHUNK_SIZE: Final[int] = 256
DEFAULT_CHUNK_OVERLAP: Final[int] = 0
DEFAULT_LABEL_THRESHOLD: Final[float] = 0.20
DEFAULT_EMA_LAMBDA: Final[float] = 0.90
DEFAULT_MAX_NEW_TOKENS: Final[int] = 64
DEFAULT_ATTENTION_EPSILON: Final[float] = 1e-4
DEFAULT_SAMPLE_SIZE: Final[int] = 5000
UNKNOWN_SOURCE_SPLIT: Final[str] = "unknown"
DEFAULT_BUDGET_THRESHOLDS: Final[tuple[float, ...]] = (0.8, 0.7, 0.6)
DEFAULT_TOP_K_CONFIGS: Final[int] = 3
DEFAULT_REPLAY_MEMORY_LAMBDA: Final[float] = 0.1
DEFAULT_GRID_SEARCH_SPACE: Final[dict[str, tuple[float, ...]]] = {
    "alpha": (0.2, 0.35, 0.5),
    "beta": (0.2, 0.35, 0.5),
    "gamma": (0.1, 0.2),
    "delta": (0.05, 0.1),
    "eta": (0.0, 0.1),
    "theta": (0.0, 0.1),
}

OFFLINE_DATA_DIR: Final[Path] = Path(__file__).resolve().parent / "data"
OFFLINE_OUTPUT_DIR: Final[Path] = Path(__file__).resolve().parent / "output"
MUSIQUE_DATA_PATH: Final[Path] = OFFLINE_DATA_DIR / "musique_s.json"
WIKIMQA_DATA_PATH: Final[Path] = OFFLINE_DATA_DIR / "wikimqa.json"
RUN_CONFIG_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "run_config.json"
FAILURES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "failures.jsonl"
EXAMPLES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "examples.jsonl"
CHUNKED_EXAMPLES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "chunked_examples.jsonl"
TRACES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "traces.jsonl"
REPLAY_EVAL_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "replay_eval.jsonl"
REPLAY_STATS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "replay_stats.json"
VALIDATION_STATS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "validation_stats.json"
UTILITY_CONFIG_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "utility_config.json"
FINAL_CONFIG_SUMMARY_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "final_config_summary.json"
DEBUG_EXAMPLE_DIR: Final[Path] = OFFLINE_OUTPUT_DIR / "debug_example"
CHUNKING_DEBUG_PATH: Final[Path] = DEBUG_EXAMPLE_DIR / "chunking.json"
TRACE_DEBUG_PATH: Final[Path] = DEBUG_EXAMPLE_DIR / "trace.json"
REPLAY_DEBUG_PATH: Final[Path] = DEBUG_EXAMPLE_DIR / "replay.json"

EVAL_RESULTS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "eval_results.jsonl"
EVAL_STATS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "eval_stats.json"
DEFAULT_EVAL_BUDGET_FRACTIONS: Final[tuple[float, ...]] = (0.0, 0.2, 0.3, 0.4)
DEFAULT_EVAL_POLICIES: Final[tuple[str, ...]] = (
    "no_eviction",
    "sackv",
    "logreg",
    "recency_only",
    "random",
)
DEFAULT_EVICTION_TRIGGER_STEP_FRACTION: Final[float] = 0.25
FEATURE_SUBSETS: Final[dict[str, tuple[str, ...]]] = {
    "retrieval_only": ("retrieval_score",),
    "attention_only": ("recent_attention", "decode_recency_norm"),
    "retrieval_plus_attention": (
        "retrieval_score",
        "recent_attention",
        "decode_recency_norm",
        "position_in_ctx",
    ),
    "all_7": (
        "retrieval_score",
        "recent_attention",
        "decode_recency_norm",
        "chunk_length_norm",
        "position_in_ctx",
        "intra_chunk_diversity",
        "inter_chunk_diversity",
    ),
}

RESUMABLE_STAGE_ARTIFACTS: Final[dict[str, str]] = {
    "normalized_examples": "examples.jsonl",
    "chunked_examples": "chunked_examples.jsonl",
    "traces": "traces.jsonl",
    "replay_evaluation": "replay_eval.jsonl",
    "coefficient_selection": "utility_config.json",
}
