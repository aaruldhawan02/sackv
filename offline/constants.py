"""Shared constants for the SACKV offline pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Final

SCHEMA_VERSION: Final[str] = "sackv-offline/v1"
# Keep in sync with `vllm.sackv.features.FEATURE_VERSION` without importing
# the full `vllm` package into lightweight offline metadata modules.
FEATURE_VERSION: Final[str] = "sackv-features/v2"
PROMPT_TEMPLATE_VERSION: Final[str] = "sackv-prompt/v1"
DEFAULT_CHUNK_SIZE: Final[int] = 256
DEFAULT_CHUNK_OVERLAP: Final[int] = 0
DEFAULT_LABEL_THRESHOLD: Final[float] = 0.20
DEFAULT_EMA_LAMBDA: Final[float] = 0.90
DEFAULT_MAX_NEW_TOKENS: Final[int] = 64
DEFAULT_ATTENTION_EPSILON: Final[float] = 1e-4
DEFAULT_SAMPLE_SIZE: Final[int] = 5000
UNKNOWN_SOURCE_SPLIT: Final[str] = "unknown"

OFFLINE_DATA_DIR: Final[Path] = Path(__file__).resolve().parent / "data"
OFFLINE_OUTPUT_DIR: Final[Path] = Path(__file__).resolve().parent / "output"
MUSIQUE_DATA_PATH: Final[Path] = OFFLINE_DATA_DIR / "musique_s.json"
WIKIMQA_DATA_PATH: Final[Path] = OFFLINE_DATA_DIR / "wikimqa.json"
RUN_CONFIG_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "run_config.json"
FAILURES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "failures.jsonl"
EXAMPLES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "examples.jsonl"
CHUNKED_EXAMPLES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "chunked_examples.jsonl"
TRACES_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "traces.jsonl"
LABELS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "labels.jsonl"
LABEL_STATS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "label_stats.json"
SPLITS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "splits.json"
METRICS_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "metrics.json"
EVICTOR_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "evictor.pt"
EVICTOR_META_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "evictor_meta.json"
LOGREG_PATH: Final[Path] = OFFLINE_OUTPUT_DIR / "logreg_evictor.pkl"
DEBUG_EXAMPLE_DIR: Final[Path] = OFFLINE_OUTPUT_DIR / "debug_example"
CHUNKING_DEBUG_PATH: Final[Path] = DEBUG_EXAMPLE_DIR / "chunking.json"
TRACE_DEBUG_PATH: Final[Path] = DEBUG_EXAMPLE_DIR / "trace.json"
LABEL_DEBUG_PATH: Final[Path] = DEBUG_EXAMPLE_DIR / "labeling.json"

RESUMABLE_STAGE_ARTIFACTS: Final[dict[str, str]] = {
    "normalized_examples": "examples.jsonl",
    "chunked_examples": "chunked_examples.jsonl",
    "traces": "traces.jsonl",
    "labels": "labels.jsonl",
    "training": "evictor.pt",
}
