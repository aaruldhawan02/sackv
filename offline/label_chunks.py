"""Offline leave-one-out labeling for SACKV chunk supervision."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from offline.chunk_pipeline import _load_examples_jsonl
from offline.constants import (
    CHUNKED_EXAMPLES_PATH,
    DEFAULT_LABEL_THRESHOLD,
    EXAMPLES_PATH,
    FAILURES_PATH,
    FEATURE_VERSION,
    LABEL_DEBUG_PATH,
    LABEL_STATS_PATH,
    LABELS_PATH,
    PROMPT_TEMPLATE_VERSION,
    RUN_CONFIG_PATH,
    SCHEMA_VERSION,
    TRACES_PATH,
)
from offline.metrics import qa_f1_score
from offline.prompt_template import build_offline_prompt_from_contexts
from offline.schemas import (
    ChunkTraceSummary,
    ChunkedExample,
    ContextDoc,
    LabeledChunkRow,
    OfflineChunkRecord,
    OfflineExample,
    TraceBundle,
)
from offline.trace_runner import TransformersTraceRunner, _load_chunked_examples_jsonl
from vllm.sackv.features import FEATURE_NAMES, build_feature_vector

logger = logging.getLogger(__name__)

LABELING_STAGE = "labeling"


class LabelRunner(Protocol):
    model_name: str
    tokenizer_name: str
    max_new_tokens: int
    tokenizer: Any

    def generate_from_prompt(self, prompt: str) -> dict[str, Any]:
        """Generate text for one prompt."""


@dataclass
class _LabelFeatureSource:
    retrieval_score: float
    recent_attention: float
    decode_recency: int
    chunk_length: int
    position_in_ctx: float
    intra_chunk_diversity: float
    inter_chunk_diversity: float


def _load_trace_bundles_jsonl(path: Path) -> list[TraceBundle]:
    trace_bundles: list[TraceBundle] = []
    if not path.exists():
        raise FileNotFoundError(f"Trace artifact not found: {path}")

    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        chunk_summaries = [
            ChunkTraceSummary(**chunk_summary) for chunk_summary in row["chunk_summaries"]
        ]
        trace_bundles.append(
            TraceBundle(
                example_id=row["example_id"],
                dataset=row["dataset"],
                strategy=row["strategy"],
                model_name=row["model_name"],
                tokenizer_name=row["tokenizer_name"],
                decode_mode=row["decode_mode"],
                max_new_tokens=row["max_new_tokens"],
                eos_token_id=row.get("eos_token_id"),
                attention_reduction_rule=row["attention_reduction_rule"],
                attention_epsilon=row["attention_epsilon"],
                context_token_offset=row["context_token_offset"],
                chunk_summaries=chunk_summaries,
                baseline_output_text=row.get("baseline_output_text", ""),
                baseline_output_token_ids=row.get("baseline_output_token_ids"),
                baseline_generation_length=row.get("baseline_generation_length", 0),
                baseline_qa_score=row.get("baseline_qa_score"),
                raw_decode_settings=row.get("raw_decode_settings", {}),
                prompt_template_version=row.get(
                    "prompt_template_version",
                    PROMPT_TEMPLATE_VERSION,
                ),
                schema_version=row.get("schema_version", SCHEMA_VERSION),
            )
        )
    return trace_bundles


def _append_failure(
    failures_path: Path,
    *,
    chunked_example: ChunkedExample,
    chunk_id: int | None,
    reason: str,
) -> None:
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": SCHEMA_VERSION,
        "stage": LABELING_STAGE,
        "dataset": chunked_example.dataset,
        "example_id": chunked_example.example_id,
        "strategy": chunked_example.strategy,
        "chunk_id": chunk_id,
        "source_file": chunked_example.source_file,
        "source_split": chunked_example.source_split,
        "reason": reason,
    }
    with failures_path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _meta_value(meta: Any, field_name: str, default: Any = None) -> Any:
    if isinstance(meta, dict):
        return meta.get(field_name, default)
    return getattr(meta, field_name, default)


def _trace_summary_map(trace_bundle: TraceBundle) -> dict[int, ChunkTraceSummary]:
    return {
        summary.chunk_id: summary for summary in trace_bundle.chunk_summaries
    }


def _reconstruct_remaining_contexts(
    offline_chunks: list[OfflineChunkRecord],
    *,
    removed_chunk_id: int,
) -> list[ContextDoc]:
    return [
        ContextDoc(
            doc_id=f"{chunk.doc_id}#chunk-{chunk.chunk_id}",
            title=None,
            text=chunk.text,
        )
        for chunk in offline_chunks
        if chunk.chunk_id != removed_chunk_id
    ]


def _build_raw_feature_map(
    *,
    chunk: OfflineChunkRecord,
    trace_summary: ChunkTraceSummary,
    runtime_meta: Any,
) -> dict[str, float]:
    return {
        "retrieval_score": float(trace_summary.retrieval_score),
        "recent_attention": float(trace_summary.recent_attention_final),
        "decode_recency": float(trace_summary.decode_recency_final),
        "chunk_length": float(
            _meta_value(
                runtime_meta,
                "chunk_length",
                chunk.context_relative_end - chunk.context_relative_start,
            )
        ),
        "position_in_ctx": float(_meta_value(runtime_meta, "position_in_ctx", 0.0)),
        "intra_chunk_diversity": float(_meta_value(runtime_meta, "intra_chunk_diversity", 0.0)),
        "inter_chunk_diversity": float(_meta_value(runtime_meta, "inter_chunk_diversity", 0.0)),
    }


def _build_feature_source(raw_features: dict[str, float]) -> _LabelFeatureSource:
    return _LabelFeatureSource(
        retrieval_score=float(raw_features["retrieval_score"]),
        recent_attention=float(raw_features["recent_attention"]),
        decode_recency=int(raw_features["decode_recency"]),
        chunk_length=int(raw_features["chunk_length"]),
        position_in_ctx=float(raw_features["position_in_ctx"]),
        intra_chunk_diversity=float(raw_features.get("intra_chunk_diversity", 0.0)),
        inter_chunk_diversity=float(raw_features.get("inter_chunk_diversity", 0.0)),
    )


def _build_labeled_row(
    *,
    chunked_example: ChunkedExample,
    chunk: OfflineChunkRecord,
    trace_summary: ChunkTraceSummary,
    runtime_meta: Any,
    baseline_f1: float,
    ablated_f1: float | None,
    ablated_output_text: str | None,
    label: int | None,
    label_source: str,
    skip_reason: str | None,
) -> LabeledChunkRow:
    raw_features = _build_raw_feature_map(
        chunk=chunk,
        trace_summary=trace_summary,
        runtime_meta=runtime_meta,
    )
    feature_source = _build_feature_source(raw_features)
    f1_drop = None if ablated_f1 is None else baseline_f1 - ablated_f1
    return LabeledChunkRow(
        example_id=chunked_example.example_id,
        dataset=chunked_example.dataset,
        strategy=chunked_example.strategy,
        chunk_id=chunk.chunk_id,
        features=list(build_feature_vector(feature_source)),
        raw_features=raw_features,
        baseline_f1=float(baseline_f1),
        ablated_f1=None if ablated_f1 is None else float(ablated_f1),
        f1_drop=None if f1_drop is None else float(f1_drop),
        label=label,
        label_source=label_source,
        skip_reason=skip_reason,
        ablated_output_text=ablated_output_text,
        feature_version=FEATURE_VERSION,
        prompt_template_version=chunked_example.prompt_template_version,
        schema_version=SCHEMA_VERSION,
    )


def _validate_labeled_rows(
    chunked_example: ChunkedExample,
    labeled_rows: list[LabeledChunkRow],
) -> None:
    expected_chunk_ids = sorted(chunk.chunk_id for chunk in chunked_example.offline_chunks)
    observed_chunk_ids = sorted(row.chunk_id for row in labeled_rows)
    if expected_chunk_ids != observed_chunk_ids:
        raise ValueError("Every traced chunk must produce exactly one labeled row.")


def _serialize_labeled_row(row: LabeledChunkRow) -> dict[str, Any]:
    return asdict(row)


def write_labels_jsonl(
    labeled_rows: Iterable[LabeledChunkRow],
    *,
    output_path: Path = LABELS_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for row in labeled_rows:
            f.write(json.dumps(_serialize_labeled_row(row), sort_keys=True) + "\n")


def write_label_stats(
    stats: dict[str, Any],
    *,
    output_path: Path = LABEL_STATS_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")


def write_label_debug_artifact(
    payload: dict[str, Any],
    *,
    output_path: Path = LABEL_DEBUG_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def update_run_config_for_labeling(
    *,
    run_config_path: Path,
    runner: LabelRunner,
    label_threshold: float,
) -> None:
    run_config_path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {}
    if run_config_path.exists():
        config = json.loads(run_config_path.read_text())

    config.update(
        {
            "schema_version": SCHEMA_VERSION,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "feature_version": FEATURE_VERSION,
            "model_name": runner.model_name,
            "tokenizer_name": runner.tokenizer_name,
            "label_threshold": label_threshold,
        }
    )
    run_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def _build_label_debug_payload(
    *,
    chunked_example: ChunkedExample,
    trace_bundle: TraceBundle,
    labeled_row: LabeledChunkRow,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": LABELING_STAGE,
        "example_id": labeled_row.example_id,
        "dataset": labeled_row.dataset,
        "strategy": labeled_row.strategy,
        "chunk_id": labeled_row.chunk_id,
        "feature_names": list(FEATURE_NAMES),
        "raw_features": labeled_row.raw_features,
        "features": labeled_row.features,
        "baseline_answer": trace_bundle.baseline_output_text,
        "ablated_answer": labeled_row.ablated_output_text,
        "baseline_f1": labeled_row.baseline_f1,
        "ablated_f1": labeled_row.ablated_f1,
        "f1_drop": labeled_row.f1_drop,
        "label": labeled_row.label,
        "label_source": labeled_row.label_source,
        "skip_reason": labeled_row.skip_reason,
        "remaining_chunk_ids": [
            chunk.chunk_id
            for chunk in chunked_example.offline_chunks
            if chunk.chunk_id != labeled_row.chunk_id
        ],
    }


def _compute_label_stats(
    *,
    labeled_rows: list[LabeledChunkRow],
    example_count_by_strategy: dict[str, int],
    expected_ablation_count_by_strategy: dict[str, int],
) -> dict[str, Any]:
    strategy_groups: dict[str, list[LabeledChunkRow]] = defaultdict(list)
    for row in labeled_rows:
        strategy_groups[row.strategy].append(row)

    total_chunk_rows = len(labeled_rows)
    usable_rows = [row for row in labeled_rows if row.label_source == "ablation" and row.label is not None]
    skipped_rows = [row for row in labeled_rows if row.label_source != "ablation"]
    skipped_baseline_zero = [row for row in labeled_rows if row.skip_reason == "baseline_zero"]
    skipped_ablation_failed = [
        row for row in labeled_rows if row.skip_reason == "ablation_failed"
    ]
    label_balance = Counter(row.label for row in usable_rows if row.label is not None)

    per_strategy: dict[str, Any] = {}
    for strategy, rows in sorted(strategy_groups.items()):
        usable_strategy_rows = [
            row for row in rows if row.label_source == "ablation" and row.label is not None
        ]
        label_counts = Counter(
            row.label for row in usable_strategy_rows if row.label is not None
        )
        f1_drops = [
            row.f1_drop
            for row in usable_strategy_rows
            if row.f1_drop is not None
        ]
        per_strategy[strategy] = {
            "example_count": example_count_by_strategy.get(strategy, 0),
            "total_chunk_rows": len(rows),
            "usable_labeled_rows": len(usable_strategy_rows),
            "skipped_rows": len(rows) - len(usable_strategy_rows),
            "expected_ablation_runs": expected_ablation_count_by_strategy.get(strategy, 0),
            "avg_chunks_per_example": (
                len(rows) / example_count_by_strategy[strategy]
                if example_count_by_strategy.get(strategy)
                else 0.0
            ),
            "avg_f1_drop": (
                sum(f1_drops) / len(f1_drops) if f1_drops else None
            ),
            "label_balance": {
                "needed": int(label_counts.get(1, 0)),
                "not_needed": int(label_counts.get(0, 0)),
            },
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "total_chunk_rows": total_chunk_rows,
        "usable_labeled_rows": len(usable_rows),
        "skipped_rows": len(skipped_rows),
        "skipped_baseline_zero": len(skipped_baseline_zero),
        "skipped_ablation_failed": len(skipped_ablation_failed),
        "expected_ablation_runs": sum(expected_ablation_count_by_strategy.values()),
        "total_ablation_runs": len(usable_rows),
        "failed_ablation_runs": len(skipped_ablation_failed),
        "label_balance": {
            "needed": int(label_balance.get(1, 0)),
            "not_needed": int(label_balance.get(0, 0)),
        },
        "per_strategy": per_strategy,
    }


def label_traced_chunks(
    *,
    examples: list[OfflineExample],
    chunked_examples: list[ChunkedExample],
    trace_bundles: list[TraceBundle],
    runner: LabelRunner,
    label_threshold: float = DEFAULT_LABEL_THRESHOLD,
    output_path: Path = LABELS_PATH,
    stats_path: Path = LABEL_STATS_PATH,
    debug_output_path: Path = LABEL_DEBUG_PATH,
    failures_path: Path = FAILURES_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
) -> list[LabeledChunkRow]:
    example_by_id = {example.example_id: example for example in examples}
    trace_by_key = {
        (trace_bundle.example_id, trace_bundle.strategy): trace_bundle
        for trace_bundle in trace_bundles
    }
    labeled_rows: list[LabeledChunkRow] = []
    debug_payload: dict[str, Any] | None = None
    example_count_by_strategy: Counter[str] = Counter()
    expected_ablation_count_by_strategy: Counter[str] = Counter()

    for chunked_example in chunked_examples:
        key = (chunked_example.example_id, chunked_example.strategy)
        if chunked_example.example_id not in example_by_id:
            raise ValueError(
                f"Missing OfflineExample for example_id={chunked_example.example_id!r}."
            )
        if key not in trace_by_key:
            logger.warning(
                "Skipping example_id=%r strategy=%r — no trace bundle found (trace stage likely failed).",
                chunked_example.example_id,
                chunked_example.strategy,
            )
            _append_failure(
                failures_path,
                chunked_example=chunked_example,
                chunk_id=None,
                reason="missing_trace_bundle",
            )
            continue

        offline_example = example_by_id[chunked_example.example_id]
        trace_bundle = trace_by_key[key]
        summary_by_id = _trace_summary_map(trace_bundle)
        baseline_f1 = (
            float(trace_bundle.baseline_qa_score)
            if trace_bundle.baseline_qa_score is not None
            else qa_f1_score(trace_bundle.baseline_output_text, offline_example.answers)
        )

        example_count_by_strategy[chunked_example.strategy] += 1
        expected_ablation_count_by_strategy[chunked_example.strategy] += len(
            chunked_example.offline_chunks
        )

        rows_for_example: list[LabeledChunkRow] = []
        for chunk in chunked_example.offline_chunks:
            runtime_meta = chunked_example.runtime_chunk_map[chunk.chunk_id]
            trace_summary = summary_by_id[chunk.chunk_id]

            if baseline_f1 == 0.0:
                rows_for_example.append(
                    _build_labeled_row(
                        chunked_example=chunked_example,
                        chunk=chunk,
                        trace_summary=trace_summary,
                        runtime_meta=runtime_meta,
                        baseline_f1=baseline_f1,
                        ablated_f1=None,
                        ablated_output_text=None,
                        label=None,
                        label_source="skip",
                        skip_reason="baseline_zero",
                    )
                )
                continue

            remaining_contexts = _reconstruct_remaining_contexts(
                chunked_example.offline_chunks,
                removed_chunk_id=chunk.chunk_id,
            )
            ablated_prompt = build_offline_prompt_from_contexts(
                query=offline_example.query,
                contexts=remaining_contexts,
                tokenizer=runner.tokenizer,
                merge_titles=False,
            )

            try:
                ablated_result = runner.generate_from_prompt(ablated_prompt.prompt)
            except Exception as exc:  # noqa: BLE001
                _append_failure(
                    failures_path,
                    chunked_example=chunked_example,
                    chunk_id=chunk.chunk_id,
                    reason=f"ablation_failed: {exc}",
                )
                rows_for_example.append(
                    _build_labeled_row(
                        chunked_example=chunked_example,
                        chunk=chunk,
                        trace_summary=trace_summary,
                        runtime_meta=runtime_meta,
                        baseline_f1=baseline_f1,
                        ablated_f1=None,
                        ablated_output_text=None,
                        label=None,
                        label_source="skip",
                        skip_reason="ablation_failed",
                    )
                )
                continue

            ablated_f1 = qa_f1_score(
                ablated_result["generated_text"],
                offline_example.answers,
            )
            f1_drop = baseline_f1 - ablated_f1
            label = 1 if f1_drop > label_threshold else 0
            labeled_row = _build_labeled_row(
                chunked_example=chunked_example,
                chunk=chunk,
                trace_summary=trace_summary,
                runtime_meta=runtime_meta,
                baseline_f1=baseline_f1,
                ablated_f1=ablated_f1,
                ablated_output_text=ablated_result["generated_text"],
                label=label,
                label_source="ablation",
                skip_reason=None,
            )
            rows_for_example.append(labeled_row)
            if debug_payload is None:
                debug_payload = _build_label_debug_payload(
                    chunked_example=chunked_example,
                    trace_bundle=trace_bundle,
                    labeled_row=labeled_row,
                )

        _validate_labeled_rows(chunked_example, rows_for_example)
        labeled_rows.extend(rows_for_example)

    write_labels_jsonl(labeled_rows, output_path=output_path)
    stats = _compute_label_stats(
        labeled_rows=labeled_rows,
        example_count_by_strategy=dict(example_count_by_strategy),
        expected_ablation_count_by_strategy=dict(expected_ablation_count_by_strategy),
    )
    write_label_stats(stats, output_path=stats_path)
    if debug_payload is not None:
        write_label_debug_artifact(debug_payload, output_path=debug_output_path)
    update_run_config_for_labeling(
        run_config_path=run_config_path,
        runner=runner,
        label_threshold=label_threshold,
    )
    return labeled_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Label SACKV chunks by leave-one-out offline ablation."
    )
    parser.add_argument(
        "--examples-path",
        type=Path,
        default=EXAMPLES_PATH,
        help="Normalized examples JSONL path.",
    )
    parser.add_argument(
        "--chunked-examples-path",
        type=Path,
        default=CHUNKED_EXAMPLES_PATH,
        help="Chunked examples JSONL path.",
    )
    parser.add_argument(
        "--traces-path",
        type=Path,
        default=TRACES_PATH,
        help="Trace bundles JSONL path.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=LABELS_PATH,
        help="Output JSONL path for labeled chunk rows.",
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=LABEL_STATS_PATH,
        help="Aggregate labeling statistics path.",
    )
    parser.add_argument(
        "--debug-output-path",
        type=Path,
        default=LABEL_DEBUG_PATH,
        help="Debug artifact path for one labeled example.",
    )
    parser.add_argument(
        "--failures-path",
        type=Path,
        default=FAILURES_PATH,
        help="Shared failure log path.",
    )
    parser.add_argument(
        "--run-config-path",
        type=Path,
        default=RUN_CONFIG_PATH,
        help="Run-config metadata path.",
    )
    parser.add_argument("--model-name", required=True, help="Causal LM model name.")
    parser.add_argument(
        "--tokenizer-name",
        required=True,
        help="Tokenizer name aligned with the model.",
    )
    parser.add_argument(
        "--label-threshold",
        type=float,
        default=DEFAULT_LABEL_THRESHOLD,
        help="Absolute F1-drop threshold for needed=1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    runner = TransformersTraceRunner(
        model_name=args.model_name,
        tokenizer_name=args.tokenizer_name,
    )
    label_traced_chunks(
        examples=_load_examples_jsonl(args.examples_path),
        chunked_examples=_load_chunked_examples_jsonl(args.chunked_examples_path),
        trace_bundles=_load_trace_bundles_jsonl(args.traces_path),
        runner=runner,
        label_threshold=args.label_threshold,
        output_path=args.output_path,
        stats_path=args.stats_path,
        debug_output_path=args.debug_output_path,
        failures_path=args.failures_path,
        run_config_path=args.run_config_path,
    )


if __name__ == "__main__":
    main()
