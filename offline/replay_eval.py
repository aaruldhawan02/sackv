"""Offline replay evaluation and utility-configuration selection for SACKV."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from offline.chunk_pipeline import _load_examples_jsonl
from offline.constants import (
    CHUNKED_EXAMPLES_PATH,
    DEFAULT_BUDGET_THRESHOLDS,
    DEFAULT_GRID_SEARCH_SPACE,
    DEFAULT_REPLAY_MEMORY_LAMBDA,
    DEFAULT_TOP_K_CONFIGS,
    EXAMPLES_PATH,
    FAILURES_PATH,
    FINAL_CONFIG_SUMMARY_PATH,
    PROMPT_TEMPLATE_VERSION,
    REPLAY_DEBUG_PATH,
    REPLAY_EVAL_PATH,
    REPLAY_STATS_PATH,
    RUN_CONFIG_PATH,
    SCHEMA_VERSION,
    TRACES_PATH,
    UTILITY_CONFIG_PATH,
    UTILITY_FORMULA_VERSION,
    VALIDATION_STATS_PATH,
)
from offline.metrics import quality_proxy_from_trace_weights, replay_tradeoff_score
from offline.schemas import (
    ChunkTraceSummary,
    ChunkedExample,
    FinalConfigSummary,
    OfflineExample,
    ReplayEvaluationRow,
    TraceBundle,
    UtilityConfig,
)
from offline.trace_runner import _load_chunked_examples_jsonl
from vllm.sackv.features import (
    FEATURE_NAMES,
    compute_utility_score_from_vector,
)

logger = logging.getLogger(__name__)

REPLAY_STAGE = "replay_evaluation"


def _load_trace_bundles_jsonl(path: Path) -> list[TraceBundle]:
    trace_bundles: list[TraceBundle] = []
    if not path.exists():
        raise FileNotFoundError(f"Trace artifact not found: {path}")
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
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
                chunk_summaries=[
                    ChunkTraceSummary(**chunk_summary)
                    for chunk_summary in row["chunk_summaries"]
                ],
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
    reason: str,
    example_id: str | None = None,
    strategy: str | None = None,
    utility_config: dict[str, float] | None = None,
) -> None:
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": SCHEMA_VERSION,
        "stage": REPLAY_STAGE,
        "example_id": example_id,
        "strategy": strategy,
        "utility_config": utility_config,
        "reason": reason,
    }
    with failures_path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _feature_map_from_chunk(
    *,
    runtime_meta: Any,
    trace_summary: Any,
) -> dict[str, float]:
    # runtime_meta is a plain dict when loaded from JSONL (ChunkMeta was serialized via asdict)
    if isinstance(runtime_meta, dict):
        def _get(key: str, default: float = 0.0) -> float:
            return float(runtime_meta.get(key, default))
    else:
        def _get(key: str, default: float = 0.0) -> float:
            return float(getattr(runtime_meta, key, default))
    return {
        "retrieval_score": float(trace_summary.retrieval_score),
        "recent_attention": float(trace_summary.recent_attention_final),
        "decode_recency": float(trace_summary.decode_recency_final),
        "chunk_length": _get("chunk_length", 0.0),
        "position_in_ctx": _get("position_in_ctx", 0.0),
        "intra_chunk_diversity": _get("intra_chunk_diversity", 0.0),
        "inter_chunk_diversity": _get("inter_chunk_diversity", 0.0),
    }


class _FeatureSource:
    def __init__(self, raw_features: dict[str, float]) -> None:
        self.retrieval_score = float(raw_features["retrieval_score"])
        self.recent_attention = float(raw_features["recent_attention"])
        self.decode_recency = int(raw_features["decode_recency"])
        self.chunk_length = int(raw_features["chunk_length"])
        self.position_in_ctx = float(raw_features["position_in_ctx"])
        self.intra_chunk_diversity = float(raw_features["intra_chunk_diversity"])
        self.inter_chunk_diversity = float(raw_features["inter_chunk_diversity"])


def _build_feature_vector(raw_features: dict[str, float]) -> list[float]:
    from vllm.sackv.features import build_feature_vector

    return list(build_feature_vector(_FeatureSource(raw_features)))


def generate_candidate_configs(
    *,
    strategies: Iterable[str],
    coefficient_grid: dict[str, Iterable[float]] = DEFAULT_GRID_SEARCH_SPACE,
    budget_thresholds: Iterable[float] = DEFAULT_BUDGET_THRESHOLDS,
) -> list[UtilityConfig]:
    coefficient_names = ("alpha", "beta", "gamma", "delta", "eta", "theta")
    coefficient_values = [tuple(float(v) for v in coefficient_grid[name]) for name in coefficient_names]
    candidates: list[UtilityConfig] = []
    for strategy in sorted(set(strategies)):
        for budget_threshold in budget_thresholds:
            for values in itertools.product(*coefficient_values):
                coeffs = dict(zip(coefficient_names, values, strict=True))
                candidates.append(
                    UtilityConfig(
                        strategy=strategy,
                        budget_threshold=float(budget_threshold),
                        feature_order=list(FEATURE_NAMES),
                        alpha=coeffs["alpha"],
                        beta=coeffs["beta"],
                        gamma=coeffs["gamma"],
                        delta=coeffs["delta"],
                        eta=coeffs["eta"],
                        theta=coeffs["theta"],
                        utility_formula_version=UTILITY_FORMULA_VERSION,
                    )
                )
    return candidates


def _config_payload(config: UtilityConfig) -> dict[str, float]:
    return {
        "alpha": float(config.alpha),
        "beta": float(config.beta),
        "gamma": float(config.gamma),
        "delta": float(config.delta),
        "eta": float(config.eta),
        "theta": float(config.theta),
        "budget_threshold": float(config.budget_threshold),
        "strategy": config.strategy,
    }


def _config_key(config: UtilityConfig | dict[str, Any]) -> str:
    payload = _config_payload(config) if isinstance(config, UtilityConfig) else config
    return json.dumps(payload, sort_keys=True)


def _trace_summary_map(trace_bundle: TraceBundle) -> dict[int, Any]:
    return {summary.chunk_id: summary for summary in trace_bundle.chunk_summaries}


def evaluate_replay_for_config(
    *,
    example: OfflineExample,
    chunked_example: ChunkedExample,
    trace_bundle: TraceBundle,
    config: UtilityConfig,
    memory_lambda: float = DEFAULT_REPLAY_MEMORY_LAMBDA,
) -> ReplayEvaluationRow:
    if chunked_example.strategy != config.strategy:
        raise ValueError(
            f"Config strategy {config.strategy!r} does not match chunked example strategy {chunked_example.strategy!r}."
        )

    summary_by_id = _trace_summary_map(trace_bundle)
    chunk_scores: dict[int, float] = {}
    chunk_lengths: dict[int, int] = {}
    importance_weights: dict[int, float] = {}

    total_chunk_tokens = sum(
        max(0, chunk.context_relative_end - chunk.context_relative_start)
        for chunk in chunked_example.offline_chunks
    )
    total_chunk_tokens = max(1, total_chunk_tokens)

    for chunk in chunked_example.offline_chunks:
        runtime_meta = chunked_example.runtime_chunk_map[chunk.chunk_id]
        trace_summary = summary_by_id[chunk.chunk_id]
        raw_features = _feature_map_from_chunk(
            runtime_meta=runtime_meta,
            trace_summary=trace_summary,
        )
        features = _build_feature_vector(raw_features)
        chunk_scores[chunk.chunk_id] = compute_utility_score_from_vector(features, config)
        chunk_lengths[chunk.chunk_id] = int(raw_features["chunk_length"])
        importance_weights[chunk.chunk_id] = (
            0.7 * float(trace_summary.mean_attention_over_steps)
            + 0.3 * float(trace_summary.retrieval_score)
        ) * max(1, int(raw_features["chunk_length"]))

    eviction_order = sorted(
        chunk_scores,
        key=lambda chunk_id: (chunk_scores[chunk_id], chunk_id),
    )
    target_saved_fraction = max(0.0, 1.0 - float(config.budget_threshold))
    target_saved_tokens = target_saved_fraction * total_chunk_tokens

    chunks_evicted: list[int] = []
    saved_tokens = 0
    for chunk_id in eviction_order:
        if saved_tokens >= target_saved_tokens:
            break
        chunks_evicted.append(chunk_id)
        saved_tokens += chunk_lengths[chunk_id]

    estimated_memory_saved = saved_tokens / total_chunk_tokens
    retained_chunk_ids = [
        chunk_id for chunk_id in chunk_scores
        if chunk_id not in set(chunks_evicted)
    ]
    quality_proxy_score = quality_proxy_from_trace_weights(
        retained_weights=[importance_weights[chunk_id] for chunk_id in retained_chunk_ids],
        total_weights=list(importance_weights.values()),
    )
    replay_score = replay_tradeoff_score(
        quality_proxy_score=quality_proxy_score,
        estimated_memory_saved=estimated_memory_saved,
        budget_threshold=config.budget_threshold,
        memory_lambda=memory_lambda,
    )

    return ReplayEvaluationRow(
        example_id=chunked_example.example_id,
        dataset=chunked_example.dataset,
        strategy=chunked_example.strategy,
        utility_config=_config_payload(config),
        chunk_scores=chunk_scores,
        eviction_order=eviction_order,
        chunks_evicted=chunks_evicted,
        estimated_memory_saved=estimated_memory_saved,
        estimated_chunks_evicted=len(chunks_evicted),
        replay_score=replay_score,
        quality_proxy_score=quality_proxy_score,
        prompt_template_version=chunked_example.prompt_template_version,
    )


def write_replay_eval_jsonl(
    rows: Iterable[ReplayEvaluationRow],
    *,
    output_path: Path = REPLAY_EVAL_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(asdict(row), sort_keys=True) + "\n")


def _aggregate_replay_rows(rows: list[ReplayEvaluationRow]) -> dict[str, Any]:
    grouped: dict[str, list[ReplayEvaluationRow]] = defaultdict(list)
    for row in rows:
        grouped[_config_key(row.utility_config)].append(row)

    ranked_configs: list[dict[str, Any]] = []
    for config_key, config_rows in grouped.items():
        replay_scores = [row.replay_score for row in config_rows]
        quality_scores = [
            row.quality_proxy_score for row in config_rows
            if row.quality_proxy_score is not None
        ]
        memory_saved = [row.estimated_memory_saved for row in config_rows]
        ranked_configs.append(
            {
                "utility_config": json.loads(config_key),
                "example_count": len(config_rows),
                "avg_replay_score": sum(replay_scores) / len(replay_scores),
                "avg_quality_proxy_score": (
                    sum(quality_scores) / len(quality_scores) if quality_scores else None
                ),
                "avg_estimated_memory_saved": sum(memory_saved) / len(memory_saved),
                "avg_chunks_evicted": (
                    sum(row.estimated_chunks_evicted for row in config_rows) / len(config_rows)
                ),
            }
        )

    ranked_configs.sort(
        key=lambda item: (
            item["avg_replay_score"],
            item["avg_quality_proxy_score"] if item["avg_quality_proxy_score"] is not None else -1.0,
            item["avg_estimated_memory_saved"],
        ),
        reverse=True,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "utility_formula_version": UTILITY_FORMULA_VERSION,
        "feature_version": rows[0].feature_version if rows else None,
        "prompt_template_version": rows[0].prompt_template_version if rows else PROMPT_TEMPLATE_VERSION,
        "total_replay_rows": len(rows),
        "ranked_configs": ranked_configs,
    }


def write_replay_stats(
    stats: dict[str, Any],
    *,
    output_path: Path = REPLAY_STATS_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")


def write_replay_debug_artifact(
    row: ReplayEvaluationRow,
    *,
    output_path: Path = REPLAY_DEBUG_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(row), indent=2, sort_keys=True) + "\n")


def update_run_config_for_replay(
    *,
    run_config_path: Path,
    replay_eval_path: Path,
    replay_stats_path: Path,
) -> None:
    run_config_path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {}
    if run_config_path.exists():
        config = json.loads(run_config_path.read_text())
    config.update(
        {
            "schema_version": SCHEMA_VERSION,
            "utility_formula_version": UTILITY_FORMULA_VERSION,
            "replay_eval_path": str(replay_eval_path),
            "replay_stats_path": str(replay_stats_path),
        }
    )
    run_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def run_replay_evaluation(
    *,
    examples: list[OfflineExample],
    chunked_examples: list[ChunkedExample],
    trace_bundles: list[TraceBundle],
    candidate_configs: list[UtilityConfig] | None = None,
    replay_eval_path: Path = REPLAY_EVAL_PATH,
    replay_stats_path: Path = REPLAY_STATS_PATH,
    debug_output_path: Path = REPLAY_DEBUG_PATH,
    failures_path: Path = FAILURES_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
) -> tuple[list[ReplayEvaluationRow], dict[str, Any]]:
    example_by_id = {example.example_id: example for example in examples}
    trace_by_key = {
        (trace_bundle.example_id, trace_bundle.strategy): trace_bundle
        for trace_bundle in trace_bundles
    }
    if candidate_configs is None:
        candidate_configs = generate_candidate_configs(
            strategies={chunked_example.strategy for chunked_example in chunked_examples}
        )

    replay_rows: list[ReplayEvaluationRow] = []
    debug_row: ReplayEvaluationRow | None = None
    configs_by_strategy: dict[str, list[UtilityConfig]] = defaultdict(list)
    for config in candidate_configs:
        configs_by_strategy[config.strategy].append(config)

    for chunked_example in chunked_examples:
        key = (chunked_example.example_id, chunked_example.strategy)
        if key not in trace_by_key:
            _append_failure(
                failures_path,
                reason="missing_trace_bundle",
                example_id=chunked_example.example_id,
                strategy=chunked_example.strategy,
            )
            continue
        if chunked_example.example_id not in example_by_id:
            _append_failure(
                failures_path,
                reason="missing_offline_example",
                example_id=chunked_example.example_id,
                strategy=chunked_example.strategy,
            )
            continue

        example = example_by_id[chunked_example.example_id]
        trace_bundle = trace_by_key[key]
        for config in configs_by_strategy.get(chunked_example.strategy, []):
            try:
                replay_row = evaluate_replay_for_config(
                    example=example,
                    chunked_example=chunked_example,
                    trace_bundle=trace_bundle,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001
                _append_failure(
                    failures_path,
                    reason=str(exc),
                    example_id=chunked_example.example_id,
                    strategy=chunked_example.strategy,
                    utility_config=_config_payload(config),
                )
                continue
            replay_rows.append(replay_row)
            if debug_row is None:
                debug_row = replay_row

    write_replay_eval_jsonl(replay_rows, output_path=replay_eval_path)
    replay_stats = _aggregate_replay_rows(replay_rows)
    write_replay_stats(replay_stats, output_path=replay_stats_path)
    if debug_row is not None:
        write_replay_debug_artifact(debug_row, output_path=debug_output_path)
    update_run_config_for_replay(
        run_config_path=run_config_path,
        replay_eval_path=replay_eval_path,
        replay_stats_path=replay_stats_path,
    )
    return replay_rows, replay_stats


def write_utility_config(
    utility_config: UtilityConfig,
    *,
    output_path: Path = UTILITY_CONFIG_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(utility_config), indent=2, sort_keys=True) + "\n")


def write_final_config_summary(
    summary: FinalConfigSummary,
    *,
    output_path: Path = FINAL_CONFIG_SUMMARY_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n")


def update_run_config_for_selection(
    *,
    run_config_path: Path,
    utility_config_path: Path,
    final_config_summary_path: Path,
) -> None:
    run_config_path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {}
    if run_config_path.exists():
        config = json.loads(run_config_path.read_text())
    config.update(
        {
            "schema_version": SCHEMA_VERSION,
            "utility_formula_version": UTILITY_FORMULA_VERSION,
            "utility_config_path": str(utility_config_path),
            "final_config_summary_path": str(final_config_summary_path),
        }
    )
    run_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def select_final_utility_config(
    *,
    replay_stats: dict[str, Any] | None = None,
    replay_stats_path: Path = REPLAY_STATS_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
    utility_config_path: Path = UTILITY_CONFIG_PATH,
    final_config_summary_path: Path = FINAL_CONFIG_SUMMARY_PATH,
    validation_stats_path: Path = VALIDATION_STATS_PATH,
    top_k: int = DEFAULT_TOP_K_CONFIGS,
) -> tuple[UtilityConfig, FinalConfigSummary]:
    if replay_stats is None:
        replay_stats = json.loads(replay_stats_path.read_text())
    if not replay_stats.get("ranked_configs"):
        raise ValueError("Replay stats contain no ranked utility configurations.")

    selected = replay_stats["ranked_configs"][0]
    selected_source = "replay"
    validation_score = None
    if validation_stats_path.exists():
        validation_stats = json.loads(validation_stats_path.read_text())
        top_candidates = validation_stats.get("ranked_configs", [])[:top_k]
        if top_candidates:
            selected = top_candidates[0]
            selected_source = "real_validation"
            validation_score = selected.get("validation_score")

    run_config = {}
    if run_config_path.exists():
        run_config = json.loads(run_config_path.read_text())

    payload = selected["utility_config"]
    utility_config = UtilityConfig(
        alpha=float(payload["alpha"]),
        beta=float(payload["beta"]),
        gamma=float(payload["gamma"]),
        delta=float(payload["delta"]),
        eta=float(payload["eta"]),
        theta=float(payload["theta"]),
        budget_threshold=float(payload["budget_threshold"]),
        strategy=str(payload["strategy"]),
        feature_order=list(FEATURE_NAMES),
        prompt_template_version=run_config.get("prompt_template_version", PROMPT_TEMPLATE_VERSION),
        attention_reduction_rule=run_config.get("attention_reduction_rule", ""),
        attention_epsilon=float(run_config.get("attention_epsilon", 0.0) or 0.0),
        max_new_tokens=int(run_config.get("max_new_tokens", 0) or 0),
        selection_source=selected_source,
    )
    write_utility_config(utility_config, output_path=utility_config_path)

    dataset_names = run_config.get("dataset_names", [])
    summary = FinalConfigSummary(
        strategy=utility_config.strategy,
        utility_config=_config_payload(utility_config),
        replay_score=selected.get("avg_replay_score"),
        validation_score=validation_score,
        selection_source=selected_source,
        dataset=dataset_names[0] if len(dataset_names) == 1 else ",".join(dataset_names),
        notes="Selected from replay-ranked configs." if selected_source == "replay" else None,
    )
    write_final_config_summary(summary, output_path=final_config_summary_path)
    update_run_config_for_selection(
        run_config_path=run_config_path,
        utility_config_path=utility_config_path,
        final_config_summary_path=final_config_summary_path,
    )
    return utility_config, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SACKV replay evaluation and utility-config selection."
    )
    parser.add_argument("stage", choices=("replay", "select", "all"))
    parser.add_argument("--examples-path", type=Path, default=EXAMPLES_PATH)
    parser.add_argument("--chunked-examples-path", type=Path, default=CHUNKED_EXAMPLES_PATH)
    parser.add_argument("--traces-path", type=Path, default=TRACES_PATH)
    parser.add_argument("--replay-eval-path", type=Path, default=REPLAY_EVAL_PATH)
    parser.add_argument("--replay-stats-path", type=Path, default=REPLAY_STATS_PATH)
    parser.add_argument("--validation-stats-path", type=Path, default=VALIDATION_STATS_PATH)
    parser.add_argument("--utility-config-path", type=Path, default=UTILITY_CONFIG_PATH)
    parser.add_argument("--final-config-summary-path", type=Path, default=FINAL_CONFIG_SUMMARY_PATH)
    parser.add_argument("--debug-output-path", type=Path, default=REPLAY_DEBUG_PATH)
    parser.add_argument("--failures-path", type=Path, default=FAILURES_PATH)
    parser.add_argument("--run-config-path", type=Path, default=RUN_CONFIG_PATH)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K_CONFIGS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    replay_stats = None
    if args.stage in {"replay", "all"}:
        _, replay_stats = run_replay_evaluation(
            examples=_load_examples_jsonl(args.examples_path),
            chunked_examples=_load_chunked_examples_jsonl(args.chunked_examples_path),
            trace_bundles=_load_trace_bundles_jsonl(args.traces_path),
            replay_eval_path=args.replay_eval_path,
            replay_stats_path=args.replay_stats_path,
            debug_output_path=args.debug_output_path,
            failures_path=args.failures_path,
            run_config_path=args.run_config_path,
        )
    if args.stage in {"select", "all"}:
        select_final_utility_config(
            replay_stats=replay_stats,
            replay_stats_path=args.replay_stats_path,
            run_config_path=args.run_config_path,
            utility_config_path=args.utility_config_path,
            final_config_summary_path=args.final_config_summary_path,
            validation_stats_path=args.validation_stats_path,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
