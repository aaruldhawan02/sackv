"""Dynamic eviction simulation and task-level eval for SACKV.

Replays stored decode traces step-by-step to simulate dynamic KV eviction,
then re-runs inference on the truncated prompt and scores with EM/F1.

Pipeline position: after replay/select, before plot generation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from offline.constants import (
    CHUNKED_EXAMPLES_PATH,
    DEFAULT_EVAL_BUDGET_FRACTIONS,
    DEFAULT_EVAL_POLICIES,
    DEFAULT_EVICTION_TRIGGER_STEP_FRACTION,
    EVAL_RESULTS_PATH,
    EXAMPLES_PATH,
    FAILURES_PATH,
    FEATURE_SUBSETS,
    RUN_CONFIG_PATH,
    TRACES_PATH,
    UTILITY_CONFIG_PATH,
)
from offline.eviction_policies import score_chunks, select_chunks_to_evict
from offline.metrics import exact_match, qa_f1_score
from offline.schemas import (
    ChunkTraceSummary,
    ChunkedExample,
    EvalResult,
    OfflineExample,
    TraceBundle,
    UtilityConfig,
)

logger = logging.getLogger(__name__)

EVAL_STAGE = "eval_eviction"


def get_chunk_features_at_step(
    summary: ChunkTraceSummary,
    step: int,
) -> dict[str, float]:
    """Read chunk feature values from stored trace curves at a specific decode step.

    Args:
        summary: Chunk trace summary with recent_attention_curve and decode_recency_curve.
        step: 0-indexed decode step. Clamped to last available step if out of range.

    Returns:
        Dict with "recent_attention" and "decode_recency" at that step.
    """
    n = len(summary.recent_attention_curve)
    if n == 0:
        return {"recent_attention": 0.0, "decode_recency": 0}
    idx = min(step, n - 1)
    return {
        "recent_attention": summary.recent_attention_curve[idx],
        "decode_recency": summary.decode_recency_curve[idx],
    }


def reconstruct_truncated_input_ids(
    chunked_example: ChunkedExample,
    evicted_chunk_ids: list[int],
) -> list[int]:
    """Build truncated input_ids by removing evicted chunk spans from context.

    Structure preserved: [prefix tokens][kept context chunks in order][suffix tokens]

    Args:
        chunked_example: The original chunked example with offline_chunks.
        evicted_chunk_ids: Chunk IDs to remove from the context.

    Returns:
        Reconstructed token id list without evicted spans.
    """
    evicted_set = set(evicted_chunk_ids)
    offset = chunked_example.context_token_offset
    total = chunked_example.total_context_tokens
    input_ids = chunked_example.input_ids

    prefix = input_ids[:offset]
    suffix = input_ids[offset + total:]

    kept_chunks = sorted(
        [c for c in chunked_example.offline_chunks if c.chunk_id not in evicted_set],
        key=lambda c: c.context_relative_start,
    )
    context_kept: list[int] = []
    for chunk in kept_chunks:
        start = offset + chunk.context_relative_start
        end = offset + chunk.context_relative_end
        context_kept.extend(input_ids[start:end])

    return list(prefix) + context_kept + list(suffix)


def _summaries_at_step(
    trace_bundle: TraceBundle,
    step: int,
) -> list[ChunkTraceSummary]:
    """Build ChunkTraceSummary list with feature state frozen at a specific decode step."""
    updated = []
    for s in trace_bundle.chunk_summaries:
        feats = get_chunk_features_at_step(s, step)
        updated.append(
            ChunkTraceSummary(
                chunk_id=s.chunk_id,
                retrieval_score=s.retrieval_score,
                mean_attention_over_steps=s.mean_attention_over_steps,
                recent_attention_final=feats["recent_attention"],
                decode_recency_final=int(feats["decode_recency"]),
                generation_steps_observed=s.generation_steps_observed,
                recent_attention_curve=s.recent_attention_curve,
                decode_recency_curve=s.decode_recency_curve,
            )
        )
    return updated


def simulate_one(
    *,
    chunked_example: ChunkedExample,
    trace_bundle: TraceBundle,
    budget_fraction: float,
    policy: str,
    utility_config: Any = None,
    logreg_data: dict | None = None,
    seed: int | None = None,
    feature_subset: tuple[str, ...] = FEATURE_SUBSETS["all_7"],
    trigger_step_fraction: float = DEFAULT_EVICTION_TRIGGER_STEP_FRACTION,
) -> list[int]:
    """Simulate dynamic eviction for one (example, policy, budget) tuple.

    Triggers eviction at trigger_step_fraction × total_decode_steps,
    using feature values at that exact moment from the stored trace curves.

    Returns:
        List of evicted chunk_ids (empty if budget_fraction == 0.0 or policy == "no_eviction").
    """
    if budget_fraction == 0.0 or policy == "no_eviction":
        return []

    n_chunks = len(chunked_example.offline_chunks)
    n_to_evict = max(0, round(budget_fraction * n_chunks))
    if n_to_evict == 0:
        return []

    total_steps = trace_bundle.baseline_generation_length
    trigger_step = max(0, int(trigger_step_fraction * total_steps) - 1)

    summaries = _summaries_at_step(trace_bundle, trigger_step)
    chunk_metas = {
        chunk.chunk_id: {
            "chunk_length": chunk.context_relative_end - chunk.context_relative_start,
            "position_in_ctx": float(chunk.context_relative_start)
                / max(chunked_example.total_context_tokens, 1),
            "intra_chunk_diversity": _get_diversity(
                chunked_example.runtime_chunk_map.get(chunk.chunk_id), "intra_chunk_diversity"
            ),
            "inter_chunk_diversity": _get_diversity(
                chunked_example.runtime_chunk_map.get(chunk.chunk_id), "inter_chunk_diversity"
            ),
        }
        for chunk in chunked_example.offline_chunks
    }

    scores = score_chunks(
        summaries,
        chunk_metas,
        policy=policy,
        utility_config=utility_config,
        logreg_data=logreg_data,
        seed=seed,
        feature_subset=feature_subset,
    )
    return select_chunks_to_evict(scores, n_to_evict=n_to_evict)


def _get_diversity(chunk_meta: Any, field: str) -> float:
    """Extract a diversity field from either a dict or object chunk meta."""
    if chunk_meta is None:
        return 0.0
    if isinstance(chunk_meta, dict):
        return float(chunk_meta.get(field, 0.0))
    return float(getattr(chunk_meta, field, 0.0))


def eval_example(
    *,
    example: OfflineExample,
    chunked_example: ChunkedExample,
    trace_bundle: TraceBundle,
    runner: Any,
    policies: tuple[str, ...] = DEFAULT_EVAL_POLICIES,
    budget_fractions: tuple[float, ...] = DEFAULT_EVAL_BUDGET_FRACTIONS,
    utility_config: Any = None,
    logreg_data: dict | None = None,
    feature_subsets: dict[str, tuple[str, ...]] | None = None,
    seed: int = 0,
) -> list[EvalResult]:
    """Run eval for one (example, chunked_example, trace_bundle) triple.

    For each (policy, budget_fraction) pair:
      1. simulate_one → evicted_chunk_ids
      2. reconstruct_truncated_input_ids → truncated token ids
      3. runner.generate_from_token_ids → generated text
      4. exact_match + qa_f1_score against ground truth answers

    Also runs no_eviction baseline to normalize scores.
    feature_subsets: if provided, also runs sackv feature ablation.
    """
    results: list[EvalResult] = []

    baseline_text = runner.generate_from_token_ids(chunked_example.input_ids)
    baseline_em = exact_match(baseline_text, example.answers)
    baseline_f1 = qa_f1_score(baseline_text, example.answers)

    for budget_fraction in budget_fractions:
        for policy in policies:
            try:
                evicted = simulate_one(
                    chunked_example=chunked_example,
                    trace_bundle=trace_bundle,
                    budget_fraction=budget_fraction,
                    policy=policy,
                    utility_config=utility_config,
                    logreg_data=logreg_data,
                    seed=seed,
                )
                truncated_ids = reconstruct_truncated_input_ids(chunked_example, evicted)
                generated_text = runner.generate_from_token_ids(truncated_ids)
                em = exact_match(generated_text, example.answers)
                f1 = qa_f1_score(generated_text, example.answers)
                results.append(EvalResult(
                    example_id=example.example_id,
                    dataset=example.dataset,
                    strategy=chunked_example.strategy,
                    policy=policy,
                    budget_fraction=budget_fraction,
                    evicted_chunk_ids=evicted,
                    n_chunks_total=len(chunked_example.offline_chunks),
                    n_chunks_evicted=len(evicted),
                    generated_text=generated_text,
                    exact_match=em,
                    f1=f1,
                    baseline_exact_match=baseline_em,
                    baseline_f1=baseline_f1,
                    feature_subset="all_7",
                ))
            except Exception as exc:
                logger.warning(
                    "eval failed example=%s policy=%s budget=%.2f: %s",
                    example.example_id, policy, budget_fraction, exc,
                )

    if feature_subsets and utility_config is not None:
        for subset_name, feature_tuple in feature_subsets.items():
            if subset_name == "all_7":
                continue
            for budget_fraction in budget_fractions:
                if budget_fraction == 0.0:
                    continue
                try:
                    evicted = simulate_one(
                        chunked_example=chunked_example,
                        trace_bundle=trace_bundle,
                        budget_fraction=budget_fraction,
                        policy="sackv",
                        utility_config=utility_config,
                        seed=seed,
                        feature_subset=feature_tuple,
                    )
                    truncated_ids = reconstruct_truncated_input_ids(chunked_example, evicted)
                    generated_text = runner.generate_from_token_ids(truncated_ids)
                    em = exact_match(generated_text, example.answers)
                    f1 = qa_f1_score(generated_text, example.answers)
                    results.append(EvalResult(
                        example_id=example.example_id,
                        dataset=example.dataset,
                        strategy=chunked_example.strategy,
                        policy="sackv",
                        budget_fraction=budget_fraction,
                        evicted_chunk_ids=evicted,
                        n_chunks_total=len(chunked_example.offline_chunks),
                        n_chunks_evicted=len(evicted),
                        generated_text=generated_text,
                        exact_match=em,
                        f1=f1,
                        baseline_exact_match=baseline_em,
                        baseline_f1=baseline_f1,
                        feature_subset=subset_name,
                    ))
                except Exception as exc:
                    logger.warning(
                        "ablation failed example=%s subset=%s budget=%.2f: %s",
                        example.example_id, subset_name, budget_fraction, exc,
                    )

    return results


def extract_eval_dataset(
    *,
    examples: list[OfflineExample],
    chunked_examples: list[ChunkedExample],
    trace_bundles: list[TraceBundle],
    runner: Any,
    utility_config: Any = None,
    logreg_data: dict | None = None,
    policies: tuple[str, ...] = DEFAULT_EVAL_POLICIES,
    budget_fractions: tuple[float, ...] = DEFAULT_EVAL_BUDGET_FRACTIONS,
    run_feature_ablation: bool = False,
    output_path: Path = EVAL_RESULTS_PATH,
    failures_path: Path = FAILURES_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
) -> list[EvalResult]:
    """Run eval across all examples and write eval_results.jsonl."""
    example_map = {e.example_id: e for e in examples}
    trace_index: dict[tuple[str, str], TraceBundle] = {
        (t.example_id, t.strategy): t for t in trace_bundles
    }
    feature_subsets = FEATURE_SUBSETS if run_feature_ablation else None
    all_results: list[EvalResult] = []

    for chunked in chunked_examples:
        key = (chunked.example_id, chunked.strategy)
        trace = trace_index.get(key)
        example = example_map.get(chunked.example_id)
        if trace is None or example is None:
            logger.warning("Missing trace or example for %s/%s — skipping", *key)
            continue

        results = eval_example(
            example=example,
            chunked_example=chunked,
            trace_bundle=trace,
            runner=runner,
            policies=policies,
            budget_fractions=budget_fractions,
            utility_config=utility_config,
            logreg_data=logreg_data,
            feature_subsets=feature_subsets,
        )
        all_results.extend(results)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for result in all_results:
            f.write(json.dumps(asdict(result), sort_keys=True) + "\n")

    logger.info("Wrote %d eval rows to %s", len(all_results), output_path)
    return all_results
