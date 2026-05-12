"""Offline SACKV pipeline orchestration.

Default pipeline:
    prepare-data -> trace -> replay -> select

This module intentionally excludes the old supervised label generation and
model-training path. The runtime now consumes a parameterized
`utility_config.json` selected from replay evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from offline.chunk_pipeline import (
    DEFAULT_CHUNK_STRATEGIES,
    DEFAULT_EMBED_MODEL_NAME,
    _load_examples_jsonl,
    prepare_chunked_examples,
)
from offline.constants import (
    CHUNKED_EXAMPLES_PATH,
    CHUNKING_DEBUG_PATH,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SAMPLE_SIZE,
    EXAMPLES_PATH,
    FAILURES_PATH,
    FINAL_CONFIG_SUMMARY_PATH,
    MUSIQUE_DATA_PATH,
    REPLAY_DEBUG_PATH,
    REPLAY_EVAL_PATH,
    REPLAY_STATS_PATH,
    RUN_CONFIG_PATH,
    TRACE_DEBUG_PATH,
    TRACES_PATH,
    UTILITY_CONFIG_PATH,
    VALIDATION_STATS_PATH,
    WIKIMQA_DATA_PATH,
)
from offline.data_utils import prepare_normalized_examples
from offline.eval_eviction import extract_eval_dataset
from offline.schemas import UtilityConfig
from offline.replay_eval import (
    _load_trace_bundles_jsonl,
    run_replay_evaluation,
    select_final_utility_config,
)
from offline.trace_runner import (
    TransformersTraceRunner,
    _load_chunked_examples_jsonl,
    extract_trace_dataset,
)

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _require_tokenizer_name(args: argparse.Namespace) -> str:
    if args.tokenizer_name is not None:
        return args.tokenizer_name
    run_config = _load_json(args.run_config_path)
    tokenizer_name = run_config.get("tokenizer_name")
    if tokenizer_name is None:
        raise ValueError("Tokenizer name is required for this stage.")
    return tokenizer_name


def _require_model_name(args: argparse.Namespace) -> str:
    if args.model_name is not None:
        return args.model_name
    run_config = _load_json(args.run_config_path)
    model_name = run_config.get("model_name")
    if model_name is None:
        raise ValueError("Model name is required for this stage.")
    return model_name


def validate_runtime_export(utility_config_path: Path) -> None:
    from vllm.sackv.evictor import SemanticEvictor

    SemanticEvictor(str(utility_config_path))


def run_prepare_data_stage(args: argparse.Namespace) -> None:
    """Run offline dataset preparation and chunking."""
    examples = prepare_normalized_examples(
        musique_path=args.musique_path or MUSIQUE_DATA_PATH,
        wikimqa_path=args.wikimqa_path or WIKIMQA_DATA_PATH,
        sample_size=args.sample_size,
        seed=args.seed,
        output_path=args.examples_path,
        failures_path=args.failures_path,
        run_config_path=args.run_config_path,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_require_tokenizer_name(args))
    prepare_chunked_examples(
        examples=examples,
        tokenizer=tokenizer,
        embed_model=args.embed_model,
        strategies=args.strategy or DEFAULT_CHUNK_STRATEGIES,
        output_path=args.chunked_examples_path,
        failures_path=args.failures_path,
        debug_output_path=args.chunk_debug_output_path,
        run_config_path=args.run_config_path,
        fixed_window_size=args.fixed_window_size,
    )


def run_trace_stage(args: argparse.Namespace) -> None:
    """Run offline trace extraction on chunked examples."""
    runner = TransformersTraceRunner(
        model_name=_require_model_name(args),
        tokenizer_name=_require_tokenizer_name(args),
        max_new_tokens=args.max_new_tokens,
        max_context_len=getattr(args, "max_context_len", 2048),
        device=args.device,
    )
    extract_trace_dataset(
        chunked_examples=_load_chunked_examples_jsonl(args.chunked_examples_path),
        runner=runner,
        output_path=args.traces_path,
        failures_path=args.failures_path,
        debug_output_path=args.trace_debug_output_path,
        run_config_path=args.run_config_path,
    )
    # Free the model from GPU before replay (pure-CPU) stage to avoid OOM.
    import gc
    runner._model = None
    runner._tokenizer = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_replay_stage(args: argparse.Namespace) -> None:
    """Run replay evaluation over trace-derived chunk features."""
    run_replay_evaluation(
        examples=_load_examples_jsonl(args.examples_path),
        chunked_examples=_load_chunked_examples_jsonl(args.chunked_examples_path),
        trace_bundles=_load_trace_bundles_jsonl(args.traces_path),
        replay_eval_path=args.replay_eval_path,
        replay_stats_path=args.replay_stats_path,
        debug_output_path=args.replay_debug_output_path,
        failures_path=args.failures_path,
        run_config_path=args.run_config_path,
    )


def run_select_stage(args: argparse.Namespace) -> None:
    """Select and validate the final runtime utility configuration."""
    utility_config, _summary = select_final_utility_config(
        replay_stats_path=args.replay_stats_path,
        run_config_path=args.run_config_path,
        utility_config_path=args.utility_config_path,
        final_config_summary_path=args.final_config_summary_path,
        validation_stats_path=args.validation_stats_path,
        top_k=args.top_k,
    )
    validate_runtime_export(args.utility_config_path)
    logger.info(
        "Selected utility config: strategy=%s budget_threshold=%.3f source=%s",
        utility_config.strategy,
        utility_config.budget_threshold,
        utility_config.selection_source,
    )


def run_eval_stage(args: argparse.Namespace) -> None:
    """Run task-level EM/F1 eval over stored traces."""
    utility_config = None
    if args.utility_config_path.exists():
        data = json.loads(args.utility_config_path.read_text())
        utility_config = UtilityConfig(
            **{k: v for k, v in data.items() if k in UtilityConfig.__dataclass_fields__}
        )

    logreg_data = None
    if args.logreg_path is not None and Path(args.logreg_path).exists():
        logreg_json = json.loads(Path(args.logreg_path).read_text())
        logreg_data = logreg_json.get("full")

    model_name = _require_model_name(args)
    tokenizer_name = _require_tokenizer_name(args)

    runner = TransformersTraceRunner(
        model_name=model_name,
        tokenizer_name=tokenizer_name,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )

    extract_eval_dataset(
        examples=_load_examples_jsonl(args.examples_path),
        chunked_examples=_load_chunked_examples_jsonl(args.chunked_examples_path),
        trace_bundles=_load_trace_bundles_jsonl(args.traces_path),
        runner=runner,
        utility_config=utility_config,
        logreg_data=logreg_data,
        run_feature_ablation=args.run_feature_ablation,
        output_path=args.eval_results_path,
        failures_path=args.failures_path,
        run_config_path=args.run_config_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the offline SACKV replay-based utility tuning pipeline."
    )
    parser.add_argument(
        "stage",
        choices=("prepare-data", "trace", "replay", "select", "eval", "all"),
        help="Pipeline stage to run.",
    )
    parser.add_argument("--model-name", default=None, help="Trace model name.")
    parser.add_argument("--tokenizer-name", default=None, help="Tokenizer name.")
    parser.add_argument(
        "--musique-path",
        type=Path,
        default=None,
        help="Optional explicit path to musique_s.json.",
    )
    parser.add_argument(
        "--wikimqa-path",
        type=Path,
        default=None,
        help="Optional explicit path to wikimqa.json.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Combined normalized-example sample size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Sampling seed for dataset preparation.",
    )
    parser.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL_NAME,
        help="Embedding model used for chunking.",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        choices=list(DEFAULT_CHUNK_STRATEGIES),
        help="Chunking strategy. Repeat to run multiple.",
    )
    parser.add_argument(
        "--fixed-window-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Fixed-window chunk size.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Max decode steps for tracing.",
    )
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=2048,
        help="Hard cap on prompt length fed to the trace model (prevents OOM on long contexts).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Execution device for trace inference. Defaults to auto-detect (mps, cuda, then cpu).",
    )
    parser.add_argument("--examples-path", type=Path, default=EXAMPLES_PATH)
    parser.add_argument("--chunked-examples-path", type=Path, default=CHUNKED_EXAMPLES_PATH)
    parser.add_argument("--traces-path", type=Path, default=TRACES_PATH)
    parser.add_argument("--replay-eval-path", type=Path, default=REPLAY_EVAL_PATH)
    parser.add_argument("--replay-stats-path", type=Path, default=REPLAY_STATS_PATH)
    parser.add_argument("--validation-stats-path", type=Path, default=VALIDATION_STATS_PATH)
    parser.add_argument("--utility-config-path", type=Path, default=UTILITY_CONFIG_PATH)
    parser.add_argument("--final-config-summary-path", type=Path, default=FINAL_CONFIG_SUMMARY_PATH)
    parser.add_argument("--failures-path", type=Path, default=FAILURES_PATH)
    parser.add_argument("--run-config-path", type=Path, default=RUN_CONFIG_PATH)
    parser.add_argument("--chunk-debug-output-path", type=Path, default=CHUNKING_DEBUG_PATH)
    parser.add_argument("--trace-debug-output-path", type=Path, default=TRACE_DEBUG_PATH)
    parser.add_argument("--replay-debug-output-path", type=Path, default=REPLAY_DEBUG_PATH)
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top replay configs considered for final selection.",
    )
    parser.add_argument(
        "--eval-results-path",
        type=Path,
        default=Path("offline/output/eval_results.jsonl"),
        help="Output path for eval results JSONL.",
    )
    parser.add_argument(
        "--logreg-path",
        type=str,
        default=None,
        help="Path to logreg_<strategy>.json for the logreg eviction policy.",
    )
    parser.add_argument(
        "--run-feature-ablation",
        action="store_true",
        default=False,
        help="Also run feature ablation for sackv policy.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.stage == "prepare-data":
        run_prepare_data_stage(args)
    elif args.stage == "trace":
        run_trace_stage(args)
    elif args.stage == "replay":
        run_replay_stage(args)
    elif args.stage == "select":
        run_select_stage(args)
    elif args.stage == "eval":
        run_eval_stage(args)
    elif args.stage == "all":
        run_prepare_data_stage(args)
        run_trace_stage(args)
        run_replay_stage(args)
        run_select_stage(args)
        run_eval_stage(args)


if __name__ == "__main__":
    main()
