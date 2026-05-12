"""Offline trace extraction for SACKV chunk-observation generation.

This module is intentionally an offline approximation. It exists to generate
trace artifacts for supervision and must not be confused with the live serving
path in vLLM.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from offline.constants import (
    CHUNKED_EXAMPLES_PATH,
    DEFAULT_ATTENTION_EPSILON,
    DEFAULT_EMA_LAMBDA,
    DEFAULT_MAX_NEW_TOKENS,
    FAILURES_PATH,
    PROMPT_TEMPLATE_VERSION,
    RUN_CONFIG_PATH,
    SCHEMA_VERSION,
    TRACE_DEBUG_PATH,
    TRACES_PATH,
    UTILITY_FORMULA_VERSION,
)
from offline.schemas import ChunkTraceSummary, ChunkedExample, OfflineChunkRecord, TraceBundle

logger = logging.getLogger(__name__)

TRACE_STAGE = "trace_extraction"
ATTENTION_REDUCTION_RULE = "last_layer_mean_heads_mean_chunk_span_context_only"
DEFAULT_DECODE_MODE = "greedy"
DEFAULT_MAX_CONTEXT_LEN = 2048


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "float"):
        value = value.float()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def reduce_last_token_attention(attentions: Any) -> np.ndarray:
    """Reduce model attentions to a 1D vector over prior positions.

    v1 reduction rule:
    - use last-layer attention only
    - average across heads
    - take the newly generated token's attention slice
    """
    if not attentions:
        raise ValueError("Attention tensors are required for trace extraction.")

    last_layer = _to_numpy(attentions[-1])
    if last_layer.ndim == 4:
        # (batch, heads, query_len, key_len)
        return last_layer[0, :, -1, :].mean(axis=0)
    if last_layer.ndim == 3:
        # (heads, query_len, key_len)
        return last_layer[:, -1, :].mean(axis=0)
    raise ValueError(f"Unsupported attention tensor shape: {last_layer.shape}")


def compute_chunk_attention_step(
    attention_vector: Any,
    *,
    offline_chunks: list[OfflineChunkRecord],
    context_token_offset: int,
    total_context_tokens: int,
) -> dict[int, float]:
    """Aggregate token attention into one scalar per chunk for a single step."""
    attention = _to_numpy(attention_vector).astype(np.float32)
    context_start = context_token_offset
    context_end = context_token_offset + total_context_tokens
    if context_end > attention.shape[-1]:
        context_end = attention.shape[-1]
    context_attention = attention[context_start:context_end]

    chunk_attentions: dict[int, float] = {}
    for chunk in offline_chunks:
        start = chunk.context_relative_start
        end = min(chunk.context_relative_end, len(context_attention))
        if start >= end:
            chunk_attentions[chunk.chunk_id] = 0.0
            continue
        chunk_attentions[chunk.chunk_id] = float(context_attention[start:end].mean())
    return chunk_attentions


def summarize_chunk_traces(
    *,
    chunked_example: ChunkedExample,
    per_step_chunk_attentions: list[dict[int, float]],
    ema_lambda: float = DEFAULT_EMA_LAMBDA,
    attention_epsilon: float = DEFAULT_ATTENTION_EPSILON,
) -> list[ChunkTraceSummary]:
    """Convert per-step chunk attention observations into artifact summaries."""
    chunk_ids = [chunk.chunk_id for chunk in chunked_example.offline_chunks]
    curves: dict[int, list[float]] = {chunk_id: [] for chunk_id in chunk_ids}
    recency_curves: dict[int, list[int]] = {chunk_id: [] for chunk_id in chunk_ids}
    recent_attention = {chunk_id: 0.0 for chunk_id in chunk_ids}
    decode_recency = {chunk_id: 0 for chunk_id in chunk_ids}
    attention_sums = {chunk_id: 0.0 for chunk_id in chunk_ids}

    for step_index, chunk_step in enumerate(per_step_chunk_attentions, start=1):
        for chunk_id in chunk_ids:
            mean_attn = float(chunk_step.get(chunk_id, 0.0))
            attention_sums[chunk_id] += mean_attn
            recent_attention[chunk_id] = (
                ema_lambda * recent_attention[chunk_id]
                + (1.0 - ema_lambda) * mean_attn
            )
            if mean_attn > attention_epsilon:
                decode_recency[chunk_id] = step_index
            curves[chunk_id].append(recent_attention[chunk_id])
            recency_curves[chunk_id].append(decode_recency[chunk_id])

    total_steps = len(per_step_chunk_attentions)
    summaries: list[ChunkTraceSummary] = []
    for chunk in chunked_example.offline_chunks:
        chunk_id = chunk.chunk_id
        summaries.append(
            ChunkTraceSummary(
                chunk_id=chunk_id,
                retrieval_score=chunk.retrieval_score,
                mean_attention_over_steps=(
                    attention_sums[chunk_id] / total_steps if total_steps > 0 else 0.0
                ),
                recent_attention_final=recent_attention[chunk_id],
                decode_recency_final=decode_recency[chunk_id],
                generation_steps_observed=total_steps,
                recent_attention_curve=curves[chunk_id],
                decode_recency_curve=recency_curves[chunk_id],
            )
        )
    return summaries


def _load_chunked_examples_jsonl(path: Path) -> list[ChunkedExample]:
    examples: list[ChunkedExample] = []
    if not path.exists():
        raise FileNotFoundError(f"Chunked examples artifact not found: {path}")

    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        offline_chunks = [
            OfflineChunkRecord(**chunk_row) for chunk_row in row["offline_chunks"]
        ]
        runtime_chunk_map = {
            int(chunk_id): meta for chunk_id, meta in row["runtime_chunk_map"].items()
        }
        examples.append(
            ChunkedExample(
                example_id=row["example_id"],
                dataset=row["dataset"],
                source_split=row["source_split"],
                source_file=row.get("source_file"),
                strategy=row["strategy"],
                prompt=row["prompt"],
                input_ids=row["input_ids"],
                context_token_offset=row["context_token_offset"],
                total_context_tokens=row["total_context_tokens"],
                runtime_chunk_map=runtime_chunk_map,
                offline_chunks=offline_chunks,
                chunker_metadata=row.get("chunker_metadata", {}),
                prompt_template_version=row.get(
                    "prompt_template_version",
                    PROMPT_TEMPLATE_VERSION,
                ),
                schema_version=row.get("schema_version", SCHEMA_VERSION),
            )
        )
    return examples


def _append_failure(
    failures_path: Path,
    *,
    example: ChunkedExample,
    reason: str,
) -> None:
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": SCHEMA_VERSION,
        "stage": TRACE_STAGE,
        "dataset": example.dataset,
        "example_id": example.example_id,
        "strategy": example.strategy,
        "source_file": example.source_file,
        "source_split": example.source_split,
        "reason": reason,
    }
    with failures_path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _validate_trace_bundle(trace_bundle: TraceBundle, chunked_example: ChunkedExample) -> None:
    expected_ids = sorted(int(chunk_id) for chunk_id in chunked_example.runtime_chunk_map.keys())
    observed_ids = sorted(summary.chunk_id for summary in trace_bundle.chunk_summaries)
    if expected_ids != observed_ids:
        raise ValueError("chunk ids in chunk_summaries do not match the chunked input artifact")

    step_count = trace_bundle.baseline_generation_length
    for summary in trace_bundle.chunk_summaries:
        if summary.generation_steps_observed != step_count:
            raise ValueError("generation_steps_observed does not match decode steps run")
        if len(summary.recent_attention_curve) != len(summary.decode_recency_curve):
            raise ValueError("chunk-level curves do not have matching lengths")
        if len(summary.recent_attention_curve) != step_count:
            raise ValueError("chunk-level curves do not match generation length")


def _build_trace_bundle(
    *,
    chunked_example: ChunkedExample,
    runner: "TransformersTraceRunner",
    decode_result: dict[str, Any],
) -> TraceBundle:
    per_step_token_attentions = decode_result["per_step_token_attentions"]
    per_step_chunk_attentions = [
        compute_chunk_attention_step(
            attention_vector,
            offline_chunks=chunked_example.offline_chunks,
            context_token_offset=chunked_example.context_token_offset,
            total_context_tokens=chunked_example.total_context_tokens,
        )
        for attention_vector in per_step_token_attentions
    ]
    chunk_summaries = summarize_chunk_traces(
        chunked_example=chunked_example,
        per_step_chunk_attentions=per_step_chunk_attentions,
        ema_lambda=runner.ema_lambda,
        attention_epsilon=runner.attention_epsilon,
    )

    trace_bundle = TraceBundle(
        example_id=chunked_example.example_id,
        dataset=chunked_example.dataset,
        strategy=chunked_example.strategy,
        model_name=runner.model_name,
        tokenizer_name=runner.tokenizer_name,
        decode_mode=DEFAULT_DECODE_MODE if runner.greedy else "custom",
        max_new_tokens=runner.max_new_tokens,
        eos_token_id=decode_result.get("eos_token_id"),
        attention_reduction_rule=ATTENTION_REDUCTION_RULE,
        attention_epsilon=runner.attention_epsilon,
        context_token_offset=chunked_example.context_token_offset,
        chunk_summaries=chunk_summaries,
        baseline_output_text=decode_result["generated_text"],
        baseline_output_token_ids=decode_result["generated_token_ids"],
        baseline_generation_length=len(decode_result["per_step_token_attentions"]),
        baseline_qa_score=None,
        raw_decode_settings={
            "max_new_tokens": runner.max_new_tokens,
            "temperature": runner.temperature,
            "top_k": runner.top_k,
            "top_p": runner.top_p,
            "greedy": runner.greedy,
        },
        prompt_template_version=chunked_example.prompt_template_version,
        schema_version=SCHEMA_VERSION,
    )
    _validate_trace_bundle(trace_bundle, chunked_example)
    return trace_bundle


class TransformersTraceRunner:
    """Offline approximation runner that extracts decode-time attention traces."""

    @staticmethod
    def _resolve_device(device: str | None) -> str:
        if device is not None:
            return device
        try:
            import torch
        except ImportError:
            return "cpu"

        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def __init__(
        self,
        *,
        model_name: str,
        tokenizer_name: str,
        model: Any | None = None,
        tokenizer: Any | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_context_len: int = DEFAULT_MAX_CONTEXT_LEN,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        greedy: bool = True,
        ema_lambda: float = DEFAULT_EMA_LAMBDA,
        attention_epsilon: float = DEFAULT_ATTENTION_EPSILON,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name
        self._model = model
        self._tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.max_context_len = max_context_len
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.greedy = greedy
        self.ema_lambda = ema_lambda
        self.attention_epsilon = attention_epsilon
        self.device = self._resolve_device(device)

    def _ensure_loaded(self) -> None:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        if self._model is None:
            import gc

            import torch
            from transformers import AutoModelForCausalLM

            # Free any GPU memory held by the chunking stage (MiniLM etc.)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                attn_implementation="eager",
                torch_dtype=torch.bfloat16,
            )
            if hasattr(self._model, "to"):
                self._model = self._model.to(self.device)
            if hasattr(self._model, "eval"):
                self._model.eval()

    @property
    def tokenizer(self):
        self._ensure_loaded()
        return self._tokenizer

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    def _generate_from_input_ids(
        self,
        input_ids: list[int],
        *,
        capture_attentions: bool,
    ) -> dict[str, Any]:
        """Greedy decode helper shared by tracing and ablation reruns."""
        if not self.greedy:
            raise NotImplementedError("v1 trace extraction only supports greedy decoding.")

        import torch

        max_ctx = getattr(self.model.config, "max_position_embeddings", 1024)
        max_input_len = min(max_ctx - self.max_new_tokens, self.max_context_len)
        if len(input_ids) > max_input_len:
            logger.warning(
                "Input length %d exceeds limit (%d); truncating to last %d tokens.",
                len(input_ids), max_input_len, max_input_len,
            )
            input_ids = input_ids[-max_input_len:]

        generated_ids: list[int] = []
        per_step_token_attentions: list[np.ndarray] = []
        current_input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        past_key_values = None
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)

        with torch.no_grad():
            for _step in range(self.max_new_tokens):
                is_prefill = past_key_values is None
                model_outputs = self.model(
                    input_ids=current_input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    # Skip attention capture on prefill: the (seq×seq) matrix is
                    # ~5-6 GB for long contexts. Decode-step attention is tiny
                    # (1×seq per step) and is what we actually need.
                    output_attentions=capture_attentions and not is_prefill,
                )
                if capture_attentions and not is_prefill:
                    attention_vector = reduce_last_token_attention(model_outputs.attentions)
                    per_step_token_attentions.append(attention_vector)

                logits = model_outputs.logits[:, -1, :]
                next_token = int(torch.argmax(logits, dim=-1).item())
                generated_ids.append(next_token)

                if eos_token_id is not None and next_token == eos_token_id:
                    past_key_values = getattr(model_outputs, "past_key_values", None)
                    break

                past_key_values = getattr(model_outputs, "past_key_values", None)
                current_input_ids = torch.tensor([[next_token]], dtype=torch.long, device=self.device)

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return {
            "generated_token_ids": generated_ids,
            "generated_text": generated_text,
            "per_step_token_attentions": per_step_token_attentions,
            "eos_token_id": eos_token_id,
        }

    def generate_from_token_ids(self, input_ids: list[int]) -> str:
        """Generate text from pre-tokenized input ids without trace capture.

        Args:
            input_ids: Pre-tokenized prompt as a list of ints.

        Returns:
            Generated text string (decoded, special tokens skipped).
        """
        result = self._generate_from_input_ids(input_ids, capture_attentions=False)
        return result["generated_text"]

    def generate_from_prompt(self, prompt: str) -> dict[str, Any]:
        """Generate an answer for an arbitrary prompt without trace capture."""
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        return self._generate_from_input_ids(
            input_ids,
            capture_attentions=False,
        )

    def _run_manual_decode(
        self,
        chunked_example: ChunkedExample,
    ) -> dict[str, Any]:
        """Manual decode loop used for real offline tracing."""
        return self._generate_from_input_ids(
            chunked_example.input_ids,
            capture_attentions=True,
        )

    def trace_chunked_example(self, chunked_example: ChunkedExample) -> TraceBundle:
        """Run offline trace extraction for one chunked example."""
        decode_result = self._run_manual_decode(chunked_example)
        return _build_trace_bundle(
            chunked_example=chunked_example,
            runner=self,
            decode_result=decode_result,
        )


def _serialize_trace_bundle(trace_bundle: TraceBundle) -> dict[str, Any]:
    return asdict(trace_bundle)


def write_traces_jsonl(
    trace_bundles: Iterable[TraceBundle],
    output_path: Path = TRACES_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for trace_bundle in trace_bundles:
            f.write(json.dumps(_serialize_trace_bundle(trace_bundle), sort_keys=True) + "\n")


def write_trace_debug_artifact(
    *,
    chunked_example: ChunkedExample,
    trace_bundle: TraceBundle,
    per_step_token_attentions: list[Any],
    output_path: Path = TRACE_DEBUG_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    per_step_chunk_tables = [
        compute_chunk_attention_step(
            attention_vector,
            offline_chunks=chunked_example.offline_chunks,
            context_token_offset=chunked_example.context_token_offset,
            total_context_tokens=chunked_example.total_context_tokens,
        )
        for attention_vector in per_step_token_attentions
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "stage": TRACE_STAGE,
        "example_id": chunked_example.example_id,
        "prompt_text": chunked_example.prompt,
        "tokenized_prompt": chunked_example.input_ids,
        "chunk_spans": [asdict(chunk) for chunk in chunked_example.offline_chunks],
        "per_step_token_attention_context_slices": [
            _to_numpy(vector)[
                chunked_example.context_token_offset:
                chunked_example.context_token_offset + chunked_example.total_context_tokens
            ].tolist()
            for vector in per_step_token_attentions
        ],
        "per_step_chunk_attention_table": per_step_chunk_tables,
        "recent_attention_evolution": {
            summary.chunk_id: summary.recent_attention_curve
            for summary in trace_bundle.chunk_summaries
        },
        "decode_recency_evolution": {
            summary.chunk_id: summary.decode_recency_curve
            for summary in trace_bundle.chunk_summaries
        },
        "final_generated_answer": trace_bundle.baseline_output_text,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def update_run_config_for_trace_extraction(
    *,
    run_config_path: Path,
    runner: TransformersTraceRunner,
) -> None:
    run_config_path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {}
    if run_config_path.exists():
        config = json.loads(run_config_path.read_text())

    config.update(
        {
            "schema_version": SCHEMA_VERSION,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "utility_formula_version": UTILITY_FORMULA_VERSION,
            "model_name": runner.model_name,
            "tokenizer_name": runner.tokenizer_name,
            "device": runner.device,
            "attention_reduction_rule": ATTENTION_REDUCTION_RULE,
            "max_new_tokens": runner.max_new_tokens,
            "temperature": runner.temperature,
            "top_k": runner.top_k,
            "top_p": runner.top_p,
            "greedy": runner.greedy,
            "attention_epsilon": runner.attention_epsilon,
            "ema_lambda": runner.ema_lambda,
        }
    )
    run_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def extract_trace_dataset(
    *,
    chunked_examples: list[ChunkedExample],
    runner: TransformersTraceRunner,
    output_path: Path = TRACES_PATH,
    failures_path: Path = FAILURES_PATH,
    debug_output_path: Path = TRACE_DEBUG_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
) -> list[TraceBundle]:
    trace_bundles: list[TraceBundle] = []
    first_debug_payload: tuple[ChunkedExample, TraceBundle, list[Any]] | None = None

    try:
        from tqdm import tqdm
        iterable = tqdm(chunked_examples, desc="Tracing", unit="ex")
    except ImportError:
        iterable = chunked_examples  # type: ignore[assignment]

    for chunked_example in iterable:
        try:
            decode_result = runner._run_manual_decode(chunked_example)
            trace_bundle = _build_trace_bundle(
                chunked_example=chunked_example,
                runner=runner,
                decode_result=decode_result,
            )
        except Exception as exc:  # noqa: BLE001
            _append_failure(
                failures_path,
                example=chunked_example,
                reason=str(exc),
            )
            continue

        trace_bundles.append(trace_bundle)
        if first_debug_payload is None:
            first_debug_payload = (
                chunked_example,
                trace_bundle,
                decode_result["per_step_token_attentions"],
            )

    write_traces_jsonl(trace_bundles, output_path=output_path)
    update_run_config_for_trace_extraction(
        run_config_path=run_config_path,
        runner=runner,
    )
    if first_debug_payload is not None:
        write_trace_debug_artifact(
            chunked_example=first_debug_payload[0],
            trace_bundle=first_debug_payload[1],
            per_step_token_attentions=first_debug_payload[2],
            output_path=debug_output_path,
        )
    return trace_bundles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract offline chunk-observation traces for SACKV."
    )
    parser.add_argument(
        "--chunked-examples-path",
        type=Path,
        default=None,
        help="Chunked examples JSONL path. Falls back to run-config defaults when possible.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=TRACES_PATH,
        help="Output JSONL for trace bundles.",
    )
    parser.add_argument(
        "--debug-output-path",
        type=Path,
        default=TRACE_DEBUG_PATH,
        help="Debug artifact path for one traced example.",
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
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Max decode steps for trace extraction.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Execution device. Defaults to auto-detect (mps, cuda, then cpu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    chunked_examples = _load_chunked_examples_jsonl(
        args.chunked_examples_path or CHUNKED_EXAMPLES_PATH
    )
    runner = TransformersTraceRunner(
        model_name=args.model_name,
        tokenizer_name=args.tokenizer_name,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    extract_trace_dataset(
        chunked_examples=chunked_examples,
        runner=runner,
        output_path=args.output_path,
        failures_path=args.failures_path,
        debug_output_path=args.debug_output_path,
        run_config_path=args.run_config_path,
    )


if __name__ == "__main__":
    main()
