"""Offline wrapper around the shared SACKV runtime chunker."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from offline.constants import (
    CHUNKED_EXAMPLES_PATH,
    CHUNKING_DEBUG_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EXAMPLES_PATH,
    FAILURES_PATH,
    PROMPT_TEMPLATE_VERSION,
    RUN_CONFIG_PATH,
    SCHEMA_VERSION,
    UTILITY_FORMULA_VERSION,
)
from offline.prompt_template import build_offline_prompt
from offline.schemas import ChunkedExample, ContextDoc, OfflineChunkRecord, OfflineExample

logger = logging.getLogger(__name__)

CHUNKING_STAGE = "chunking"
SIMILARITY_METRIC = "cosine"
RETRIEVAL_SCORE_NORMALIZATION = "clip_to_[0,1]"
DEFAULT_EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_STRATEGIES: tuple[str, ...] = ("fixed", "retrieval", "paragraph")

def _get_runtime_chunker_class():
    from vllm.sackv.chunker import SemanticChunker

    return SemanticChunker


def _get_embedder(embed_model: Any):
    if not isinstance(embed_model, str) and hasattr(embed_model, "encode"):
        return embed_model

    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(embed_model)


def _normalize_query_embedding(vector: Any) -> np.ndarray:
    query_embedding = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(query_embedding) + 1e-8
    return query_embedding / norm


def _serialize_value(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {str(key): _serialize_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    return value


def _serialize_chunked_example(example: ChunkedExample) -> dict[str, Any]:
    return {
        "example_id": example.example_id,
        "dataset": example.dataset,
        "source_split": example.source_split,
        "source_file": example.source_file,
        "strategy": example.strategy,
        "prompt": example.prompt,
        "input_ids": example.input_ids,
        "context_token_offset": example.context_token_offset,
        "total_context_tokens": example.total_context_tokens,
        "runtime_chunk_map": _serialize_value(example.runtime_chunk_map),
        "offline_chunks": [asdict(chunk) for chunk in example.offline_chunks],
        "chunker_metadata": example.chunker_metadata,
        "prompt_template_version": example.prompt_template_version,
        "schema_version": example.schema_version,
    }


def _append_failure(
    failures_path: Path,
    *,
    example: OfflineExample,
    strategy: str,
    reason: str,
) -> None:
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": SCHEMA_VERSION,
        "stage": CHUNKING_STAGE,
        "dataset": example.dataset,
        "example_id": example.example_id,
        "strategy": strategy,
        "source_file": example.source_file,
        "source_split": example.source_split,
        "reason": reason,
    }
    with failures_path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _load_examples_jsonl(path: Path) -> list[OfflineExample]:
    examples: list[OfflineExample] = []
    if not path.exists():
        raise FileNotFoundError(f"Normalized examples artifact not found: {path}")

    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        contexts = [ContextDoc(**context) for context in row["contexts"]]
        examples.append(
            OfflineExample(
                example_id=row["example_id"],
                dataset=row["dataset"],
                query=row["query"],
                answers=row["answers"],
                contexts=contexts,
                source_split=row.get("source_split", "unknown"),
                source_file=row.get("source_file"),
                prompt_template_version=row.get(
                    "prompt_template_version",
                    PROMPT_TEMPLATE_VERSION,
                ),
                schema_version=row.get("schema_version", SCHEMA_VERSION),
            )
        )
    return examples


def _validate_chunk_order(offline_chunks: list[OfflineChunkRecord]) -> None:
    chunk_ids = [chunk.chunk_id for chunk in offline_chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("chunk ids are not unique per example")

    sorted_chunks = sorted(offline_chunks, key=lambda chunk: chunk.context_relative_start)
    for index, chunk in enumerate(sorted_chunks):
        if chunk.context_relative_start >= chunk.context_relative_end:
            raise ValueError("context_relative_start must be < context_relative_end")
        if chunk.prompt_relative_start >= chunk.prompt_relative_end:
            raise ValueError("prompt_relative_start must be < prompt_relative_end")
        if index > 0:
            previous = sorted_chunks[index - 1]
            if previous.context_relative_end > chunk.context_relative_start:
                raise ValueError("chunk spans overlap")
            if previous.prompt_relative_end > chunk.prompt_relative_start:
                raise ValueError("prompt-relative chunk spans overlap")

    if sorted_chunks != offline_chunks:
        raise ValueError("chunk order does not match prompt order")


def semantic_chunk_offline(
    *,
    example: OfflineExample,
    strategy: str,
    tokenizer,
    embed_model: Any = DEFAULT_EMBED_MODEL_NAME,
    block_size: int = 16,
    fixed_window_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    merge_titles: bool = True,
) -> ChunkedExample:
    """Build one chunked offline artifact using the shared runtime chunker."""
    if overlap != 0:
        raise ValueError("Only overlap=0 is supported in the current chunker contract.")

    prompt_result = build_offline_prompt(
        example,
        tokenizer,
        merge_titles=merge_titles,
    )
    embedder = _get_embedder(embed_model)
    embed_model_name = (
        embed_model
        if isinstance(embed_model, str)
        else getattr(embed_model, "model_name", embed_model.__class__.__name__)
    )
    query_embedding = _normalize_query_embedding(embedder.encode(example.query))

    chunker_cls = _get_runtime_chunker_class()
    chunker = chunker_cls(
        tokenizer=tokenizer,
        strategy=strategy,
        block_size=block_size,
        fixed_window_size=fixed_window_size,
        embed_model=embed_model_name,
    )
    context_input_ids = prompt_result.input_ids[
        prompt_result.context_token_offset:
        prompt_result.context_token_offset + prompt_result.total_context_tokens
    ]
    runtime_chunk_map = chunker.chunk(
        tokens=context_input_ids,
        query_embedding=query_embedding,
        doc_boundaries=prompt_result.doc_boundaries if strategy == "retrieval" else None,
        doc_ids=prompt_result.doc_ids if strategy == "retrieval" else None,
    )

    # Guard rail: if paragraph chunking returns nothing, fall back to fixed windows.
    used_paragraph_fallback = False
    if strategy == "paragraph" and not runtime_chunk_map and prompt_result.total_context_tokens > 0:
        fallback_chunker = chunker_cls(
            tokenizer=tokenizer,
            strategy="fixed",
            block_size=block_size,
            fixed_window_size=fixed_window_size,
            embed_model=embed_model_name,
        )
        runtime_chunk_map = fallback_chunker.chunk(
            tokens=context_input_ids,
            query_embedding=query_embedding,
        )
        used_paragraph_fallback = True

    offline_chunks: list[OfflineChunkRecord] = []
    for chunk_id in sorted(runtime_chunk_map):
        meta = runtime_chunk_map[chunk_id]
        chunk_text = tokenizer.decode(
            context_input_ids[meta.token_start:meta.token_end_real],
            skip_special_tokens=True,
        )
        offline_chunks.append(
            OfflineChunkRecord(
                chunk_id=meta.chunk_id,
                doc_id=meta.doc_id,
                text=chunk_text,
                retrieval_score=float(meta.retrieval_score),
                context_relative_start=meta.token_start,
                context_relative_end=meta.token_end_real,
                prompt_relative_start=prompt_result.context_token_offset + meta.token_start,
                prompt_relative_end=prompt_result.context_token_offset + meta.token_end_real,
                token_end_real=meta.token_end_real,
                token_end_block_aligned=meta.token_end,
            )
        )

    _validate_chunk_order(offline_chunks)

    effective_strategy = "fixed" if used_paragraph_fallback else strategy

    return ChunkedExample(
        example_id=example.example_id,
        dataset=example.dataset,
        source_split=example.source_split,
        source_file=example.source_file,
        strategy=effective_strategy,
        prompt=prompt_result.prompt,
        input_ids=prompt_result.input_ids,
        context_token_offset=prompt_result.context_token_offset,
        total_context_tokens=prompt_result.total_context_tokens,
        runtime_chunk_map=runtime_chunk_map,
        offline_chunks=offline_chunks,
        chunker_metadata={
            "requested_strategy": strategy,
            "chunking_strategy": effective_strategy,
            "embedding_model": embed_model_name,
            "similarity_metric": SIMILARITY_METRIC,
            "retrieval_score_normalization_rule": RETRIEVAL_SCORE_NORMALIZATION,
            "fixed_window_size": fixed_window_size,
            "overlap_size": overlap,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "title_merged_with_text": merge_titles,
        },
        prompt_template_version=PROMPT_TEMPLATE_VERSION,
        schema_version=SCHEMA_VERSION,
    )


def write_chunked_examples_jsonl(
    chunked_examples: Iterable[ChunkedExample],
    output_path: Path = CHUNKED_EXAMPLES_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for chunked_example in chunked_examples:
            f.write(json.dumps(_serialize_chunked_example(chunked_example), sort_keys=True) + "\n")


def write_chunking_debug_artifact(
    chunked_example: ChunkedExample,
    original_example: OfflineExample,
    output_path: Path = CHUNKING_DEBUG_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "stage": CHUNKING_STAGE,
        "example_id": chunked_example.example_id,
        "dataset": chunked_example.dataset,
        "raw_retrieved_contexts": [asdict(context) for context in original_example.contexts],
        "prompt_text": chunked_example.prompt,
        "tokenized_prompt": chunked_example.input_ids,
        "chunk_texts": [chunk.text for chunk in chunked_example.offline_chunks],
        "context_relative_spans": [
            [chunk.context_relative_start, chunk.context_relative_end]
            for chunk in chunked_example.offline_chunks
        ],
        "prompt_relative_spans": [
            [chunk.prompt_relative_start, chunk.prompt_relative_end]
            for chunk in chunked_example.offline_chunks
        ],
        "chunker_metadata": chunked_example.chunker_metadata,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def update_run_config_for_chunking(
    *,
    run_config_path: Path,
    strategies: list[str],
    tokenizer_name: str,
    embed_model_name: str,
    fixed_window_size: int,
    overlap: int,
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
            "chunking_strategy": strategies,
            "tokenizer_name": tokenizer_name,
            "embedding_model_name": embed_model_name,
            "retrieval_score_normalization_rule": RETRIEVAL_SCORE_NORMALIZATION,
            "similarity_metric": SIMILARITY_METRIC,
            "fixed_window_size": fixed_window_size,
            "overlap_size": overlap,
        }
    )
    run_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def prepare_chunked_examples(
    *,
    examples: list[OfflineExample],
    tokenizer,
    embed_model: Any = DEFAULT_EMBED_MODEL_NAME,
    strategies: Iterable[str] = DEFAULT_CHUNK_STRATEGIES,
    output_path: Path = CHUNKED_EXAMPLES_PATH,
    failures_path: Path = FAILURES_PATH,
    debug_output_path: Path = CHUNKING_DEBUG_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
    fixed_window_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    merge_titles: bool = True,
) -> list[ChunkedExample]:
    """Chunk normalized examples across the requested strategies."""
    chunked_examples: list[ChunkedExample] = []
    strategies_list = list(strategies)
    tokenizer_name = getattr(tokenizer, "name_or_path", tokenizer.__class__.__name__)
    embed_model_name = (
        embed_model
        if isinstance(embed_model, str)
        else getattr(embed_model, "model_name", embed_model.__class__.__name__)
    )

    try:
        from tqdm import tqdm
        example_iter = tqdm(examples, desc="Chunking", unit="ex")
    except ImportError:
        example_iter = examples  # type: ignore[assignment]

    for example in example_iter:
        for strategy in strategies_list:
            if hasattr(example_iter, "set_postfix"):
                example_iter.set_postfix(strategy=strategy)
            try:
                chunked_example = semantic_chunk_offline(
                    example=example,
                    strategy=strategy,
                    tokenizer=tokenizer,
                    embed_model=embed_model,
                    fixed_window_size=fixed_window_size,
                    overlap=overlap,
                    merge_titles=merge_titles,
                )
            except Exception as exc:  # noqa: BLE001
                _append_failure(
                    failures_path,
                    example=example,
                    strategy=strategy,
                    reason=str(exc),
                )
                continue
            chunked_examples.append(chunked_example)

    write_chunked_examples_jsonl(chunked_examples, output_path=output_path)
    if chunked_examples:
        first_example = next(
            example for example in examples if example.example_id == chunked_examples[0].example_id
        )
        write_chunking_debug_artifact(
            chunked_examples[0],
            first_example,
            output_path=debug_output_path,
        )
    update_run_config_for_chunking(
        run_config_path=run_config_path,
        strategies=strategies_list,
        tokenizer_name=tokenizer_name,
        embed_model_name=embed_model_name,
        fixed_window_size=fixed_window_size,
        overlap=overlap,
    )
    return chunked_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline chunking on normalized SACKV examples."
    )
    parser.add_argument(
        "--examples-path",
        type=Path,
        default=EXAMPLES_PATH,
        help="Input JSONL of normalized offline examples.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=CHUNKED_EXAMPLES_PATH,
        help="Output JSONL for chunked examples.",
    )
    parser.add_argument(
        "--debug-output-path",
        type=Path,
        default=CHUNKING_DEBUG_PATH,
        help="Debug artifact path for one sample chunked example.",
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
    parser.add_argument(
        "--strategy",
        action="append",
        choices=list(DEFAULT_CHUNK_STRATEGIES),
        help="Chunking strategy to run. Repeat to run multiple. Defaults to all.",
    )
    parser.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL_NAME,
        help="Embedding model name or identifier for retrieval_score.",
    )
    parser.add_argument(
        "--tokenizer-name",
        default=None,
        help="Tokenizer name. Falls back to `run_config.json` if omitted.",
    )
    parser.add_argument(
        "--fixed-window-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Fixed-strategy window size in tokens.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Chunk overlap in tokens. Only overlap=0 is currently supported.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    examples = _load_examples_jsonl(args.examples_path)
    tokenizer_name = args.tokenizer_name
    if args.run_config_path.exists():
        tokenizer_name = tokenizer_name or json.loads(
            args.run_config_path.read_text()
        ).get("tokenizer_name")
    if tokenizer_name is None:
        raise ValueError(
            "run_config.json must define `tokenizer_name` before offline chunking can run."
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    prepare_chunked_examples(
        examples=examples,
        tokenizer=tokenizer,
        embed_model=args.embed_model,
        strategies=args.strategy or DEFAULT_CHUNK_STRATEGIES,
        output_path=args.output_path,
        failures_path=args.failures_path,
        debug_output_path=args.debug_output_path,
        run_config_path=args.run_config_path,
        fixed_window_size=args.fixed_window_size,
        overlap=args.overlap,
    )


if __name__ == "__main__":
    main()
