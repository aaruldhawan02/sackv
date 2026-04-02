"""Smoke test: run SemanticChunker on real CacheBlend examples.

Usage:
    python offline/smoke_chunker.py --data offline/data/musique_s.json
    python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy fixed
    python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy retrieval
    python offline/smoke_chunker.py --data offline/data/musique_s.json --num-examples 5

Default tokenizer is gpt2 (public, no auth required).
For Llama tokenizer fidelity: --model meta-llama/Meta-Llama-3-8B
  (requires HF account with Meta license accepted + huggingface-cli login)

Requires: sentence-transformers, transformers
"""
import argparse
import json
import logging
import sys

import numpy as np

# Suppress "sequence length exceeded" warnings from short-context tokenizers (gpt2, bert)
logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

# Add repo root to path so vllm.sackv is importable without pip install -e .
sys.path.insert(0, ".")

from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

from vllm.sackv.chunker import SemanticChunker


def _run_one(example, args, tokenizer, embed_model):
    """Chunk one example and validate. Returns (passed, n_chunks, ctx_len, errors)."""
    question = example.get("question", example.get("query", ""))
    paragraphs = example.get("ctxs", example.get("paragraphs", example.get("passages", [])))

    context_parts = []
    doc_boundaries = []
    doc_ids = []
    offset = 0

    for i, p in enumerate(paragraphs):
        text = p.get("text", p.get("content", ""))
        title = p.get("title", "") or p.get("id", "") or f"doc_{i}"
        toks = tokenizer.encode(text, add_special_tokens=False)
        context_parts.append(text)
        doc_boundaries.append((offset, offset + len(toks)))
        doc_ids.append(title)
        offset += len(toks)

    context = "\n\n".join(context_parts)
    context_tokens = tokenizer.encode(context, add_special_tokens=False)

    query_embedding = embed_model.encode(question)
    query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)

    chunker = SemanticChunker(
        tokenizer=tokenizer,
        strategy=args.strategy,
        block_size=16,
        embed_model=args.embed_model,
    )
    chunk_map = chunker.chunk(
        tokens=context_tokens,
        query_embedding=query_embedding,
        doc_boundaries=doc_boundaries if args.strategy == "retrieval" else None,
        doc_ids=doc_ids if args.strategy == "retrieval" else None,
    )

    errors = []
    for meta in chunk_map.values():
        if meta.token_end % 16 != 0:
            errors.append(f"  chunk {meta.chunk_id}: token_end={meta.token_end} not block-aligned")
        if not (0.0 <= meta.retrieval_score <= 1.0):
            errors.append(f"  chunk {meta.chunk_id}: retrieval_score={meta.retrieval_score:.4f} out of [0,1]")
        if meta.chunk_length != meta.token_end_real - meta.token_start:
            errors.append(f"  chunk {meta.chunk_id}: chunk_length mismatch")
        if meta.token_end_real > meta.token_end:
            errors.append(f"  chunk {meta.chunk_id}: token_end_real > token_end")
        if meta.recent_attention != 0.0:
            errors.append(f"  chunk {meta.chunk_id}: recent_attention not initialized to 0.0")
        if meta.decode_recency != 0:
            errors.append(f"  chunk {meta.chunk_id}: decode_recency not initialized to 0")
        if meta.blocks != []:
            errors.append(f"  chunk {meta.chunk_id}: blocks not empty on fresh ChunkMeta")

    metas = sorted(chunk_map.values(), key=lambda m: m.token_start)
    if metas and metas[0].token_start != 0:
        errors.append(f"  first chunk starts at {metas[0].token_start}, expected 0")
    for i in range(len(metas) - 1):
        if metas[i].token_end_real != metas[i + 1].token_start:
            errors.append(
                f"  gap/overlap: chunk {metas[i].chunk_id} end_real={metas[i].token_end_real}"
                f" vs chunk {metas[i+1].chunk_id} start={metas[i+1].token_start}"
            )

    return chunk_map, context_tokens, errors


def _print_table(chunk_map):
    print(f"\nChunkMap ({len(chunk_map)} chunks):")
    print(f"{'ID':>4}  {'start':>6}  {'end_real':>8}  {'end_blk':>7}  {'len':>5}  {'score':>6}  doc_id")
    print("-" * 70)
    for cid, meta in sorted(chunk_map.items()):
        print(
            f"{cid:>4}  {meta.token_start:>6}  {meta.token_end_real:>8}  "
            f"{meta.token_end:>7}  {meta.chunk_length:>5}  {meta.retrieval_score:>6.3f}  "
            f"{meta.doc_id[:30]}"
        )


def main():
    parser = argparse.ArgumentParser(description="Smoke test SemanticChunker on CacheBlend data")
    parser.add_argument("--data", required=True, help="Path to musique_s.json")
    parser.add_argument(
        "--strategy",
        default="paragraph",
        choices=["fixed", "retrieval", "paragraph"],
        help="Chunking strategy (default: paragraph)",
    )
    parser.add_argument(
        "--model",
        default="gpt2",
        help="HuggingFace tokenizer (default: gpt2, no auth needed; "
             "use meta-llama/Meta-Llama-3-8B for production fidelity)",
    )
    parser.add_argument(
        "--embed-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model for retrieval_score",
    )
    parser.add_argument(
        "--example-idx",
        type=int,
        default=0,
        help="Dataset index to start from (default: 0)",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=1,
        help="Number of consecutive examples to test (default: 1)",
    )
    args = parser.parse_args()

    print(f"Loading data from {args.data}...")
    with open(args.data) as f:
        examples = json.load(f)

    end_idx = args.example_idx + args.num_examples
    if end_idx > len(examples):
        print(f"ERROR: requested [{args.example_idx}, {end_idx}) but dataset has {len(examples)} examples")
        sys.exit(1)

    selected = examples[args.example_idx:end_idx]
    print(f"Testing {len(selected)} example(s) | strategy={args.strategy} | model={args.model}")

    print(f"\nLoading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"Loading embed model: {args.embed_model}")
    embed_model = SentenceTransformer(args.embed_model)

    passed_count = 0
    for i, example in enumerate(selected):
        global_idx = args.example_idx + i
        question = example.get("question", example.get("query", ""))
        q_short = question[:70] + ("..." if len(question) > 70 else "")

        chunk_map, context_tokens, errors = _run_one(example, args, tokenizer, embed_model)

        status = "✅ PASSED" if not errors else "❌ FAILED"
        detail = f"idx={global_idx}  {len(context_tokens):>6} tok  {len(chunk_map):>3} chunks  \"{q_short}\""
        print(f"\n{status}  {detail}")

        if not errors:
            passed_count += 1
        else:
            for e in errors:
                print(e)

        # Full table only in single-example mode (avoids wall of text for --num-examples)
        if args.num_examples == 1:
            _print_table(chunk_map)

    print(f"\n{'='*70}")
    print(f"Results: {passed_count}/{len(selected)} passed  |  strategy={args.strategy}  |  model={args.model}")

    if passed_count < len(selected):
        sys.exit(1)


if __name__ == "__main__":
    main()
