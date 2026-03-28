"""Smoke test: run SemanticChunker on one real CacheBlend example.

Usage (on CloudLab node or WSL2 with MiniLM available):
    python offline/smoke_chunker.py --data path/to/musique_s.json
    python offline/smoke_chunker.py --data path/to/musique_s.json --strategy fixed
    python offline/smoke_chunker.py --data path/to/musique_s.json --strategy retrieval

Prints the ChunkMap for the first example and validates basic properties.
Requires: sentence-transformers, transformers installed in the environment.
"""
import argparse
import json
import sys

import numpy as np

# Add repo root to path so vllm.sackv is importable without pip install -e .
sys.path.insert(0, ".")

from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

from vllm.sackv.chunker import SemanticChunker


def main():
    parser = argparse.ArgumentParser(description="Smoke test SemanticChunker on CacheBlend data")
    parser.add_argument("--data", required=True, help="Path to musique_s.json or wikimqa JSON")
    parser.add_argument(
        "--strategy",
        default="paragraph",
        choices=["fixed", "retrieval", "paragraph"],
        help="Chunking strategy to test (default: paragraph)",
    )
    parser.add_argument(
        "--model",
        default="meta-llama/Llama-3-8B",
        help="HuggingFace tokenizer model name (default: meta-llama/Llama-3-8B)",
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
        help="Index of example to use from the dataset (default: 0)",
    )
    args = parser.parse_args()

    # ── Load data ────────────────────────────────────────────────────────────
    print(f"Loading data from {args.data}...")
    with open(args.data) as f:
        examples = json.load(f)

    if args.example_idx >= len(examples):
        print(f"ERROR: example_idx={args.example_idx} but dataset has {len(examples)} examples")
        sys.exit(1)

    example = examples[args.example_idx]
    question = example.get("question", example.get("query", ""))
    paragraphs = example.get("ctxs", example.get("paragraphs", example.get("passages", [])))

    print(f"Query: {question[:100]}{'...' if len(question) > 100 else ''}")
    print(f"Passages: {len(paragraphs)}")

    # ── Load tokenizer + embed model ─────────────────────────────────────────
    print(f"\nLoading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"Loading embed model: {args.embed_model}")
    embed_model = SentenceTransformer(args.embed_model)

    # ── Build RAG context ────────────────────────────────────────────────────
    context_parts = []
    doc_boundaries = []
    doc_ids = []
    offset = 0

    for i, p in enumerate(paragraphs):
        text = p.get("text", p.get("content", ""))
        title = p.get("title", p.get("id", f"doc_{i}"))
        toks = tokenizer.encode(text, add_special_tokens=False)
        context_parts.append(text)
        doc_boundaries.append((offset, offset + len(toks)))
        doc_ids.append(title)
        offset += len(toks)

    context = "\n\n".join(context_parts)
    context_tokens = tokenizer.encode(context, add_special_tokens=False)
    print(f"Context length: {len(context_tokens)} tokens across {len(paragraphs)} passages")

    # ── Compute query embedding ──────────────────────────────────────────────
    query_embedding = embed_model.encode(question)
    query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)

    # ── Run chunker ──────────────────────────────────────────────────────────
    print(f"\nRunning SemanticChunker (strategy={args.strategy})...")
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

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\nChunkMap ({len(chunk_map)} chunks):")
    print(f"{'ID':>4}  {'start':>6}  {'end_real':>8}  {'end_blk':>7}  {'len':>5}  {'score':>6}  doc_id")
    print("-" * 70)
    for cid, meta in sorted(chunk_map.items()):
        print(
            f"{cid:>4}  {meta.token_start:>6}  {meta.token_end_real:>8}  "
            f"{meta.token_end:>7}  {meta.chunk_length:>5}  {meta.retrieval_score:>6.3f}  "
            f"{meta.doc_id[:30]}"
        )

    # ── Validate ──────────────────────────────────────────────────────────────
    print("\nValidating...")
    errors = []

    for meta in chunk_map.values():
        if meta.token_end % 16 != 0:
            errors.append(f"chunk {meta.chunk_id}: token_end={meta.token_end} not block-aligned")
        if not (0.0 <= meta.retrieval_score <= 1.0):
            errors.append(f"chunk {meta.chunk_id}: retrieval_score={meta.retrieval_score:.4f} out of [0,1]")
        if meta.chunk_length != meta.token_end_real - meta.token_start:
            errors.append(f"chunk {meta.chunk_id}: chunk_length mismatch")
        if meta.token_end_real > meta.token_end:
            errors.append(f"chunk {meta.chunk_id}: token_end_real > token_end")
        if meta.recent_attention != 0.0:
            errors.append(f"chunk {meta.chunk_id}: recent_attention not initialized to 0.0")
        if meta.decode_recency != 0:
            errors.append(f"chunk {meta.chunk_id}: decode_recency not initialized to 0")
        if meta.blocks != []:
            errors.append(f"chunk {meta.chunk_id}: blocks not empty on fresh ChunkMeta")

    # Check contiguity
    metas = sorted(chunk_map.values(), key=lambda m: m.token_start)
    if metas and metas[0].token_start != 0:
        errors.append(f"first chunk starts at {metas[0].token_start}, expected 0")
    for i in range(len(metas) - 1):
        if metas[i].token_end_real != metas[i + 1].token_start:
            errors.append(
                f"gap/overlap between chunk {metas[i].chunk_id} "
                f"(end_real={metas[i].token_end_real}) and "
                f"chunk {metas[i+1].chunk_id} (start={metas[i+1].token_start})"
            )

    if errors:
        print(f"\n❌ VALIDATION FAILED ({len(errors)} error(s)):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print(f"✅ All validation checks passed. ({len(chunk_map)} chunks, strategy={args.strategy})")


if __name__ == "__main__":
    main()
