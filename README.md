# SACKV — Semantic-Aware Chunk-Level KV Eviction

**CS598 GenAI Systems — UIUC — Spring 2026**

A minimal fork of vLLM v0.18.0 that adds semantic chunk-level KV cache eviction for RAG workloads. Instead of evicting individual KV blocks, SACKV groups blocks into semantically meaningful chunks and evicts whole chunks based on retrieval relevance, attention signal, and recency.

---

## What Was Implemented (P1 — Semantic Chunker)

P1 owns the data structures and chunking logic that every other component depends on. Everything below was added to this fork — none of it existed in upstream vLLM.

### Data Structures — `vllm/v1/core/kv_cache_utils.py`

Two additions at the bottom of the existing file:

**`ChunkMeta`** — metadata for a single chunk, created at ingestion and mutated during decode:

| Field | Type | Description |
|---|---|---|
| `chunk_id` | `int` | Unique ID within the request |
| `token_start` | `int` | First token index in the context |
| `token_end` | `int` | Block-aligned end (ceil to 16) — KV block boundary |
| `token_end_real` | `int` | Actual last token — P2 slices attention mask here |
| `doc_id` | `str` | Source document identifier |
| `retrieval_score` | `float` | Cosine similarity to query embedding, computed once at ingestion |
| `recent_attention` | `float` | EMA of attention weight — **P2 updates this every decode step** |
| `decode_recency` | `int` | Monotonic counter of last decode step seen — **P2 updates this** |
| `chunk_length` | `int` | `token_end_real - token_start` |
| `position_in_ctx` | `float` | Normalized position in context `[0, 1]` |
| `blocks` | `List[int]` | KV block IDs belonging to this chunk — **P4 populates this** |

**`ChunkMap`** — `Dict[int, ChunkMeta]`, keyed by `chunk_id`. This is the shared interface between all team components.

**`KVCacheBlock.chunk_id`** — added `chunk_id: Optional[int] = None` to the existing `KVCacheBlock` dataclass.
- `None` = system prompt or query tokens — always resident, never evicted
- `int` = context chunk token — eviction candidate managed by P4

---

### SemanticChunker — `vllm/sackv/chunker.py`

Called **once per request** at ingestion time, before prefill. Receives the tokenized RAG context (system prompt and query stripped by the caller) and returns a fully populated `ChunkMap`.

**Three strategies:**

| Strategy | Use case | How it splits |
|---|---|---|
| `"paragraph"` | Primary (paper baseline) | Decode tokens → split on `\n\n` → merge short paragraphs (< 50 tokens) |
| `"retrieval"` | Ablation — passage-aligned | Use `doc_boundaries` passed in directly, one chunk per retrieved document |
| `"fixed"` | Control baseline | Fixed sliding window (default 256 tokens) |

**`_build_chunk_map`** — shared post-processing run after any strategy:
1. Round each chunk's end up to the nearest multiple of `block_size` (16) → `token_end`
2. Embed the chunk text with MiniLM (`all-MiniLM-L6-v2`)
3. Compute `retrieval_score = cosine_sim(chunk_embedding, query_embedding)`
4. Populate all `ChunkMeta` fields; initialize `recent_attention=0.0`, `decode_recency=0`, `blocks=[]`

MiniLM is **lazy-initialized** — the model loads only when `chunker.embedder` is first accessed, so importing the module never triggers a download.

---

### Tests — `tests/sackv/`

| File | What it tests |
|---|---|
| `test_data_structures.py` | `ChunkMeta` instantiation, `ChunkMap` lookup, mutable fields, `KVCacheBlock.chunk_id` |
| `test_chunker.py` | `_build_chunk_map` invariants, fixed strategy, retrieval strategy, paragraph strategy |

All 20 tests run **without a GPU** — MiniLM and the HF tokenizer are mocked. All pass on the vLLM fork.

---

### Smoke Test — `offline/smoke_chunker.py`

Manual validation script that runs the chunker on real CacheBlend data and prints a formatted `ChunkMap` table. Use this to sanity-check before integrating with P2/P4.

---

## Setup

> These instructions work on Linux / WSL2. vLLM does not support Windows natively.

```bash
# 1. Clone the repo
git clone git@github.com:ktrikha2/sackv.git
cd sackv

# 2. Create a Python 3.12 virtual environment (use uv, not conda)
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc   # or restart your shell

uv venv --python 3.12
source .venv/bin/activate

# 3. Install vLLM (precompiled — no CUDA build needed for Python-only changes)
VLLM_USE_PRECOMPILED=1 uv pip install -e .

# 4. Install test and chunker dependencies
uv pip install pytest pytest-asyncio tblib sentence-transformers
```

---

## Running the Tests

```bash
# All P1 tests (no GPU needed, all mocked)
pytest tests/sackv/ -v

# Specific test file
pytest tests/sackv/test_chunker.py -v
pytest tests/sackv/test_data_structures.py -v
```

Expected output: **20 passed**.

---

## Running the Smoke Test

```bash
# Download the CacheBlend musique dataset
mkdir -p offline/data
curl -L "https://raw.githubusercontent.com/YaoJiayi/CacheBlend/main/inputs/musique_s.json" \
  -o offline/data/musique_s.json

# Run smoke test (paragraph strategy — primary)
python offline/smoke_chunker.py \
  --data offline/data/musique_s.json \
  --strategy paragraph \
  --model bert-base-uncased      # swap for meta-llama/Meta-Llama-3-8B if you have HF access

# Fixed strategy (control baseline)
python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy fixed

# Retrieval strategy (passage-aligned)
python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy retrieval
```

The script prints a `ChunkMap` table and runs all validation assertions. It will exit non-zero if any invariant is violated.

---

## Integration Guide for Teammates

### P2 — Attention Aggregator

P2 receives the `ChunkMap` from P1 after prefill. At every decode step, P2 updates two fields on each `ChunkMeta` in-place:

```python
# After computing attention weights for this decode step:
chunk_meta.recent_attention = alpha * chunk_meta.recent_attention + (1 - alpha) * new_attention_weight
chunk_meta.decode_recency = current_step
```

P2 must also use `token_end_real` (not `token_end`) when slicing attention — `token_end` is padded to a block boundary and includes padding tokens.

```python
# Correct attention slice for chunk i:
attn_for_chunk = attention_weights[..., meta.token_start : meta.token_end_real]
```

Import path:
```python
from vllm.v1.core.kv_cache_utils import ChunkMeta, ChunkMap
```

---

### P4 — Eviction Policy

P4 receives the `ChunkMap` and the list of `KVCacheBlock` objects. P4's job:

1. **Assign blocks to chunks** — set `block.chunk_id = chunk_id` for each block after prefill. Also populate `chunk_meta.blocks` with the block IDs.
2. **Score chunks for eviction** — combine P1's `retrieval_score` with P2's `recent_attention` and `decode_recency` to rank eviction candidates.
3. **Evict** — when memory pressure hits, delete the lowest-scored chunk from the `ChunkMap` and free its blocks.

Key contract:
- `block.chunk_id = None` → **never evict** (system prompt / query)
- `block.chunk_id = int` → eviction candidate

```python
from vllm.v1.core.kv_cache_utils import ChunkMeta, ChunkMap, KVCacheBlock

# Assign blocks to a chunk after prefill:
for block_id in block_ids_for_chunk:
    kv_blocks[block_id].chunk_id = chunk_meta.chunk_id
    chunk_meta.blocks.append(block_id)

# Evict lowest-scoring chunk:
worst = min(chunk_map.values(), key=your_score_fn)
for block_id in worst.blocks:
    kv_blocks[block_id].chunk_id = None  # mark free
free_blocks(worst.blocks)
del chunk_map[worst.chunk_id]
```

---

### P3 — Retrieval Model Training

P1's `retrieval_score` is computed using `all-MiniLM-L6-v2` by default. P3 can swap in a fine-tuned model by passing a different `embed_model` path to `SemanticChunker`:

```python
chunker = SemanticChunker(
    tokenizer=tokenizer,
    strategy="paragraph",
    embed_model="/path/to/p3-finetuned-model",  # HF local path or repo ID
)
```

The chunker's `embedder` property handles lazy loading — no other changes needed.

---

## Repository Structure (P1 additions only)

```
vllm/
  v1/core/kv_cache_utils.py   # ChunkMeta, ChunkMap, KVCacheBlock.chunk_id (added at bottom)
  sackv/
    __init__.py
    chunker.py                # SemanticChunker — all three strategies + _build_chunk_map

tests/
  sackv/
    __init__.py
    test_data_structures.py   # 5 tests for ChunkMeta / KVCacheBlock
    test_chunker.py           # 15 tests for SemanticChunker strategies

offline/
  smoke_chunker.py            # Manual smoke test on CacheBlend data
  data/                       # (gitignored) local dataset files
```


