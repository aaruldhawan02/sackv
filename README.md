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

# Paragraph strategy (primary) — uses gpt2 tokenizer by default, no auth needed
python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy paragraph

# Fixed strategy (control baseline)
python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy fixed

# Retrieval strategy (passage-aligned)
python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy retrieval

# Test multiple examples at once (any strategy)
python offline/smoke_chunker.py --data offline/data/musique_s.json --strategy paragraph --num-examples 5

# For Llama tokenizer fidelity (requires HF account + Meta license accepted)
python offline/smoke_chunker.py --data offline/data/musique_s.json --model meta-llama/Meta-Llama-3-8B
```

The script prints a `ChunkMap` table and runs all validation assertions. It exits non-zero if any invariant is violated. With `--num-examples N` it prints a per-example pass/fail summary instead of the full table.

---

## Offline Pipeline

The offline supervision/training pipeline now lives under `offline/`. The chunking step is implemented in [offline/chunk_pipeline.py](offline/chunk_pipeline.py), and it reuses the shared runtime chunker in `vllm/sackv/chunker.py` rather than maintaining a separate chunking implementation.

### Full Training Export

Run this to produce:

- `offline/output/examples.jsonl`
- `offline/output/chunked_examples.jsonl`
- `offline/output/traces.jsonl`
- `offline/output/labels.jsonl`
- `offline/output/evictor.pt`
- `offline/output/evictor_meta.json`

```bash
python -m offline.train_evictor all \
  --musique-path offline/data/musique_s.json \
  --sample-size 10 \
  --tokenizer-name distilgpt2 \
  --model-name distilgpt2 \
  --embed-model sentence-transformers/all-MiniLM-L6-v2 \
  --strategy retrieval
```

Notes:

- `wikimqa.json` is optional for the command above. If it exists under `offline/data/`, it will be picked up automatically by the dataset stage.
- The training stage requires at least 2 distinct `example_id` values because the split is done at the example level.
- `offline/output/*.jsonl` files checked into the working tree are placeholders created during implementation and tests. They stay effectively empty until you run the real pipeline command above with local data/models.

### One-Example Smoke Validation

This is the lightweight local smoke test for the offline pipeline contracts. It uses deterministic stubs and validates dataset prep, chunk offsets, trace generation, label completeness, and `evictor.pt` export/load.

```bash
.venv/bin/python -m unittest tests.sackv.test_offline_pipeline -v
```

### Ten-Example End-to-End Smoke Run

This is the smallest practical real-data run that exercises the full export path:

```bash
python -m offline.train_evictor all \
  --musique-path offline/data/musique_s.json \
  --sample-size 10 \
  --tokenizer-name distilgpt2 \
  --model-name distilgpt2 \
  --embed-model sentence-transformers/all-MiniLM-L6-v2 \
  --strategy retrieval
```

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

### P4 — Evictor + Block Manager

P4 ships three things teammates need to interact with: `sackv_tag_blocks` (call after prefill), `sackv_maybe_evict` (call end of every decode step), and the `SemanticEvictor` (instantiate once at startup).

#### Step 1 — Start the server with SACKV enabled

```bash
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B \
    --sackv-enabled \
    --sackv-evictor-path /path/to/evictor.pt \
    --sackv-chunk-strategy paragraph \
    --sackv-budget-threshold 0.80 \
    --sackv-eviction-target 0.60
```

If `--sackv-evictor-path` is missing or the file does not exist, startup fails immediately with a `ValueError` — it will not silently proceed.

#### Step 2 — Instantiate the evictor once at startup

```python
from vllm.sackv.evictor import SemanticEvictor

evictor = SemanticEvictor(evictor_path="/path/to/evictor.pt")
# Raises FileNotFoundError immediately if the file is missing.
# After this, evictor._model is frozen and in eval mode.
```

#### Step 3 — Tag blocks after prefill (once per request)

After vLLM's prefill allocates KV blocks for the RAG context portion of a request, call `sackv_tag_blocks`. Pass only the context blocks — system prompt and query blocks must be excluded by the caller.

```python
from vllm.v1.core.kv_cache_manager import KVCacheManager

KVCacheManager.sackv_tag_blocks(
    chunk_map=request.chunk_map,       # ChunkMap from P1's SemanticChunker
    context_blocks=context_kv_blocks,  # ordered KVCacheBlock list, RAG context only
    block_size=16,                     # must match vLLM's block size
)
# After this call:
#   block.chunk_id is set for every context block
#   chunk_meta.blocks is populated for every ChunkMeta
#   system prompt / query blocks are untouched (chunk_id stays None)
```

#### Step 4 — Run eviction end of every decode step (after P2)

This must be called **after** `AttentionAggregator.update()` has run for the current step. Calling it before P2 means the MLP scores stale attention signals.

```python
freed = kv_cache_manager.sackv_maybe_evict(
    request_chunk_maps=active_chunk_maps,  # {request_id: ChunkMap} for all active requests
    evictor=evictor,
    budget_threshold=0.80,
    eviction_target_frac=0.60,
)
# freed: number of KV blocks released this step (0 on most steps)
# ChunkMap entries for evicted chunks are deleted in-place —
# P2's aggregator must not reference them in the next step.
```

`active_chunk_maps` is a plain dict you maintain in the serving loop — add an entry when a request's prefill completes (after `sackv_tag_blocks`), remove the entry when a request finishes.

#### Key contracts

- `block.chunk_id = None` → **never evicted** (system prompt / query tokens)
- `block.chunk_id = int` → eviction candidate
- Chunks are **atomic** — `sackv_maybe_evict` always frees all blocks in a chunk or none. There are no partial evictions.
- The `ChunkMap` is mutated in-place on eviction. After `sackv_maybe_evict` returns, deleted chunk_ids are gone from the map permanently for that request.

#### Import paths

```python
from vllm.sackv.evictor import SemanticEvictor
from vllm.sackv.mlp_model import SACKVMlpModel          # P3 uses this for training
from vllm.v1.core.kv_cache_manager import KVCacheManager
```

---

### P2 — What You Need From P4

P2 does not call any P4 code directly. The only thing P2 needs to know:

**You must run before `sackv_maybe_evict` within each decode step.** P4's eviction reads `recent_attention` and `decode_recency` that you just wrote. If you run after eviction, P4 scores chunks on stale signals. If P4 runs before you, your aggregator will try to update a chunk that was already deleted from the ChunkMap.

The decode loop wiring must be:
```python
# 1. Attention forward pass
# 2. aggregator.update(attn_weights, chunk_map)   ← P2
# 3. kv_cache_manager.sackv_maybe_evict(...)      ← P4
```

The other thing to be aware of: after `sackv_maybe_evict` returns, some chunk_ids will be gone from the ChunkMap. At the start of the **next** decode step your aggregator will naturally skip them because it iterates over `chunk_map.items()` — no special handling needed on your end.

---

### P3 — What You Need From P4

P4 owns `vllm/sackv/mlp_model.py` and laid down the `SACKVMlpModel` architecture. **You must train this exact class** — do not define your own MLP. P4 loads `SACKVMlpModel` at inference time to reconstruct the model from your saved weights. If the architectures don't match, `load_state_dict` will throw a shape mismatch error.

```python
from vllm.sackv.mlp_model import SACKVMlpModel

model = SACKVMlpModel()
# ... train with binary cross-entropy ...
torch.save(model.state_dict(), "evictor.pt")
```

You also need to match P4's **exact feature normalization** — the same values P4 uses at inference time (in `evictor.py`). If you normalize differently during training, the MLP will score correctly on your training distribution but produce garbage at inference:

| Feature | How P4 normalizes at inference | You must do the same in training |
|---|---|---|
| `retrieval_score` | used as-is | used as-is |
| `recent_attention` | used as-is | used as-is |
| `decode_recency` | `min(decode_recency / 512, 1.0)` | same |
| `chunk_length` | `chunk_length / 512` | same |
| `position_in_ctx` | used as-is | used as-is |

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

### P5 — What You Need From P4

P5 needs P4's CLI flags to run any SACKV evaluation, and needs P3's `evictor.pt` to exist first. You cannot run ablations without both.

**Launching the server for evaluation:**

```bash
# SACKV enabled — primary condition
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B \
    --sackv-enabled \
    --sackv-evictor-path /path/to/evictor.pt \
    --sackv-chunk-strategy paragraph \
    --sackv-budget-threshold 0.80 \
    --sackv-eviction-target 0.60

# Baseline — SACKV disabled (no other flags needed)
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B
```

**Ablation sweep — vary these flags across runs:**

```bash
# Chunking strategy ablation
--sackv-chunk-strategy paragraph      # primary
--sackv-chunk-strategy retrieval-unit # ablation
--sackv-chunk-strategy fixed          # control baseline

# Budget threshold ablation
--sackv-budget-threshold 0.20
--sackv-budget-threshold 0.40
--sackv-budget-threshold 0.60
```

**Measuring eviction regret:** `sackv_maybe_evict` returns the number of blocks freed each step. To get per-chunk utility scores for eviction regret analysis, call `evictor.score_all(chunk_map)` directly before eviction fires — this gives you `{chunk_id: P(needed=1)}` so you can record the utility of whatever gets evicted.

```python
from vllm.sackv.evictor import SemanticEvictor

evictor = SemanticEvictor("/path/to/evictor.pt")
scores = evictor.score_all(chunk_map)  # {chunk_id: float}
```

---

---

## What Was Implemented (P4 — Evictor + Block Manager)

P4 owns the runtime eviction logic: scoring chunks with a frozen MLP, atomically freeing their KV blocks, tagging blocks after prefill, and the CLI flags that wire everything together.

### MLP Model Template — `vllm/sackv/mlp_model.py`

Defines `SACKVMlpModel` — the architecture P3 trains and P4 loads at inference time. **P3 owns this file and trains it; P4 must not change the architecture without coordinating with P3**, as any change invalidates the saved weights.

```
Input(5) → Linear(5→64) → ReLU → Linear(64→64) → ReLU → Linear(64→32) → ReLU → Linear(32→1) → Sigmoid
```

~4,500 parameters. Output is `P(needed=1)` — used directly as the utility score for chunk ranking.

**P3 saves weights with:**
```python
torch.save(model.state_dict(), "evictor.pt")
```

**P4 loads with:**
```python
model = SACKVMlpModel()
model.load_state_dict(torch.load("evictor.pt", weights_only=True))
model.eval()
```

---

### SemanticEvictor — `vllm/sackv/evictor.py`

Loaded once at server startup via `--sackv-evictor-path`. Called each decode step after P2's `AttentionAggregator` has updated `recent_attention` and `decode_recency` on every `ChunkMeta`.

**Key methods:**

| Method | Description |
|---|---|
| `__init__(evictor_path)` | Loads and validates `evictor.pt`. Raises `FileNotFoundError` immediately if missing. |
| `score_all(chunk_map)` | One batched forward pass → `{chunk_id: P(needed=1)}`. Higher = keep. |
| `select_candidates(chunk_map, eviction_target)` | Returns chunk_ids sorted ascending by utility. Selects fewest chunks to free `eviction_target` blocks. Chunks are atomic — never partially evicted. |

**Feature vector (all normalized to [0, 1]):**

| Index | Feature | Source |
|---|---|---|
| 0 | `retrieval_score` | P1 chunker — cosine_sim at ingestion |
| 1 | `recent_attention` | P2 aggregator — EMA (λ=0.9) |
| 2 | `decode_recency_norm` | P2 aggregator — `min(steps / 512, 1.0)` |
| 3 | `chunk_length_norm` | P1 chunker — `chunk_length / 512` |
| 4 | `position_in_ctx` | P1 chunker — `token_start / total_tokens` |

---

### KVCacheManager additions — `vllm/v1/core/kv_cache_manager.py`

Two new methods added to the existing `KVCacheManager` class:

**`sackv_tag_blocks(chunk_map, context_blocks, block_size)` — static method**

Called once after prefill completes. Tags each `KVCacheBlock` with its `chunk_id` and populates `chunk_meta.blocks`. Pass only the RAG context blocks — system prompt and query blocks are excluded by the caller and keep `chunk_id=None`.

```python
# After prefill, for each request:
KVCacheManager.sackv_tag_blocks(
    chunk_map=request.chunk_map,
    context_blocks=context_kv_blocks,   # RAG context blocks only
    block_size=16,
)
```

**`sackv_maybe_evict(request_chunk_maps, evictor, budget_threshold, eviction_target_frac)` — instance method**

Called at the end of each decode step, strictly after `AttentionAggregator.update()`. Checks global KV usage and runs per-request eviction if the budget threshold is exceeded.

```python
# End of each decode step (after P2's aggregator update):
freed = kv_cache_manager.sackv_maybe_evict(
    request_chunk_maps=active_chunk_maps,   # {request_id: ChunkMap}
    evictor=semantic_evictor,
    budget_threshold=0.80,
    eviction_target_frac=0.60,
)
```

Eviction logic:
1. Skip entirely if `self.usage <= budget_threshold`
2. For each request: `eviction_target = current_blocks - int(0.60 * current_blocks)`
3. Score all chunks via frozen MLP in one batch
4. Evict lowest-utility chunks atomically until target is met
5. Delete evicted chunk_ids from `ChunkMap` so P2 never references a freed chunk

**Execution order within each decode step (strictly enforced):**
1. Attention forward pass
2. `AttentionAggregator.update()` — P2 writes `recent_attention` + `decode_recency`
3. `sackv_maybe_evict()` — P4 reads those fields, may evict

---

### CLI Flags — `vllm/engine/arg_utils.py`

7 flags added to `EngineArgs` and the `add_cli_args` argument group:

| Flag | Type | Default | Description |
|---|---|---|---|
| `--sackv-enabled` | bool | `False` | Enable SACKV eviction |
| `--sackv-budget-threshold` | float | `0.80` | Global usage fraction that triggers eviction |
| `--sackv-eviction-target` | float | `0.60` | Per-request target fraction after eviction |
| `--sackv-chunk-strategy` | str | `paragraph` | `paragraph` / `retrieval-unit` / `fixed` |
| `--sackv-chunk-size` | int | `256` | Token window for fixed-size strategy only |
| `--sackv-evictor-path` | str | `None` | Path to `evictor.pt` — required if `--sackv-enabled` |
| `--sackv-ema-lambda` | float | `0.9` | EMA decay factor for `recent_attention` |

Startup validation in `__post_init__` raises `ValueError` immediately if `--sackv-enabled` is set but `--sackv-evictor-path` is missing or the file does not exist.

---

### Tests — `tests/sackv/test_evictor.py`

23 tests, all run **without a GPU** — the MLP and `torch.load` are bypassed entirely using `object.__new__`.

| Group | Tests | What they verify |
|---|---|---|
| `select_candidates` | 6 | Lowest utility evicted first, stops at target, overshoots on large chunks, empty/zero-target edge cases |
| K computation | 5 | `eviction_target = current_blocks - int(0.60 * current_blocks)` formula + edge cases, skip-below-threshold, fires-above-threshold |
| Atomicity | 2 | Evicted chunk_ids removed from ChunkMap; `evict_blocks` called with exactly those block IDs |
| Protected chunks | 3 | `sackv_tag_blocks` assigns correct chunk_ids, populates `meta.blocks`, unmatched blocks stay `chunk_id=None` |
| CLI validation | 5 | ValueError on missing path, ValueError on missing file, no error when disabled, no error with valid file, ValueError on bad strategy, correct defaults |

```bash
# P4 tests only
pytest tests/sackv/test_evictor.py -v

# All SACKV tests (P1 + P4)
pytest tests/sackv/ -v

# P1 tests only
pytest tests/sackv/ -v --ignore=tests/sackv/test_evictor.py
```

---

## Repository Structure

```
vllm/
  v1/core/
    kv_cache_utils.py         # ChunkMeta, ChunkMap, KVCacheBlock.chunk_id  [P1]
    kv_cache_manager.py       # + sackv_tag_blocks, sackv_maybe_evict        [P4]
  sackv/
    __init__.py
    chunker.py                # SemanticChunker — all 3 strategies           [P1]
    mlp_model.py              # SACKVMlpModel architecture template           [P3 owns / P4 uses]
    evictor.py                # SemanticEvictor — loads MLP, scores chunks   [P4]
  engine/
    arg_utils.py              # + 7 --sackv-* CLI flags + startup validation [P4]

tests/
  sackv/
    __init__.py
    test_data_structures.py   # 5 tests — ChunkMeta / KVCacheBlock           [P1]
    test_chunker.py           # 15 tests — SemanticChunker strategies        [P1]
    test_evictor.py           # 23 tests — evictor, block manager, CLI       [P4]

offline/
  smoke_chunker.py            # Manual smoke test on CacheBlend data         [P1]
  data/                       # (gitignored) local dataset files
```

