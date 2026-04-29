# Professor Meeting — SACKV Progress Check
**Date:** April 3, 2026
**Project:** SACKV — Semantic-Aware Chunk-level KV Cache Eviction (CS598 GenAI Systems)

---

## What We've Implemented

### P1 — Semantic Chunker (`vllm/sackv/chunker.py`) ✅
- 3 chunking strategies:
  - **paragraph** — splits context on `\n\n`, merges fragments < 50 tokens
  - **retrieval-unit** — one chunk per retrieved document using doc boundaries
  - **fixed** — sliding window of 256 tokens (configurable)
- Chunk boundaries are block-aligned (ceil to nearest 16 tokens) to match vLLM's KV block size
- Each chunk gets a static retrieval score via cosine similarity with MiniLM-L6-v2
- Added `ChunkMeta` dataclass and `ChunkMap` type to vLLM's KV cache layer (`kv_cache_utils.py`)

### P3 — MLP Model + Offline Training Pipeline (`offline/`, `vllm/sackv/mlp_model.py`) ✅
- **MLP architecture:** 5→64→64→32→1 + sigmoid (~4,500 params, ~50KB on disk)
- **5 input features** (shared contract between offline training and runtime in `features.py`):
  | # | Feature | Source |
  |---|---------|--------|
  | 0 | `retrieval_score` | P1: cosine sim at chunk time |
  | 1 | `recent_attention` | P2: EMA of attention (λ=0.9) |
  | 2 | `decode_recency_norm` | P2: monotonic step counter |
  | 3 | `chunk_length_norm` | P1: static chunk size / 512 |
  | 4 | `position_in_ctx` | P1: token_start / total_tokens |
- **Full 5-stage offline pipeline:**
  1. Data prep — normalize MusiQue examples
  2. Chunking — run SemanticChunker (same code as runtime)
  3. Trace generation — GPT-2 forward passes, capture attention weights
  4. Labeling — binary label per chunk (1 = needed, 0 = evictable) based on attention
  5. Training — BCE loss, Adam lr=1e-3, early stopping patience=5, 80/20 train/val split
- Exports: `evictor.pt`, `evictor_meta.json`, `metrics.json`

### P4 — Evictor + Block Manager (`vllm/sackv/evictor.py`, `kv_cache_manager.py`) ✅
- `sackv_tag_blocks()` — maps KV blocks to chunk IDs after prefill
- `sackv_maybe_evict()` — called each decode step, fires when cache > 80% full, evicts down to 60%
- Eviction is **atomic per chunk** — all blocks in a chunk are freed together to preserve coherence
- 7 new CLI flags added to vLLM engine args with startup validation (`arg_utils.py`)

### Tests (`tests/sackv/`) ✅
- 11 test files, ~99 tests covering all components
- All passing with GPT-2 as default model

### What is NOT yet done
- **P2 (Attention Aggregator):** The fields `recent_attention` and `decode_recency` exist on `ChunkMeta` but the hook into vLLM's attention forward pass each decode step is not yet wired in. Currently these fields stay at 0.0, so features 1 and 2 are always zero during training traces too.
- **P5 (Evaluation):** No benchmarking yet against baseline vLLM.

---

## Offline Pipeline — How It Works

The goal is to teach a tiny MLP: **"will this chunk be needed to answer the question?"**

Labels are generated automatically by running GPT-2 and watching attention patterns — no human annotation needed.

**Per example:**
```
Question: "Where was Einstein born?"
Context:  [chunk 1: Einstein's childhood]
          [chunk 2: Random history paragraph]
          [chunk 3: Einstein's birthplace]

→ Run GPT-2, watch attention
→ chunk 1: attended to → label = 1 (keep)
→ chunk 2: ignored     → label = 0 (evict)
→ chunk 3: attended to → label = 1 (keep)

→ Build 5-feature vector per chunk
→ One training row per chunk
```

Dataset: `musique_s.json` — **150 MusiQue multi-hop QA examples**, each with multiple retrieved passages → produces hundreds of labeled chunk rows.

The MLP only sees the 5 numbers, never the raw text. Training takes seconds.

---

## Training Methodology — Leave-One-Out vs 5-Fold CV

### Why Leave-One-Out (LOO) is wrong here
LOO means training N separate models where N = number of examples. With 150 examples that is 150 training runs. LOO is only justified when the dataset is tiny (< 50 examples) and every example is too expensive to hold out. That is not our situation — labels are generated automatically and training is fast.

### What we are doing instead
**80/20 train/val split** (stratified by `example_id` so no example's chunks bleed across splits) for the smoke test and initial results.

### What we should report for the midterm
**5-fold cross-validation** split by `example_id`:
```
Fold 1:  train on examples [2,3,4,5] → validate on [1]  → F1, AUC
Fold 2:  train on examples [1,3,4,5] → validate on [2]  → F1, AUC
Fold 3:  train on examples [1,2,4,5] → validate on [3]  → F1, AUC
Fold 4:  train on examples [1,2,3,5] → validate on [4]  → F1, AUC
Fold 5:  train on examples [1,2,3,4] → validate on [5]  → F1, AUC
                                                           ↓ average
                                                    Reported performance
```
- 5 training runs total (not 150)
- Every example appears in validation exactly once
- More reliable performance estimate than a single 80/20 split
- Final deployed `evictor.pt` = best checkpoint across folds (or retrain on all data)

---

## CloudLab / Compute Plan

**Smoke test (today):** CloudLab `d7615` node at Utah — CPU only, GPT-2, 10 examples, ~20 min. Verifies end-to-end pipeline correctness.

**Full training run:** Need a GPU node. Targets (in priority order when available):
- `c4130` Wisconsin — 4x V100 16GB
- `r7525` Clemson — 2x V100S 32GB
- `d7525` Wisconsin — 1x A30 24GB

With a V100 + all 150 MusiQue examples, a full 5-fold training run should take under an hour.

**Note:** CloudLab does not have SLURM. Jobs are run directly via SSH on reserved bare-metal nodes. Use `tmux` to keep sessions alive across disconnects.

---

## Questions for Professor

1. **Label quality:** We are using attention weight magnitude as a proxy for "chunk is needed." Is this a valid signal, or does high attention not necessarily mean the chunk is required for correct generation?

2. **CV strategy:** Is 5-fold CV the right call given we only have 150 MusiQue examples and hundreds of chunk-level training rows? Or should we split at the chunk level rather than example level?

3. **P2 integration gap:** Features 1 and 2 (`recent_attention`, `decode_recency`) are always 0 during training traces right now because P2 is not wired in. Does this mean the MLP is being trained on incomplete features, and should we block training until P2 is integrated?

4. **Eval metrics for final benchmark:** What should we measure against baseline vLLM — latency, peak memory, answer quality (exact match / F1 on MusiQue answers)? How do we isolate the effect of chunk eviction from other variables?

5. **Scope check:** Is training on GPT-2 and evaluating on GPT-2 sufficient, or do we need to demonstrate on a larger model (e.g., LLaMA-3)?

---

## Midterm Report Outline

1. Problem statement — KV cache pressure in long-context RAG, why individual block eviction breaks semantic coherence
2. System architecture diagram — chunker → attention aggregator → evictor MLP → block manager, placement in vLLM decode loop
3. Implementation status table — P1 through P5 with completion status
4. Feature contract — the 5 features, motivation for each, how normalization is shared offline ↔ runtime
5. Training methodology — offline pipeline, label derivation from attention traces, 5-fold CV
6. Smoke test results — CloudLab run output: pipeline completion, precision/recall/F1 on 10 examples
7. Remaining work — P2 attention aggregator integration, full GPU training run, P5 benchmarking
8. Open questions — label validity, eval metrics, model scale
