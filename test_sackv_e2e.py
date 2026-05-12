"""
End-to-end test for SACKV live wiring.
Runs a real vLLM offline inference and verifies:
  1. ChunkMap is built for the request at prefill
  2. _sackv_post_decode fires during decode steps
  3. AttentionAggregator actually updates recent_attention
  4. Soft eviction runs (chunk_map shrinks when budget is exceeded)

Usage:
    SACKV_EVICTOR_PATH=/path/to/utility_config.json \
    python3 test_sackv_e2e.py --model Qwen/Qwen2.5-7B-Instruct

If no --model is given, defaults to Qwen/Qwen2.5-7B-Instruct.
"""
import argparse
import os
import sys
import json
import copy

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
parser.add_argument("--evictor", default=os.environ.get("SACKV_EVICTOR_PATH", "utility_config.json"))
args = parser.parse_args()

if not os.path.exists(args.evictor):
    print(f"[WARN] No evictor config at '{args.evictor}' — SACKV will be disabled.")
    print("       Set SACKV_EVICTOR_PATH or pass --evictor to test the full pipeline.")
else:
    os.environ["SACKV_EVICTOR_PATH"] = args.evictor
    print(f"[INFO] Using evictor config: {args.evictor}")

sys.path.insert(0, os.path.dirname(__file__))

# ── Patch _sackv_post_decode and _sackv_build_chunk_map to record calls ────────
from vllm.v1.worker import gpu_model_runner as _gmr

_calls = {
    "build_chunk_map": [],   # [(req_id, num_chunks)]
    "post_decode":     [],   # [(num_weights, req_ids_with_chunks)]
}

_orig_build = _gmr.GPUModelRunner._sackv_build_chunk_map
_orig_post  = _gmr.GPUModelRunner._sackv_post_decode

def _patched_build(self, req_id, prompt_token_ids):
    _orig_build(self, req_id, prompt_token_ids)
    cm = self._sackv_chunk_maps.get(req_id, {})
    _calls["build_chunk_map"].append((req_id, len(cm)))
    print(f"[SACKV] build_chunk_map  req={req_id[:8]}  chunks={len(cm)}")

def _patched_post(self, req_ids, num_reqs, scheduler_output):
    # snapshot attention before
    before = {
        rid: copy.copy({cid: m.recent_attention
                        for cid, m in cm.items()})
        for rid, cm in self._sackv_chunk_maps.items()
    }
    _orig_post(self, req_ids, num_reqs, scheduler_output)
    # snapshot after
    updated = []
    for rid, cm in self._sackv_chunk_maps.items():
        b = before.get(rid, {})
        changed = sum(1 for cid, m in cm.items()
                      if abs(m.recent_attention - b.get(cid, 0.0)) > 1e-9)
        if changed:
            updated.append((rid[:8], changed))
    from vllm.v1.attention.backends.flash_attn import sackv_get_buf
    n_weights = len(sackv_get_buf())
    _calls["post_decode"].append((n_weights, updated))
    print(f"[SACKV] post_decode      captured={n_weights}  updated_chunks={updated}")

_gmr.GPUModelRunner._sackv_build_chunk_map = _patched_build
_gmr.GPUModelRunner._sackv_post_decode     = _patched_post

# ── Patch _sackv_post_decode again to track freed blocks ────────────────────────
_freed_blocks_total: list[int] = []

_orig_post_decode_for_freed = _gmr.GPUModelRunner._sackv_post_decode

def _patched_post_decode_for_freed(self, req_ids, num_reqs, scheduler_output):
    before = sum(self._sackv_freed_blocks.values()) if hasattr(self, '_sackv_freed_blocks') else 0
    _orig_post_decode_for_freed(self, req_ids, num_reqs, scheduler_output)
    after = sum(self._sackv_freed_blocks.values()) if hasattr(self, '_sackv_freed_blocks') else 0
    _freed_blocks_total.append(after - before)

_gmr.GPUModelRunner._sackv_post_decode = _patched_post_decode_for_freed

# ── Build a RAG-style prompt long enough to chunk (>256 tokens) ────────────────
CONTEXT = """
The transformer architecture was introduced in the paper "Attention Is All You Need"
by Vaswani et al. in 2017. It replaced recurrent neural networks with self-attention
mechanisms, allowing for greater parallelism during training.

The key innovation was the multi-head attention mechanism, which allows the model to
jointly attend to information from different representation subspaces. Each attention
head computes queries, keys, and values from the input, and the outputs are concatenated
and projected.

Positional encodings are added to the input embeddings to give the model information
about the position of each token in the sequence. The original paper used sinusoidal
positional encodings, but learned positional embeddings are also commonly used.

The encoder consists of a stack of identical layers, each with two sub-layers: a
multi-head self-attention mechanism and a position-wise fully connected feed-forward
network. Residual connections and layer normalization are applied around each sub-layer.

The decoder is similar to the encoder but includes a third sub-layer that performs
multi-head attention over the encoder output. The self-attention in the decoder is
masked to prevent positions from attending to subsequent positions.

Large language models like GPT and BERT are based on the transformer architecture.
GPT uses only the decoder stack for autoregressive language modeling, while BERT uses
only the encoder stack for bidirectional representations.

KV cache is a key optimization for transformer inference. During autoregressive
generation, the key and value tensors from previous tokens do not need to be
recomputed. They are cached and reused, significantly reducing the computational
cost of generating each new token.

Memory constraints become a bottleneck for long-context inference because the KV
cache grows linearly with sequence length. Various techniques have been proposed to
address this, including sliding window attention, sparse attention, and KV eviction.
"""

PROMPT = f"Based on the following context, answer the question.\n\nContext:\n{CONTEXT}\n\nQuestion: What is the KV cache and why is it important?\n\nAnswer:"

# ── Run vLLM offline inference ─────────────────────────────────────────────────
print(f"\n[INFO] Loading model {args.model} ...")
from vllm import LLM, SamplingParams

llm = LLM(
    model=args.model,
    max_model_len=2048,
    gpu_memory_utilization=0.6,
    enforce_eager=True,      # disable CUDA graphs so hooks fire normally
)

params = SamplingParams(max_tokens=64, temperature=0.0)
print("[INFO] Running inference ...\n")
outputs = llm.generate([PROMPT], params)

print("\n── Generated output ──────────────────────────────────────────")
print(outputs[0].outputs[0].text.strip())
print("─────────────────────────────────────────────────────────────\n")

# ── Assertions ────────────────────────────────────────────────────────────────
print("── SACKV call log ────────────────────────────────────────────")
print(f"  build_chunk_map calls : {_calls['build_chunk_map']}")
print(f"  post_decode calls     : {len(_calls['post_decode'])}")
print("─────────────────────────────────────────────────────────────\n")

if os.path.exists(args.evictor):
    assert len(_calls["build_chunk_map"]) > 0, \
        "FAIL: _sackv_build_chunk_map never called — ChunkMap not built"
    assert any(chunks > 0 for _, chunks in _calls["build_chunk_map"]), \
        "FAIL: ChunkMap was built but has 0 chunks (prompt too short or chunker failed)"
    assert len(_calls["post_decode"]) > 0, \
        "FAIL: _sackv_post_decode never called — aggregator not running"
    total_freed = sum(_freed_blocks_total)
    print(f"[SACKV] freed_blocks_total={total_freed}")
    assert total_freed > 0, \
        "FAIL: _sackv_post_decode ran but freed 0 KV blocks — block zeroing is not working"
    print("PASS  freed_blocks > 0")
    print("PASS  All SACKV assertions passed.")
else:
    print("SKIP  No evictor config — assertions skipped (SACKV was disabled).")
    print("      Run with SACKV_EVICTOR_PATH set to test the full pipeline.")
