"""
SACKV end-to-end benchmark.

Runs 25 MuSiQue examples through vLLM twice — once with SACKV disabled,
once with SACKV enabled — and reports latency, peak GPU memory, freed KV
blocks, and substring match quality.

Usage:
    # With SACKV active (utility_config.json must exist):
    SACKV_EVICTOR_PATH=offline/output/utility_config.json \\
    python3 benchmark_sackv.py --model Qwen/Qwen2.5-7B-Instruct

    # Dry-run without GPU (skips vLLM, prints structure only):
    python3 benchmark_sackv.py --dry-run
"""
import argparse
import json
import os
import sys
import time
import math
from pathlib import Path


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument(
        "--evictor",
        default=os.environ.get("SACKV_EVICTOR_PATH", "offline/output/utility_config.json"),
    )
    p.add_argument("--n-examples", type=int, default=25)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--budget", type=float, default=0.30,
                   help="Eviction fraction (default 0.30 = 30%%)")
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--output", default="offline/output/benchmark_results.json")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.6,
                   help="Fraction of GPU memory to use (default 0.6). Lower if other "
                        "processes are occupying GPU memory.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print structure without running inference")
    return p.parse_args()


# ── Data loading ───────────────────────────────────────────────────────────────

def load_musique_prompts(n: int) -> list[tuple[str, str]]:
    """Return list of (prompt, gold_answer) from offline/data/musique_s.json."""
    data_path = Path("offline/data/musique_s.json")
    if not data_path.exists():
        raise FileNotFoundError(
            f"MuSiQue dataset not found at {data_path}. "
            "Run: bash run_full_pipeline.sh prepare-data"
        )
    raw = json.loads(data_path.read_text())
    examples = raw if isinstance(raw, list) else raw.get("data", [])
    results = []
    for ex in examples[:n]:
        question = ex.get("question", "")
        context_parts = []
        for ctx in ex.get("ctxs", ex.get("paragraphs", [])):
            context_parts.append(ctx.get("text", ctx.get("paragraph_text", "")))
        context = "\n\n".join(context_parts)
        answers = ex.get("answers", None)
        if isinstance(answers, list):
            answer = answers[0] if answers else ""
        else:
            answer = ex.get("answer", "")
        prompt = (
            f"Answer the question based on the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        results.append((prompt, answer))
    return results


# ── Quality metric ─────────────────────────────────────────────────────────────

def substring_match(generated: str, gold: str) -> float:
    """1.0 if gold answer string appears in generated text, else 0.0."""
    if not gold:
        return 0.0
    return 1.0 if gold.lower().strip() in generated.lower() else 0.0


# ── Freed-block tracker ────────────────────────────────────────────────────────

def make_freed_block_tracker() -> tuple[dict, str]:
    """
    Sets SACKV_STATS_PATH so the EngineCore subprocess writes freed block counts
    to a temp file. Returns (stats_dict, stats_path). Read stats_dict after
    generation by calling read_freed_block_stats(stats_dict, stats_path).
    """
    import tempfile
    stats_file = tempfile.NamedTemporaryFile(
        suffix=".json", delete=False, prefix="sackv_stats_"
    )
    stats_file.close()
    os.environ["SACKV_STATS_PATH"] = stats_file.name
    return {"freed_blocks": 0}, stats_file.name


def read_freed_block_stats(stats: dict, stats_path: str) -> None:
    """Read freed block count written by the EngineCore subprocess."""
    try:
        with open(stats_path) as f:
            data = json.load(f)
        stats["freed_blocks"] = data.get("freed_blocks", 0)
    except Exception:
        pass
    finally:
        try:
            os.unlink(stats_path)
        except Exception:
            pass
        os.environ.pop("SACKV_STATS_PATH", None)


# ── Theoretical memory calculation ────────────────────────────────────────────

def freed_blocks_to_mb(freed_blocks: int, llm) -> float:
    """Compute theoretical MB freed from model config (works across subprocess boundary)."""
    try:
        # vLLM v1: model/cache config lives under vllm_config
        vc = llm.llm_engine.vllm_config
        block_size = vc.cache_config.block_size
        hf = vc.model_config.hf_config
        n_layers = hf.num_hidden_layers
        n_kv = hf.num_key_value_heads
        head_dim = hf.hidden_size // hf.num_attention_heads
        bpb = 2 * block_size * n_kv * head_dim * 2 * n_layers  # K+V, bf16=2 bytes
        return freed_blocks * bpb / 1e6
    except Exception:
        pass
    # Hardcoded fallback for Qwen2.5-7B-Instruct:
    # 28 layers, 8 KV heads, 128 head_dim, block_size=16, bfloat16
    return freed_blocks * (2 * 16 * 8 * 128 * 2 * 28) / 1e6


# ── Single benchmark run ───────────────────────────────────────────────────────

def run_pass(
    llm,
    prompts: list[str],
    gold_answers: list[str],
    max_tokens: int,
    label: str,
) -> dict:
    """Run inference and return metrics dict."""
    import torch
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=max_tokens, temperature=0.0)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - t0
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9

    generated = [o.outputs[0].text for o in outputs]
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    quality = sum(substring_match(g, a) for g, a in zip(generated, gold_answers)) / len(generated)

    print(f"\n[{label}] elapsed={elapsed:.1f}s  tokens={total_tokens}  "
          f"tok/s={total_tokens/elapsed:.1f}  peak_mem={peak_mem_gb:.2f}GB  "
          f"substr_match={quality:.4f}")

    return {
        "label": label,
        "elapsed_sec": round(elapsed, 2),
        "total_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / elapsed, 1),
        "peak_mem_gb": round(peak_mem_gb, 3),
        "substring_match": round(quality, 4),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.dry_run:
        print("Dry-run mode — not loading model.")
        print(f"  model:         {args.model}")
        print(f"  evictor:       {args.evictor}")
        print(f"  n_examples:    {args.n_examples}")
        print(f"  budget:        {args.budget}")
        print(f"  warmup_steps:  {args.warmup_steps}")
        return

    print(f"Loading {args.n_examples} MuSiQue prompts ...")
    examples = load_musique_prompts(args.n_examples)
    prompts = [p for p, _ in examples]
    gold_answers = [a for _, a in examples]
    print(f"Loaded {len(prompts)} examples.")

    from vllm import LLM

    # ── Pass 1: No eviction ────────────────────────────────────────────────────
    print("\n=== Pass 1: No Eviction (SACKV disabled) ===")
    os.environ["SACKV_EVICTOR_PATH"] = "/dev/null/nonexistent"

    llm_base = LLM(
        model=args.model,
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    baseline = run_pass(llm_base, prompts, gold_answers, args.max_tokens, "no_eviction")
    del llm_base

    import torch
    torch.cuda.empty_cache()

    # ── Pass 2: SACKV enabled ─────────────────────────────────────────────────
    print("\n=== Pass 2: SACKV Eviction ===")
    if not Path(args.evictor).exists():
        print(f"[WARN] Evictor config not found at '{args.evictor}' — SACKV will be disabled.")
        print("       Run 'bash run_full_pipeline.sh train' first.")
        sackv_enabled = False
    else:
        os.environ["SACKV_EVICTOR_PATH"] = args.evictor
        os.environ["SACKV_BUDGET"] = str(args.budget)
        os.environ["SACKV_WARMUP_STEPS"] = str(args.warmup_steps)
        sackv_enabled = True

    stats, stats_path = make_freed_block_tracker()

    llm_sackv = LLM(
        model=args.model,
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    sackv_result = run_pass(llm_sackv, prompts, gold_answers, args.max_tokens, "sackv")

    read_freed_block_stats(stats, stats_path)
    freed_mb = freed_blocks_to_mb(stats["freed_blocks"], llm_sackv) if sackv_enabled else 0.0
    del llm_sackv

    # ── Results ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SACKV End-to-End Benchmark Results")
    print("=" * 70)
    header = f"{'Metric':<30} {'No Eviction':>15} {'SACKV':>15} {'Delta':>12}"
    print(header)
    print("-" * 70)

    def row(label, base_val, sackv_val, fmt=".2f"):
        delta = sackv_val - base_val
        sign = "+" if delta >= 0 else ""
        print(f"{label:<30} {base_val:>15{fmt}} {sackv_val:>15{fmt}} {sign}{delta:>11{fmt}}")

    row("Elapsed (s)",         baseline["elapsed_sec"],      sackv_result["elapsed_sec"])
    row("Tokens/sec",          baseline["tokens_per_sec"],   sackv_result["tokens_per_sec"], ".1f")
    row("Peak GPU mem (GB)",   baseline["peak_mem_gb"],      sackv_result["peak_mem_gb"])
    row("Substring match",     baseline["substring_match"],  sackv_result["substring_match"], ".4f")

    print(f"\n  Freed KV blocks (total):          {stats['freed_blocks']}")
    print(f"  Theoretical memory freed (MB):    {freed_mb:.1f}")
    print(f"  Budget fraction:                  {args.budget:.0%}")
    print(f"  SACKV active:                     {sackv_enabled}")
    print("=" * 70)

    output = {
        "model": args.model,
        "n_examples": len(prompts),
        "budget_fraction": args.budget,
        "warmup_steps": args.warmup_steps,
        "sackv_enabled": sackv_enabled,
        "no_eviction": baseline,
        "sackv": sackv_result,
        "freed_blocks_total": stats["freed_blocks"],
        "freed_mb_theoretical": round(freed_mb, 1),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, indent=2))
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
