# SACKV — Semantic-Aware Chunk-Level KV Cache Eviction

CS598 GenAI Systems — UIUC — Spring 2026

A fork of vLLM v0.18.0 that adds semantic chunk-level KV cache eviction for RAG workloads. Instead of evicting individual KV blocks by recency alone, SACKV groups blocks into semantically coherent chunks and evicts whole chunks based on a combination of retrieval relevance, attention signal, and recency. The eviction weights are learned offline on the MuSiQue multi-hop QA dataset and applied at runtime inside the vLLM scheduler.

The codebase has two main pieces:

- **Offline pipeline** — collects attention traces, simulates eviction policies, selects optimal utility weights, trains a logistic regression classifier, and evaluates QA quality across budgets.
- **Online benchmark** — runs the trained evictor inside a live vLLM instance and measures latency, peak GPU memory, and answer quality against the no-eviction baseline.

---

## Requirements

- Python 3.10 or 3.12
- CUDA GPU (A100 or equivalent) for the trace, eval, and benchmark stages
- ~30–40 GB disk space for model weights (Qwen2.5-7B-Instruct)
- Internet access on first run to download model weights from HuggingFace

The offline pipeline's `prepare-data`, `replay`, `select`, and `logreg` stages can run on CPU. The `trace` and `eval` stages require a GPU and will OOM otherwise.

---

## Installation

We use `uv` for environment management. If you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc   # or restart your shell
```

Then set up the environment:

```bash
# Create a virtual environment
uv venv --python 3.12
source .venv/bin/activate

# Install vLLM with precompiled binaries (no CUDA build needed)
VLLM_USE_PRECOMPILED=1 uv pip install -e .

# Install offline pipeline dependencies
uv pip install torch transformers sentence-transformers numpy scikit-learn matplotlib

# Install test dependencies (optional, only needed to run the test suite)
uv pip install pytest pytest-asyncio tblib
```

If you are on a SLURM cluster without internet access on compute nodes, download model weights from a login node first:

```bash
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct')"
```

---

## Offline Pipeline

The offline pipeline trains the SACKV evictor and produces the `utility_config.json` file that the online benchmark reads at runtime.

### Running the full pipeline

```bash
bash run_full_pipeline.sh all
```

This runs every stage in order: prepare-data → trace → replay → select → logreg → eval → rescore → plot. The trace stage takes roughly 30 minutes on an A100; the eval stage (~9 hours) runs inference for every policy × budget × example combination.

If you just want to train the evictor without the lengthy QA evaluation:

```bash
bash run_full_pipeline.sh train
```

This stops after `logreg` and produces `utility_config.json`, which is enough to run the online benchmark.

### Individual stages

If you need to rerun a specific step or resume after a failure, stages can be run individually:

```bash
bash run_full_pipeline.sh prepare-data   # tokenize and chunk the dataset
bash run_full_pipeline.sh trace          # run inference, record per-chunk attention
bash run_full_pipeline.sh replay         # simulate eviction policies over recorded traces
bash run_full_pipeline.sh select         # pick best utility config from replay results
bash run_full_pipeline.sh logreg         # train logistic regression eviction classifier
bash run_full_pipeline.sh eval           # full QA eval across all policies and budgets
bash run_full_pipeline.sh rescore        # add substring_match metric to eval output
bash run_full_pipeline.sh plot           # generate budget curves and ablation figures
```

Each stage checks that its required inputs exist before running and will exit with an error if something is missing.

### Environment overrides

The pipeline's defaults can be changed with environment variables:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace model ID |
| `SAMPLE_SIZE` | `150` | Number of MuSiQue examples to use |
| `MAX_NEW_TOKENS` | `64` | Max decode tokens per example |
| `STRATEGY` | `retrieval` | Chunking strategy: `retrieval`, `paragraph`, or `fixed` |
| `DEVICE` | `cuda` | `cuda` or `cpu` (CPU only works for non-trace stages) |
| `SKIP_INSTALL` | `0` | Set to `1` to skip pip installs if venv is already set up |
| `SEED` | `0` | Random seed |
| `TOP_K` | `3` | Number of retrieved passages per example |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for chunk similarity |

Example — run with a smaller model and fewer examples:

```bash
MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct SAMPLE_SIZE=10 bash run_full_pipeline.sh train
```

Example — skip reinstalling packages if the venv is already set up:

```bash
SKIP_INSTALL=1 bash run_full_pipeline.sh logreg
```

### Smoke test (fast sanity check)

`run_smoke.sh` runs the same pipeline on 3 examples with a small model. Useful for verifying the setup before committing to a full GPU run:

```bash
# CPU-only smoke test (no GPU needed)
FORCE_CPU=1 bash run_smoke.sh all

# GPU smoke test with a small model
MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct bash run_smoke.sh all
```

### Key outputs

After running `train` or `all`, the main artifacts are:

| Path | Description |
|---|---|
| `offline/output/traces.jsonl` | Per-chunk attention traces from model inference |
| `offline/output/utility_config.json` | Learned eviction weights (input to the online benchmark) |
| `offline/output/logreg_retrieval.json` | Logistic regression model and AUC metrics |
| `offline/output/eval_results_rescored.jsonl` | QA results with substring_match scores |
| `offline/output/figures/` | Budget-accuracy curves and ablation plots |
| `offline/output/logs/` | Per-stage logs |

---

## Online Benchmark

`benchmark_sackv.py` runs MuSiQue examples through a live vLLM instance with SACKV enabled and compares against the no-eviction baseline. It reports latency, peak GPU memory, freed KV blocks, and substring match quality.

The offline pipeline must have been run first — `utility_config.json` needs to exist.

### Basic usage

```bash
# Run with SACKV enabled (reads utility_config.json)
SACKV_EVICTOR_PATH=offline/output/utility_config.json \
python3 benchmark_sackv.py --model Qwen/Qwen2.5-7B-Instruct

# Dry-run (prints structure without launching vLLM — no GPU needed)
python3 benchmark_sackv.py --dry-run
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--model` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace model to load |
| `--evictor` | `offline/output/utility_config.json` | Path to the trained utility config (also set via `SACKV_EVICTOR_PATH`) |
| `--n-examples` | `25` | Number of MuSiQue examples to benchmark |
| `--max-tokens` | `64` | Max decode tokens per request |
| `--budget` | `0.30` | Eviction fraction (0.30 = evict 30% of KV blocks) |
| `--warmup-steps` | `5` | Number of warmup requests before timing starts |
| `--output` | `offline/output/benchmark_results.json` | Where to write results JSON |
| `--gpu-memory-utilization` | `0.6` | Fraction of GPU memory vLLM can use. Lower this if other processes are on the GPU. |
| `--dry-run` | `false` | Print the run structure without running inference |

Example — benchmark with a tighter memory budget and more examples:

```bash
SACKV_EVICTOR_PATH=offline/output/utility_config.json \
python3 benchmark_sackv.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --n-examples 50 \
    --budget 0.40 \
    --gpu-memory-utilization 0.5 \
    --output offline/output/my_run.json
```

---

## Running Tests

The unit tests cover the chunker, data structures, and eviction logic and run without a GPU (model and embedding calls are mocked).

```bash
# Run the SACKV-specific unit tests
pytest tests/sackv/ -v

# Run the end-to-end wiring test
pytest test_sackv_wiring.py -v

# Run everything
pytest tests/sackv/ test_sackv_wiring.py -v
```

---

## Project Structure

```
vllm/sackv/           SACKV runtime components (chunker, evictor, attention aggregator)
vllm/v1/core/         Modified vLLM scheduler and KV cache manager
offline/              Offline training pipeline
  train_evictor.py    Main pipeline entry point (subcommands: prepare-data, trace, replay, select, eval)
  eviction_policies.py Recency, attention, retrieval, and oracle baselines
  replay_eval.py      Offline simulation of eviction policies
  analysis/           Logreg training, rescoring, and plotting scripts
  data/               MuSiQue and WikiMQA datasets
  output/             Generated artifacts (traces, configs, results)
benchmark_sackv.py    Online end-to-end benchmark script
run_full_pipeline.sh  Full offline pipeline orchestration
run_smoke.sh          Fast smoke test with small model and few examples
tests/sackv/          Unit tests
```
