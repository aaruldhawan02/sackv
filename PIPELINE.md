# Running the SACKV Offline Pipeline

## Requirements

- Python 3.10+
- CUDA GPU (A100 recommended — trace + eval stages are GPU-heavy)
- `offline/data/musique_s.json` must exist

---

## Quick Start

```bash
# Training only (prepare-data → trace → replay → select → logreg)
# Takes ~30-40 min on GPU. This is what you want to run first.
bash run_full_pipeline.sh train

# If your venv is already set up from a previous run:
SKIP_INSTALL=1 bash run_full_pipeline.sh train
```

---

## Full Pipeline (including eval)

```bash
# Runs everything including the task-level QA eval (~9 hours on GPU)
bash run_full_pipeline.sh all
```

---

## Individual Stages

Run stages one at a time if you need to resume or rerun a specific step:

```bash
bash run_full_pipeline.sh prepare-data   # chunk the dataset
bash run_full_pipeline.sh trace          # run model inference, record attention
bash run_full_pipeline.sh replay         # simulate eviction policies
bash run_full_pipeline.sh select         # pick best utility config
bash run_full_pipeline.sh logreg         # train logistic regression classifier
bash run_full_pipeline.sh eval           # task-level QA eval (~9 hrs)
bash run_full_pipeline.sh rescore        # compute substring_match metric
bash run_full_pipeline.sh plot           # generate figures
```

Each stage checks that its required inputs exist before running.

---

## Key Outputs

| File | Description |
|---|---|
| `offline/output/traces.jsonl` | Per-chunk attention traces |
| `offline/output/utility_config.json` | SACKV eviction weights |
| `offline/output/logreg_retrieval.json` | Logistic regression model + AUC |
| `offline/output/eval_results_rescored.jsonl` | QA results with substring_match |
| `offline/output/figures/` | Budget curves, ablation plots |
| `offline/output/logs/` | Logs for each stage |

---

## Changing the Model or Sample Size

```bash
MODEL_NAME=Qwen/Qwen2.5-7B-Instruct SAMPLE_SIZE=150 bash run_full_pipeline.sh train
```

Default is `Qwen/Qwen2.5-7B-Instruct` with all 150 MuSiQue examples.

---

## Notes

- The **trace stage** requires a GPU and will OOM on CPU — do not run with `DEVICE=cpu`
- The **eval stage** runs inference for every policy × budget × example — budget ~9 hours
- If traces already exist, you can jump straight to `logreg` with `SKIP_INSTALL=1 bash run_full_pipeline.sh logreg`
