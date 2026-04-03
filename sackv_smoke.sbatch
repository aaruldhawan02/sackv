#!/bin/bash

### Do not change the following 8 lines.
#SBATCH --job-name=sackv-smoke
#SBATCH --account=bfdu-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=32g
### End Do not change block

#SBATCH --mail-user=ktrikha2@illinois.edu
#SBATCH --mail-type=NONE

#SBATCH --output=/work/nvme/bfdu/ktrikha/logs/sackv-smoke-%j.out
#SBATCH --error=/work/nvme/bfdu/ktrikha/logs/sackv-smoke-%j.err

# ── paths ──────────────────────────────────────────────────────────────────────
CODE_DIR=/work/nvme/bfdu/ktrikha/code/sackv
VENV_DIR=/work/nvme/bfdu/ktrikha/code/sackv/.venv
OUTPUT_DIR=/work/nvme/bfdu/ktrikha/logs/sackv-smoke-${SLURM_JOB_ID}
mkdir -p ${OUTPUT_DIR}

cd ${CODE_DIR}

# ── environment ────────────────────────────────────────────────────────────────
echo "=== SLURM_NODELIST: $SLURM_NODELIST ==="
echo "=== CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset} ==="
nvidia-smi || true
export PYTHONUNBUFFERED=1

# Create venv if it doesn't exist yet
if [ ! -f "${VENV_DIR}/bin/activate" ]; then
    echo "=== Creating venv ==="
    python3 -m venv ${VENV_DIR}
fi

source ${VENV_DIR}/bin/activate

# Install / upgrade deps (fast if already installed)
echo "=== Installing dependencies ==="
pip install --quiet --upgrade pip
pip install --quiet torch --index-url https://download.pytorch.org/whl/cu124
pip install --quiet transformers sentence-transformers numpy

# ── stage 1: chunker smoke test ────────────────────────────────────────────────
echo ""
echo "=== [1/3] Chunker smoke test (paragraph strategy) ==="
python offline/smoke_chunker.py \
    --data offline/data/musique_s.json \
    --strategy paragraph \
    --num-examples 5 \
    2>&1 | tee ${OUTPUT_DIR}/smoke_chunker_paragraph.log

echo ""
echo "=== [2/3] Chunker smoke test (retrieval strategy) ==="
python offline/smoke_chunker.py \
    --data offline/data/musique_s.json \
    --strategy retrieval \
    --num-examples 5 \
    2>&1 | tee ${OUTPUT_DIR}/smoke_chunker_retrieval.log

# ── stage 2: full offline pipeline (chunking → traces → labels → MLP train) ───
echo ""
echo "=== [3/3] Full offline pipeline (10 examples, GPT-2, retrieval strategy) ==="
python -m offline.train_evictor all \
    --musique-path offline/data/musique_s.json \
    --sample-size 10 \
    --tokenizer-name gpt2 \
    --model-name gpt2 \
    --embed-model sentence-transformers/all-MiniLM-L6-v2 \
    --strategy retrieval \
    2>&1 | tee ${OUTPUT_DIR}/train_evictor.log

EXIT_CODE=$?

# ── results ────────────────────────────────────────────────────────────────────
echo ""
echo "=== Smoke test complete (exit ${EXIT_CODE}) ==="

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "--- Evictor artifacts ---"
    ls -lh offline/output/evictor.pt offline/output/evictor_meta.json offline/output/metrics.json 2>/dev/null || true
    echo ""
    echo "--- Training metrics ---"
    cat offline/output/metrics.json 2>/dev/null || true
else
    echo "FAILED — check ${OUTPUT_DIR}/train_evictor.log"
fi

exit ${EXIT_CODE}
