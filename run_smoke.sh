#!/bin/bash
# SACKV smoke test — run directly on CloudLab node (no SLURM)
# Usage: bash run_smoke.sh
set -e

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${CODE_DIR}/.venv"
OUTPUT_DIR="${CODE_DIR}/smoke_output"
mkdir -p "${OUTPUT_DIR}"

cd "${CODE_DIR}"

# ── diagnostics ───────────────────────────────────────────────────────────────
echo "=== Node: $(hostname) ==="
echo "=== $(date) ==="
nvidia-smi || echo "WARNING: nvidia-smi not found"
echo "=== Python: $(python3 --version 2>&1) ==="
export PYTHONUNBUFFERED=1

# ── venv ──────────────────────────────────────────────────────────────────────
if [ ! -f "${VENV_DIR}/bin/activate" ]; then
    echo "=== Creating venv ==="
    python3 -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

echo "=== Installing dependencies ==="
pip install --quiet --upgrade pip
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
pip install --quiet transformers sentence-transformers numpy scikit-learn

# ── stage 1: chunker smoke (paragraph) ───────────────────────────────────────
echo ""
echo "=== [1/3] Chunker smoke — paragraph ==="
python offline/smoke_chunker.py \
    --data offline/data/musique_s.json \
    --strategy paragraph \
    --num-examples 5 \
    2>&1 | tee "${OUTPUT_DIR}/smoke_chunker_paragraph.log"

# ── stage 2: chunker smoke (retrieval) ───────────────────────────────────────
echo ""
echo "=== [2/3] Chunker smoke — retrieval ==="
python offline/smoke_chunker.py \
    --data offline/data/musique_s.json \
    --strategy retrieval \
    --num-examples 5 \
    2>&1 | tee "${OUTPUT_DIR}/smoke_chunker_retrieval.log"

# ── stage 3: full pipeline ────────────────────────────────────────────────────
echo ""
echo "=== [3/3] Full offline pipeline (10 examples, GPT-2) ==="
python -m offline.train_evictor all \
    --musique-path offline/data/musique_s.json \
    --sample-size 10 \
    --tokenizer-name gpt2 \
    --model-name gpt2 \
    --embed-model sentence-transformers/all-MiniLM-L6-v2 \
    --strategy retrieval \
    --model-type logreg \
    2>&1 | tee "${OUTPUT_DIR}/train_evictor.log"

# ── results ───────────────────────────────────────────────────────────────────
echo ""
echo "=== Done ==="
echo "--- Artifacts ---"
ls -lh offline/output/logreg_evictor.pkl offline/output/evictor_meta.json offline/output/metrics.json 2>/dev/null || true
echo ""
echo "--- Baseline metrics ---"
cat offline/output/metrics.json 2>/dev/null || true
echo ""
echo "Logs saved to: ${OUTPUT_DIR}"
