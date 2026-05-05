#!/bin/bash
# Full SACKV offline pipeline: prepare-data → trace → replay → select → logreg → eval → rescore → plot
#
# Usage:
#   bash run_full_pipeline.sh [stage]
#
# Stages:
#   prepare-data   chunk the dataset
#   trace          run model inference, record attention (GPU required, ~30 min)
#   replay         simulate eviction policies over traces
#   select         pick best utility config
#   logreg         train logistic regression classifier
#   train          prepare-data → trace → replay → select → logreg (no eval)
#   eval           run task-level QA eval for all policies (~9 hrs on 150 examples)
#   rescore        add substring_match metric to eval_results.jsonl
#   plot           generate figures
#   all            run every stage in order (default)
#
# Environment overrides:
#   MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
#   SAMPLE_SIZE=150
#   MAX_NEW_TOKENS=64
#   STRATEGY=retrieval
#   DEVICE=cuda
#   SKIP_INSTALL=0        set to 1 to skip pip installs if venv already set up

set -euo pipefail

STAGE="${1:-all}"

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${CODE_DIR}/.venv"
LOG_DIR="${CODE_DIR}/offline/output/logs"
mkdir -p "${LOG_DIR}"

# ── configurable defaults ──────────────────────────────────────────────────────
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
TOKENIZER_NAME="${TOKENIZER_NAME:-${MODEL_NAME}}"
SAMPLE_SIZE="${SAMPLE_SIZE:-150}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
STRATEGY="${STRATEGY:-retrieval}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-0}"
TOP_K="${TOP_K:-3}"
EMBED_MODEL="${EMBED_MODEL:-sentence-transformers/all-MiniLM-L6-v2}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

# ── paths ──────────────────────────────────────────────────────────────────────
DATA_PATH="${CODE_DIR}/offline/data/musique_s.json"
WIKIMQA_PATH="${CODE_DIR}/offline/data/wikimqa.json"
OUTPUT_DIR="${CODE_DIR}/offline/output"
EXAMPLES_PATH="${OUTPUT_DIR}/examples.jsonl"
CHUNKED_PATH="${OUTPUT_DIR}/chunked_examples.jsonl"
TRACES_PATH="${OUTPUT_DIR}/traces.jsonl"
REPLAY_EVAL_PATH="${OUTPUT_DIR}/replay_eval.jsonl"
REPLAY_STATS_PATH="${OUTPUT_DIR}/replay_stats.json"
UTILITY_CONFIG_PATH="${OUTPUT_DIR}/utility_config.json"
FINAL_CONFIG_PATH="${OUTPUT_DIR}/final_config_summary.json"
FAILURES_PATH="${OUTPUT_DIR}/failures.jsonl"
LOGREG_OUT="${OUTPUT_DIR}/logreg_${STRATEGY}.json"
EVAL_RESULTS_PATH="${OUTPUT_DIR}/eval_results.jsonl"
EVAL_RESCORED_PATH="${OUTPUT_DIR}/eval_results_rescored.jsonl"
FIGURES_DIR="${OUTPUT_DIR}/figures"

# ── helpers ────────────────────────────────────────────────────────────────────
run_logged() {
    local log_name="$1"; shift
    echo ""
    echo "=== $(date '+%H:%M:%S') Running: $* ==="
    "$@" 2>&1 | tee "${LOG_DIR}/${log_name}"
}

require_file() {
    if [ ! -f "$1" ]; then
        echo "ERROR: required file not found: $1" >&2
        exit 1
    fi
}

show_artifacts() {
    echo ""
    echo "=== Artifact summary ==="
    ls -lh \
        "${EXAMPLES_PATH}" \
        "${CHUNKED_PATH}" \
        "${TRACES_PATH}" \
        "${REPLAY_STATS_PATH}" \
        "${UTILITY_CONFIG_PATH}" \
        "${LOGREG_OUT}" \
        "${EVAL_RESULTS_PATH}" \
        "${EVAL_RESCORED_PATH}" \
        2>/dev/null || true
    echo ""
    echo "Logs: ${LOG_DIR}"
    echo "Figures: ${FIGURES_DIR}"
}

# ── environment ────────────────────────────────────────────────────────────────
echo "=== Node: $(hostname) ==="
echo "=== $(date) ==="
echo "=== Model: ${MODEL_NAME} | samples: ${SAMPLE_SIZE} | max_new_tokens: ${MAX_NEW_TOKENS} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "INFO: nvidia-smi not available"
export PYTHONUNBUFFERED=1

cd "${CODE_DIR}"

if [ ! -f "${VENV_DIR}/bin/activate" ]; then
    echo "=== Creating venv ==="
    python3 -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

if [ "${SKIP_INSTALL}" != "1" ]; then
    echo "=== Installing dependencies ==="
    pip install --quiet --upgrade pip
    pip install --quiet torch transformers sentence-transformers numpy scikit-learn matplotlib
    VLLM_USE_PRECOMPILED=1 pip install --quiet -e "${CODE_DIR}"
else
    echo "=== Skipping install (SKIP_INSTALL=1) ==="
fi

require_file "${DATA_PATH}"
[ -f "${WIKIMQA_PATH}" ] || echo "[]" > "${WIKIMQA_PATH}"

COMMON_ARGS=(
    --musique-path "${DATA_PATH}"
    --wikimqa-path "${WIKIMQA_PATH}"
    --sample-size "${SAMPLE_SIZE}"
    --seed "${SEED}"
    --tokenizer-name "${TOKENIZER_NAME}"
    --model-name "${MODEL_NAME}"
    --embed-model "${EMBED_MODEL}"
    --strategy "${STRATEGY}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --top-k "${TOP_K}"
    --device "${DEVICE}"
)

# ── stage functions ────────────────────────────────────────────────────────────
run_prepare_data() {
    run_logged "prepare_data.log" \
        python -m offline.train_evictor prepare-data "${COMMON_ARGS[@]}"
}

run_trace() {
    require_file "${CHUNKED_PATH}"
    run_logged "trace.log" \
        python -m offline.train_evictor trace "${COMMON_ARGS[@]}"
    echo "Trace failures: $(wc -l < "${FAILURES_PATH}" 2>/dev/null || echo 0)"
}

run_replay() {
    require_file "${EXAMPLES_PATH}"
    require_file "${CHUNKED_PATH}"
    require_file "${TRACES_PATH}"
    run_logged "replay.log" \
        python -m offline.train_evictor replay "${COMMON_ARGS[@]}"
}

run_select() {
    require_file "${REPLAY_STATS_PATH}"
    run_logged "select.log" \
        python -m offline.train_evictor select "${COMMON_ARGS[@]}"
}

run_logreg() {
    require_file "${TRACES_PATH}"
    require_file "${CHUNKED_PATH}"
    run_logged "logreg.log" \
        python -m offline.analysis.train_logreg \
            --traces "${TRACES_PATH}" \
            --chunked "${CHUNKED_PATH}" \
            --out-dir "${OUTPUT_DIR}" \
            --strategy-label "${STRATEGY}"
    echo "Logreg results: ${LOGREG_OUT}"
}

run_eval() {
    require_file "${UTILITY_CONFIG_PATH}"
    require_file "${LOGREG_OUT}"
    echo "WARNING: eval runs inference on all examples × all policies — expect ~9 hours on GPU"
    run_logged "eval.log" \
        python -m offline.train_evictor eval "${COMMON_ARGS[@]}" \
            --eval-results-path "${EVAL_RESULTS_PATH}" \
            --logreg-path "${LOGREG_OUT}" \
            --run-feature-ablation
    echo "Eval rows written: $(wc -l < "${EVAL_RESULTS_PATH}" 2>/dev/null || echo 0)"
}

run_rescore() {
    require_file "${EVAL_RESULTS_PATH}"
    require_file "${EXAMPLES_PATH}"
    run_logged "rescore.log" \
        python -m offline.analysis.rescore_eval \
            --results "${EVAL_RESULTS_PATH}" \
            --examples "${EXAMPLES_PATH}" \
            --out "${EVAL_RESCORED_PATH}"
}

run_plot() {
    require_file "${EVAL_RESCORED_PATH}"
    mkdir -p "${FIGURES_DIR}"
    run_logged "plot.log" \
        python -m offline.analysis.plot_eval_results \
            --results "${EVAL_RESCORED_PATH}" \
            --out-dir "${FIGURES_DIR}"
    echo "Figures saved to: ${FIGURES_DIR}"
}

# ── dispatch ───────────────────────────────────────────────────────────────────
case "${STAGE}" in
    prepare-data) run_prepare_data ;;
    trace)        run_trace ;;
    replay)       run_replay ;;
    select)       run_select ;;
    logreg)       run_logreg ;;
    train)
        # prepare-data → trace → replay → select → logreg (no eval)
        run_prepare_data
        run_trace
        run_replay
        run_select
        run_logreg
        ;;
    eval)         run_eval ;;
    rescore)      run_rescore ;;
    plot)         run_plot ;;
    all)
        run_prepare_data
        run_trace
        run_replay
        run_select
        run_logreg
        run_eval
        run_rescore
        run_plot
        ;;
    -h|--help|help)
        head -25 "$0"
        exit 0
        ;;
    *)
        echo "ERROR: unknown stage '${STAGE}'" >&2
        exit 1
        ;;
esac

show_artifacts
