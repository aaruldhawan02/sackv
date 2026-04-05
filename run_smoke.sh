#!/bin/bash
# Offline SACKV smoke runner for cluster or local usage.
#
# Usage:
#   bash run_smoke.sh prepare-data
#   bash run_smoke.sh trace
#   bash run_smoke.sh replay
#   bash run_smoke.sh select
#   bash run_smoke.sh all
#
# Optional environment overrides:
#   DATA_PATH=offline/data/musique_s.json
#   WIKIMQA_PATH=offline/data/wikimqa.json
#   SAMPLE_SIZE=3
#   TOKENIZER_NAME=Qwen/Qwen2.5-0.5B-Instruct
#   MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct
#   EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
#   STRATEGY=retrieval
#   MAX_NEW_TOKENS=8
#   DEVICE=cuda
#   FORCE_CPU=1
#   SKIP_INSTALL=1
#   INSTALL_EDITABLE=1
set -euo pipefail

STAGE="${1:-all}"

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${CODE_DIR}/.venv"
LOG_DIR="${CODE_DIR}/smoke_output"
mkdir -p "${LOG_DIR}"

DATA_PATH="${DATA_PATH:-${CODE_DIR}/offline/data/musique_s.json}"
WIKIMQA_PATH="${WIKIMQA_PATH:-${CODE_DIR}/offline/data/wikimqa.json}"
SAMPLE_SIZE="${SAMPLE_SIZE:-3}"
TOKENIZER_NAME="${TOKENIZER_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
MODEL_NAME="${MODEL_NAME:-${TOKENIZER_NAME}}"
EMBED_MODEL="${EMBED_MODEL:-sentence-transformers/all-MiniLM-L6-v2}"
STRATEGY="${STRATEGY:-retrieval}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8}"
DEVICE="${DEVICE:-}"
FORCE_CPU="${FORCE_CPU:-0}"
SEED="${SEED:-0}"
TOP_K="${TOP_K:-3}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
INSTALL_EDITABLE="${INSTALL_EDITABLE:-1}"

RUN_CONFIG="${CODE_DIR}/offline/output/run_config.json"
EXAMPLES_PATH="${CODE_DIR}/offline/output/examples.jsonl"
CHUNKED_PATH="${CODE_DIR}/offline/output/chunked_examples.jsonl"
TRACES_PATH="${CODE_DIR}/offline/output/traces.jsonl"
REPLAY_EVAL_PATH="${CODE_DIR}/offline/output/replay_eval.jsonl"
REPLAY_STATS_PATH="${CODE_DIR}/offline/output/replay_stats.json"
UTILITY_CONFIG_PATH="${CODE_DIR}/offline/output/utility_config.json"
FINAL_CONFIG_SUMMARY_PATH="${CODE_DIR}/offline/output/final_config_summary.json"
FAILURES_PATH="${CODE_DIR}/offline/output/failures.jsonl"

usage() {
    cat <<EOF
Usage: bash run_smoke.sh [prepare-data|trace|replay|select|all]

Current configuration:
  DATA_PATH=${DATA_PATH}
  WIKIMQA_PATH=${WIKIMQA_PATH}
  SAMPLE_SIZE=${SAMPLE_SIZE}
  TOKENIZER_NAME=${TOKENIZER_NAME}
  MODEL_NAME=${MODEL_NAME}
  EMBED_MODEL=${EMBED_MODEL}
  STRATEGY=${STRATEGY}
  MAX_NEW_TOKENS=${MAX_NEW_TOKENS}
  DEVICE=${DEVICE:-auto}
  FORCE_CPU=${FORCE_CPU}
  INSTALL_EDITABLE=${INSTALL_EDITABLE}
  TOP_K=${TOP_K}
EOF
}

require_file() {
    if [ ! -f "$1" ]; then
        echo "ERROR: required file not found: $1" >&2
        exit 1
    fi
}

run_logged() {
    local log_name="$1"
    shift
    echo ""
    echo "=== Running: $* ==="
    "$@" 2>&1 | tee "${LOG_DIR}/${log_name}"
}

show_artifacts() {
    echo ""
    echo "=== Artifact summary ==="
    ls -lh \
        "${EXAMPLES_PATH}" \
        "${CHUNKED_PATH}" \
        "${TRACES_PATH}" \
        "${REPLAY_EVAL_PATH}" \
        "${REPLAY_STATS_PATH}" \
        "${UTILITY_CONFIG_PATH}" \
        "${FINAL_CONFIG_SUMMARY_PATH}" \
        2>/dev/null || true
    echo ""
    echo "Logs saved to: ${LOG_DIR}"
}

build_common_args() {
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
    )
    if [ -n "${DEVICE}" ]; then
        COMMON_ARGS+=(--device "${DEVICE}")
    fi
}

cd "${CODE_DIR}"

if [ "${FORCE_CPU}" = "1" ]; then
    DEVICE="cpu"
    export CUDA_VISIBLE_DEVICES=""
    echo "=== FORCE_CPU=1: disabling GPU visibility and forcing DEVICE=cpu ==="
fi

echo "=== Node: $(hostname) ==="
echo "=== $(date) ==="
echo "=== Python: $(python3 --version 2>&1) ==="
nvidia-smi || echo "INFO: nvidia-smi not available"
export PYTHONUNBUFFERED=1

if [ ! -f "${VENV_DIR}/bin/activate" ]; then
    echo "=== Creating venv ==="
    python3 -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

if [ "${SKIP_INSTALL}" != "1" ]; then
    echo "=== Installing runtime dependencies ==="
    pip install --quiet --upgrade pip
    if [ "${FORCE_CPU}" = "1" ]; then
        pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
    else
        pip install --quiet torch
    fi
    pip install --quiet transformers sentence-transformers numpy scikit-learn
    if [ "${INSTALL_EDITABLE}" = "1" ]; then
        echo "=== Installing project dependencies (editable, precompiled vLLM path) ==="
        VLLM_USE_PRECOMPILED=1 pip install --quiet -e "${CODE_DIR}"
    fi
else
    echo "=== Skipping dependency installation (SKIP_INSTALL=1) ==="
fi

require_file "${DATA_PATH}"
if [ ! -f "${WIKIMQA_PATH}" ]; then
    echo "[]" > "${WIKIMQA_PATH}"
fi

build_common_args

case "${STAGE}" in
    prepare-data)
        run_logged \
            "prepare-data.log" \
            python -m offline.train_evictor prepare-data "${COMMON_ARGS[@]}"
        ;;
    trace)
        require_file "${CHUNKED_PATH}"
        run_logged \
            "trace.log" \
            python -m offline.train_evictor trace "${COMMON_ARGS[@]}"
        ;;
    replay)
        require_file "${EXAMPLES_PATH}"
        require_file "${CHUNKED_PATH}"
        require_file "${TRACES_PATH}"
        run_logged \
            "replay.log" \
            python -m offline.train_evictor replay "${COMMON_ARGS[@]}"
        ;;
    select)
        require_file "${REPLAY_STATS_PATH}"
        run_logged \
            "select.log" \
            python -m offline.train_evictor select "${COMMON_ARGS[@]}"
        ;;
    all)
        run_logged \
            "all.log" \
            python -m offline.train_evictor all "${COMMON_ARGS[@]}"
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        echo "ERROR: unknown stage '${STAGE}'" >&2
        usage
        exit 1
        ;;
esac

show_artifacts
