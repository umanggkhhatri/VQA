#!/usr/bin/env bash
# =============================================================================
# run_on_cluster.sh — Run AMGoT-VQA tests on PARAM-Rudra with real models
#
# HOW TO USE (inside a GPU node via srun or sbatch):
#   bash run_on_cluster.sh              # Run real model tests on GPU
#   bash run_on_cluster.sh unit         # Run full unit & integration suite
#   bash run_on_cluster.sh walkthrough  # Step-by-step sample inspection on real models & dataset
#   bash run_on_cluster.sh baseline     # Run baseline evaluation on uploaded datasets
#   bash run_on_cluster.sh all          # Run unit tests + real model tests
# =============================================================================

set -euo pipefail

REPO="/home/shivangk_iitp/VQA"
CONDA_ENV="/home/shivangk_iitp/.conda/envs/smarter"
PYTHON="${CONDA_ENV}/bin/python"
PYTEST="${CONDA_ENV}/bin/pytest"
HF_CACHE="/scratch/shivangk_iitp/hf_cache"
DATA_CACHE="/scratch/shivangk_iitp/amgot_datasets"

MODE="${1:-real}"

echo "============================================================"
echo "AMGoT-VQA Cluster Runner (mode=${MODE})"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "============================================================"

# ── 1. Set up environment variables ──────────────────────────────
export HF_HOME="${HF_CACHE}"
export HF_HUB_CACHE="${HF_CACHE}"
export HUGGINGFACE_HUB_CACHE="${HF_CACHE}"
export TRANSFORMERS_CACHE="${HF_CACHE}"
export SENTENCE_TRANSFORMERS_HOME="${HF_CACHE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AMGOT_DATA_DIR="${DATA_CACHE}"

# Add REPO/src and REPO to PYTHONPATH (safe now that root datasets/ shim is removed)
export PYTHONPATH="${REPO}/src:${REPO}:${PYTHONPATH:-}"

echo "PYTHONPATH=${PYTHONPATH}"
echo "HF_HOME=${HF_HOME}"
echo "AMGOT_DATA_DIR=${AMGOT_DATA_DIR}"
echo ""

cd "${REPO}"

if [[ "${MODE}" == "unit" || "${MODE}" == "all" ]]; then
    echo ">>> Running Unit & Integration Test Suite..."
    "${PYTEST}" tests/ -v --ignore=tests/test_real_models.py
    echo ""
fi

if [[ "${MODE}" == "real" || "${MODE}" == "all" ]]; then
    echo ">>> Running Real Model Tests on GPU..."
    "${PYTHON}" scripts/test_real_models.py \
        --device cuda:0 \
        --vlm blip2_3b \
        --llm qwen2.5-3b \
        --embedder all-MiniLM-L6-v2
    echo ""
fi

if [[ "${MODE}" == "walkthrough" ]]; then
    echo ">>> Running Step-by-Step Pipeline Inspection on 1 Sample..."
    shift || true
    "${PYTHON}" scripts/inspect_pipeline_sample.py \
        --device cuda:0 \
        --dataset "${1:-scienceqa}" \
        --sample-idx "${2:-0}"
    echo ""
fi

if [[ "${MODE}" == "baseline" ]]; then
    echo ">>> Running Baseline Evaluation on Pre-loaded Datasets..."
    "${PYTHON}" scripts/evaluate_baseline_subset.py \
        --device cuda:0 \
        --sample-ratio 0.20 \
        --seed 42
    echo ""
fi

echo "============================================================"
echo "DONE"
echo "============================================================"
