#!/usr/bin/env bash
# =============================================================================
# run_on_cluster.sh — Run AMGoT-VQA tests on PARAM-Rudra with real models
#
# HOW TO USE:
#   1. Run this script INSIDE a GPU node (after srun or inside sbatch)
#   2. It sets all env vars, activates smarter env, and runs the test
#
# Example interactive use:
#   srun -p gpu --gres=gpu:1 --time=00:30:00 --pty bash
#   cd ~/VQA && bash run_on_cluster.sh
# =============================================================================

set -euo pipefail

REPO="/home/shivangk_iitp/VQA"
CONDA_ENV="/home/shivangk_iitp/.conda/envs/smarter"
PYTHON="${CONDA_ENV}/bin/python"
HF_CACHE="/scratch/shivangk_iitp/hf_cache"

echo "============================================================"
echo "AMGoT-VQA Cluster Runner"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "============================================================"

# ── 1. Set up environment variables ──────────────────────────────
export HF_HOME="${HF_CACHE}"
export HUGGINGFACE_HUB_CACHE="${HF_CACHE}"
export TRANSFORMERS_CACHE="${HF_CACHE}"
export SENTENCE_TRANSFORMERS_HOME="${HF_CACHE}/sentence_transformers"
export HF_DATASETS_OFFLINE=1          # prevent datasets lib from hitting network
export TRANSFORMERS_OFFLINE=1         # prevent transformers from hitting network

# CRITICAL: Only add src/ to PYTHONPATH — NOT the repo root!
# Adding repo root would shadow HuggingFace 'datasets' with VQA/datasets/
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

echo "PYTHONPATH=${PYTHONPATH}"
echo "HF_HOME=${HF_HOME}"
echo ""

cd "${REPO}"

# ── 2. Run the test ───────────────────────────────────────────────
echo "Running real model tests..."
"${PYTHON}" scripts/test_real_models.py \
    --device cuda:0 \
    --vlm blip2_3b \
    --llm qwen2.5-3b \
    --embedder all-MiniLM-L6-v2

echo "============================================================"
echo "DONE"
echo "============================================================"
