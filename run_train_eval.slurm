#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH -J amgot_train_eval
#SBATCH -o /home/shivangk_iitp/VQA/logs/train_eval_%j.out
#SBATCH -e /home/shivangk_iitp/VQA/logs/train_eval_%j.err

set -euo pipefail

REPO="/home/shivangk_iitp/VQA"
CONDA_ENV="/home/shivangk_iitp/.conda/envs/smarter"
PYTHON="${CONDA_ENV}/bin/python"
HF_CACHE="/scratch/shivangk_iitp/hf_cache"
DATA_CACHE="/scratch/shivangk_iitp/amgot_datasets"

mkdir -p "${REPO}/logs" "${REPO}/results"

cd "${REPO}"

# ── Environment ──────────────────────────────────────────────────
export HF_HOME="${HF_CACHE}"
export HF_HUB_CACHE="${HF_CACHE}"
export HUGGINGFACE_HUB_CACHE="${HF_CACHE}"
export TRANSFORMERS_CACHE="${HF_CACHE}"
export SENTENCE_TRANSFORMERS_HOME="${HF_CACHE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AMGOT_DATA_DIR="${DATA_CACHE}"
export PYTHONPATH="${REPO}/src:${REPO}:${PYTHONPATH:-}"

echo "============================================================"
echo "AMGoT-VQA: PPO Training + 5-Sample Eval (Real Models)"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "============================================================"

# Check GPU
nvidia-smi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"
echo ""

# ── STEP 1: PPO RL Controller Training (10 samples, 20 episodes) ─
echo "============================================================"
echo "STEP 1: PPO Meta-Controller Training (real backbones)"
echo "  Dataset: scienceqa | Samples: 10 | Episodes: 20"
echo "============================================================"

"${PYTHON}" -m amgot_vqa.controller.train_controller \
    --config configs/ppo.yaml \
    --real-models \
    --dataset scienceqa \
    --split validation \
    --max-samples 10 \
    --episodes 20 \
    --device cuda:0 \
    --state-dim 483 \
    --out-dir results/checkpoints/ppo_scienceqa_quick

echo ""
echo ">>> PPO Training DONE"
echo ""

# ── STEP 2: Baseline Eval — 5 samples per dataset (real models) ──
echo "============================================================"
echo "STEP 2: Baseline Evaluation (5 samples/dataset, real models)"
echo "  Datasets: scienceqa, okvqa, vqa_introspect, math"
echo "============================================================"

"${PYTHON}" scripts/evaluate_baseline_subset.py \
    --device cuda:0 \
    --max-samples 5 \
    --seed 42 \
    --datasets scienceqa okvqa vqa_introspect math \
    --output-dir results/eval_5samples

echo ""
echo ">>> Baseline Evaluation DONE"
echo ""

echo "============================================================"
echo "ALL DONE"
echo "============================================================"
