#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=01:30:00
#SBATCH -J amgot_full_walkthrough
#SBATCH -o /home/shivangk_iitp/VQA/logs/full_walkthrough_%j.out
#SBATCH -e /home/shivangk_iitp/VQA/logs/full_walkthrough_%j.err

set -euo pipefail

REPO="/home/shivangk_iitp/VQA"
CONDA_ENV="/home/shivangk_iitp/.conda/envs/smarter"
PYTHON="${CONDA_ENV}/bin/python"
HF_CACHE="/scratch/shivangk_iitp/hf_cache"
DATA_CACHE="/scratch/shivangk_iitp/amgot_datasets"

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

cd "${REPO}"
mkdir -p results/walkthroughs logs

echo "============================================================"
echo "AMGoT-VQA BATCH WALKTHROUGH (models loaded ONCE)"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "============================================================"

"${PYTHON}" scripts/batch_walkthrough.py \
    --device cuda:0 \
    --vlm blip2_3b \
    --llm qwen2.5-3b \
    --embedder all-MiniLM-L6-v2 \
    --max-rounds 5 \
    --samples-per-dataset 7 \
    --state-dim 483 \
    --seed 42 \
    --out-dir results/walkthroughs
