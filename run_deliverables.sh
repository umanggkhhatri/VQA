#!/usr/bin/env bash
# =============================================================================
# run_deliverables.sh — Full AMGoT-VQA Deliverables Pipeline
#
# This script:
#   0. Probes GPU memory and pins CUDA_VISIBLE_DEVICES to the GPU with most free VRAM
#   1. Runs unit tests to verify code correctness
#   2. Trains PPO on all 4 datasets with real models (8-bit VLM)
#   3. Evaluates trained PPO on 7 samples per dataset (generates JSONL traces)
#   4. Evaluates heuristic baseline on 7 samples per dataset (comparison)
#   5. Runs detailed PPO walkthroughs on 7 samples per dataset (Markdown reports)
#   6. Generates paper tables, figures, and self-correction visualizations
#   7. Organizes everything into results/deliverables/
#
# Usage (inside a GPU session):
#   bash run_deliverables.sh
# =============================================================================

set -euo pipefail

REPO="/home/shivangk_iitp/VQA"
CONDA_ENV="/home/shivangk_iitp/.conda/envs/smarter"
PYTHON="${CONDA_ENV}/bin/python"
PYTEST="${CONDA_ENV}/bin/pytest"
HF_CACHE="/scratch/shivangk_iitp/hf_cache"
DATA_CACHE="/scratch/shivangk_iitp/amgot_datasets"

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
# Help PyTorch handle fragmented GPU memory
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${REPO}"

# ══════════════════════════════════════════════════════════════════
# PHASE 0: GPU Memory Probe & Pin to Best GPU
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 0: GPU Memory Probe"
echo "============================================================"

nvidia-smi
echo ""

# Minimum free VRAM needed (in MiB): ~20 GB for LLM(6GB) + VLM-8bit(5GB) + Embedder(0.5GB) + overhead
MIN_FREE_MIB=16000

# Query per-GPU free memory
GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits | wc -l)
echo "  Total GPUs visible: ${GPU_COUNT}"

BEST_GPU=-1
BEST_FREE=0

for GPU_IDX in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
    FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPU_IDX}")
    TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU_IDX}")
    USED_MIB=$((TOTAL_MIB - FREE_MIB))
    echo "  GPU ${GPU_IDX}: ${FREE_MIB} MiB free / ${TOTAL_MIB} MiB total (${USED_MIB} MiB used)"

    if [ "${FREE_MIB}" -gt "${BEST_FREE}" ]; then
        BEST_FREE="${FREE_MIB}"
        BEST_GPU="${GPU_IDX}"
    fi
done

echo ""
if [ "${BEST_GPU}" -eq -1 ] || [ "${BEST_FREE}" -lt "${MIN_FREE_MIB}" ]; then
    echo "  ERROR: No GPU found with >= ${MIN_FREE_MIB} MiB free VRAM!"
    echo "  Best available: GPU ${BEST_GPU} with ${BEST_FREE} MiB free."
    echo "  Aborting. Try again when a GPU is free."
    exit 1
fi

echo "  >>> Pinning to GPU ${BEST_GPU} (${BEST_FREE} MiB free)"
export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo ""

# After pinning, Python/PyTorch sees only 1 GPU as cuda:0
DEVICE="cuda:0"

# ── Directory setup ──────────────────────────────────────────────
DELIVERABLES="results/deliverables"
TRAIN_DIR="${DELIVERABLES}/ppo_training"
EVAL_PPO_DIR="${DELIVERABLES}/eval_ppo"
EVAL_HEURISTIC_DIR="${DELIVERABLES}/eval_heuristic"
WALKTHROUGH_DIR="${DELIVERABLES}/walkthroughs_ppo"
TABLES_DIR="${DELIVERABLES}/tables_and_figures"
VIZ_DIR="${DELIVERABLES}/visualizations"
TESTS_DIR="${DELIVERABLES}/test_results"

mkdir -p "${DELIVERABLES}" "${TRAIN_DIR}" "${EVAL_PPO_DIR}" "${EVAL_HEURISTIC_DIR}" \
         "${WALKTHROUGH_DIR}" "${TABLES_DIR}" "${VIZ_DIR}" "${TESTS_DIR}" logs

DATASETS=("scienceqa" "okvqa" "vqa_introspect" "math")
TRAIN_EPISODES=100
TRAIN_SAMPLES=50
EVAL_SAMPLES=7

echo "###################################################################"
echo "#  AMGoT-VQA DELIVERABLES PIPELINE"
echo "#  Node: $(hostname)"
echo "#  Date: $(date)"
echo "#  Pinned GPU: ${BEST_GPU} (${BEST_FREE} MiB free)"
echo "#  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "#  Using 8-bit VLM quantization to reduce VRAM"
echo "###################################################################"
echo ""

# ══════════════════════════════════════════════════════════════════
# PHASE 1: Unit & Integration Tests
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 1: Running Unit & Integration Tests"
echo "============================================================"
set +e
"${PYTEST}" tests/ -v \
    --ignore=tests/test_real_models.py \
    --ignore=tests/test_real_gpu_integration.py \
    --tb=short 2>&1 | tee "${TESTS_DIR}/unit_test_output.txt"
UNIT_EXIT=${PIPESTATUS[0]}
set -e

if [ ${UNIT_EXIT} -eq 0 ]; then
    echo "UNIT TESTS: ALL PASSED" | tee "${TESTS_DIR}/unit_test_status.txt"
else
    echo "UNIT TESTS: SOME FAILURES (exit code ${UNIT_EXIT})" | tee "${TESTS_DIR}/unit_test_status.txt"
    echo "WARNING: Continuing with pipeline despite test failures..."
fi
echo ""

# ══════════════════════════════════════════════════════════════════
# PHASE 2: PPO Training on All 4 Datasets (with --load-in-8bit)
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 2: PPO Training on All 4 Datasets"
echo "============================================================"

for DS in "${DATASETS[@]}"; do
    echo ""
    echo "──────────────────────────────────────────────────────────"
    echo "  Training PPO on: ${DS} (${TRAIN_EPISODES} episodes, ${TRAIN_SAMPLES} samples)"
    echo "  Started: $(date)"
    echo "  GPU mem before training:"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader -i "${BEST_GPU}" 2>/dev/null || true
    echo "──────────────────────────────────────────────────────────"

    # Determine split
    if [[ "${DS}" == "scienceqa" || "${DS}" == "math" ]]; then
        SPLIT="test"
    else
        SPLIT="validation"
    fi

    OUT="${TRAIN_DIR}/${DS}"
    mkdir -p "${OUT}"

    "${PYTHON}" -m amgot_vqa.controller.train_controller \
        --config configs/ppo.yaml \
        --real-models \
        --dataset "${DS}" \
        --split "${SPLIT}" \
        --max-samples "${TRAIN_SAMPLES}" \
        --episodes "${TRAIN_EPISODES}" \
        --device "${DEVICE}" \
        --state-dim 483 \
        --load-in-8bit \
        --out-dir "${OUT}" 2>&1 | tee "${OUT}/training_log.txt"

    echo "  Training on ${DS} completed: $(date)"
    echo "  Checkpoint: ${OUT}/checkpoint_best.pt"
    ls -la "${OUT}/"*.pt "${OUT}/"*.json 2>/dev/null || echo "  (No checkpoints found)"
    echo ""
done

echo ""

# ══════════════════════════════════════════════════════════════════
# PHASE 3: Evaluate Trained PPO on 7 Samples Per Dataset
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 3: PPO Evaluation (7 samples/dataset)"
echo "============================================================"

for DS in "${DATASETS[@]}"; do
    CKPT="${TRAIN_DIR}/${DS}/checkpoint_best.pt"
    if [ ! -f "${CKPT}" ]; then
        CKPT="${TRAIN_DIR}/${DS}/checkpoint_final.pt"
    fi
    if [ ! -f "${CKPT}" ]; then
        echo "  WARNING: No checkpoint for ${DS}, skipping PPO eval."
        continue
    fi

    echo "  Evaluating PPO on ${DS} (checkpoint: ${CKPT})..."
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader -i "${BEST_GPU}" 2>/dev/null || true

    "${PYTHON}" scripts/run_eval.py \
        --device "${DEVICE}" \
        --policy ppo \
        --checkpoint "${CKPT}" \
        --state-dim 483 \
        --max-samples ${EVAL_SAMPLES} \
        --max-rounds 5 \
        --datasets "${DS}" \
        --seed 42 \
        --load-in-8bit \
        --out-dir "${EVAL_PPO_DIR}/${DS}" 2>&1

    echo "  PPO eval on ${DS} done."
done

echo ""

# ══════════════════════════════════════════════════════════════════
# PHASE 4: Evaluate Heuristic Baseline on 7 Samples Per Dataset
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 4: Heuristic Baseline Evaluation (7 samples/dataset)"
echo "============================================================"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader -i "${BEST_GPU}" 2>/dev/null || true

"${PYTHON}" scripts/run_eval.py \
    --device "${DEVICE}" \
    --policy heuristic \
    --max-samples ${EVAL_SAMPLES} \
    --max-rounds 5 \
    --seed 42 \
    --load-in-8bit \
    --out-dir "${EVAL_HEURISTIC_DIR}" 2>&1

echo ""

# ══════════════════════════════════════════════════════════════════
# PHASE 5: Detailed PPO Walkthroughs (7 Samples Per Dataset)
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 5: Detailed PPO Walkthroughs (7 samples/dataset)"
echo "============================================================"

for DS in "${DATASETS[@]}"; do
    CKPT="${TRAIN_DIR}/${DS}/checkpoint_best.pt"
    if [ ! -f "${CKPT}" ]; then
        CKPT="${TRAIN_DIR}/${DS}/checkpoint_final.pt"
    fi
    if [ ! -f "${CKPT}" ]; then
        echo "  WARNING: No checkpoint for ${DS}, using heuristic fallback."
        POLICY_FLAG="--policy heuristic"
    else
        POLICY_FLAG="--policy ppo --checkpoint ${CKPT}"
    fi

    if [[ "${DS}" == "scienceqa" || "${DS}" == "math" ]]; then
        SPLIT="test"
    else
        SPLIT="val"
    fi

    DS_OUT="${WALKTHROUGH_DIR}/${DS}"
    mkdir -p "${DS_OUT}"

    for IDX in 0 1 2 3 4 5 6; do
        echo "  [${DS}] Walkthrough sample idx=${IDX}..."
        "${PYTHON}" scripts/inspect_pipeline_sample.py \
            --device "${DEVICE}" \
            --dataset "${DS}" \
            --split "${SPLIT}" \
            --sample-idx "${IDX}" \
            ${POLICY_FLAG} \
            --state-dim 483 \
            --max-rounds 5 \
            --load-in-8bit \
            --out-file "${DS_OUT}/walkthrough_${DS}_idx${IDX}.md" 2>&1
    done
    echo "  ${DS} walkthroughs complete."
done

echo ""

# ══════════════════════════════════════════════════════════════════
# PHASE 6: Merge PPO Traces & Generate Tables + Figures
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 6: Generate Tables, Figures & Visualizations"
echo "============================================================"

# Merge PPO eval traces into one directory
MERGED_TRACES="${DELIVERABLES}/merged_ppo_traces"
mkdir -p "${MERGED_TRACES}"
for DS in "${DATASETS[@]}"; do
    if [ -d "${EVAL_PPO_DIR}/${DS}/traces" ]; then
        cp "${EVAL_PPO_DIR}/${DS}/traces/"*.jsonl "${MERGED_TRACES}/" 2>/dev/null || true
    fi
done

# Find the best training_curves.json (use scienceqa as primary)
BEST_CURVES=""
for DS in "${DATASETS[@]}"; do
    if [ -f "${TRAIN_DIR}/${DS}/training_curves.json" ]; then
        BEST_CURVES="${TRAIN_DIR}/${DS}/training_curves.json"
        break
    fi
done

echo "  Generating tables from PPO traces..."
CURVES_FLAG=""
if [ -n "${BEST_CURVES}" ]; then
    CURVES_FLAG="--training-curves ${BEST_CURVES}"
fi

"${PYTHON}" scripts/generate_tables.py \
    --traces "${MERGED_TRACES}" \
    ${CURVES_FLAG} \
    --out-dir "${TABLES_DIR}" 2>&1

echo "  Generating self-correction visualizations..."
"${PYTHON}" scripts/visualize_self_correction.py \
    --traces "${MERGED_TRACES}" \
    --out-dir "${VIZ_DIR}" 2>&1

# Also generate tables from heuristic traces for comparison
if [ -d "${EVAL_HEURISTIC_DIR}/traces" ]; then
    echo "  Generating heuristic comparison tables..."
    "${PYTHON}" scripts/generate_tables.py \
        --traces "${EVAL_HEURISTIC_DIR}/traces" \
        --out-dir "${TABLES_DIR}/heuristic_comparison" 2>&1
fi

echo ""

# ══════════════════════════════════════════════════════════════════
# PHASE 7: Final Summary
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  PHASE 7: Final Deliverables Summary"
echo "============================================================"

# Create a master index file
cat > "${DELIVERABLES}/INDEX.md" << 'INDEXEOF'
# AMGoT-VQA Deliverables

## Directory Structure

```
deliverables/
├── INDEX.md                        (this file)
├── test_results/                   Unit & integration test output
│   ├── unit_test_output.txt
│   └── unit_test_status.txt
├── ppo_training/                   PPO training checkpoints & curves
│   ├── scienceqa/
│   ├── okvqa/
│   ├── vqa_introspect/
│   └── math/
├── eval_ppo/                       PPO evaluation traces (7 samples/dataset)
│   ├── scienceqa/
│   ├── okvqa/
│   ├── vqa_introspect/
│   └── math/
├── eval_heuristic/                 Heuristic baseline evaluation traces
│   └── traces/
├── walkthroughs_ppo/               Detailed per-sample Markdown walkthroughs (PPO policy)
│   ├── scienceqa/                  7 markdown files
│   ├── okvqa/                      7 markdown files
│   ├── vqa_introspect/             7 markdown files
│   └── math/                       7 markdown files
├── tables_and_figures/             Paper-ready tables and training curves figure
│   ├── table1_main_results.md
│   ├── table2_efficiency_faithfulness.md
│   ├── table3_agent_distribution.md
│   ├── table4_stopping_analysis.md
│   ├── figure1_training_curves.png
│   └── heuristic_comparison/
├── visualizations/                 Self-correction analysis
│   ├── self_correction_summary.md
│   ├── success_case.md
│   ├── failure_case.md
│   └── all_self_correction_cases.json
└── merged_ppo_traces/              Merged JSONL traces from PPO evaluation
```
INDEXEOF

echo ""
echo "  Deliverables directory contents:"
find "${DELIVERABLES}" -type f | sort | while read f; do
    SIZE=$(du -h "$f" | cut -f1)
    echo "    ${SIZE}  ${f#${REPO}/}"
done
echo ""

echo "  Final GPU memory state:"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || true
echo ""

echo "###################################################################"
echo "#  DELIVERABLES PIPELINE COMPLETE"
echo "#  Date: $(date)"
echo "#  Output: ${DELIVERABLES}/"
echo "###################################################################"
