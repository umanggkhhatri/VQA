#!/usr/bin/env bash
# =============================================================================
# run_validate_pipeline.sh — Validate full AMGoT-VQA pipeline end-to-end
#
# Resumes from previous run:
#   - scienceqa PPO training already done (checkpoint exists)
#   - Trains PPO on okvqa (split=val) and math (split=test)
#   - Runs trained PPO on 3 samples from each dataset
#   - Runs 1 detailed walkthrough per dataset with trained PPO
#   - Generates tables from traces
#   - Verifies end-to-end correctness before final report run
# =============================================================================

set -euo pipefail

REPO="/home/shivangk_iitp/VQA"
CONDA_ENV="/home/shivangk_iitp/.conda/envs/smarter"
PYTHON="${CONDA_ENV}/bin/python"
PYTEST="${CONDA_ENV}/bin/pytest"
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${REPO}"

# ══════════════════════════════════════════════════════════════════
# GPU PROBE — find GPU with most free VRAM (need >= 16 GB)
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  GPU MEMORY PROBE"
echo "============================================================"
nvidia-smi
echo ""

MIN_FREE_MIB=16000
BEST_GPU=-1
BEST_FREE=0

for GPU_IDX in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
    FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPU_IDX}")
    TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU_IDX}")
    echo "  GPU ${GPU_IDX}: ${FREE_MIB} MiB free / ${TOTAL_MIB} MiB total"
    if [ "${FREE_MIB}" -gt "${BEST_FREE}" ]; then
        BEST_FREE="${FREE_MIB}"
        BEST_GPU="${GPU_IDX}"
    fi
done

echo ""
if [ "${BEST_GPU}" -eq -1 ] || [ "${BEST_FREE}" -lt "${MIN_FREE_MIB}" ]; then
    echo "  ABORT: No GPU with >= ${MIN_FREE_MIB} MiB free. Best: GPU ${BEST_GPU} = ${BEST_FREE} MiB."
    exit 1
fi

echo "  >>> Pinning CUDA_VISIBLE_DEVICES=${BEST_GPU} (${BEST_FREE} MiB free)"
export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
DEVICE="cuda:0"
echo ""

DELIVERABLES="results/deliverables"
TRAIN_DIR="${DELIVERABLES}/ppo_training"
EVAL_DIR="${DELIVERABLES}/eval_validation"
WALK_DIR="${DELIVERABLES}/walkthroughs_validation"
TABLES_DIR="${DELIVERABLES}/tables_validation"

mkdir -p "${TRAIN_DIR}" "${EVAL_DIR}" "${WALK_DIR}" "${TABLES_DIR}" logs

echo "###################################################################"
echo "#  AMGoT-VQA PIPELINE VALIDATION RUN"
echo "#  Node: $(hostname)  |  GPU: ${BEST_GPU} (${BEST_FREE} MiB free)"
echo "#  Date: $(date)"
echo "###################################################################"
echo ""

# ══════════════════════════════════════════════════════════════════
# STEP 1: Check existing scienceqa checkpoint, train okvqa & math
# ══════════════════════════════════════════════════════════════════

# -- scienceqa: already trained --
SCIENCEQA_CKPT="${TRAIN_DIR}/scienceqa/checkpoint_best.pt"
if [ -f "${SCIENCEQA_CKPT}" ]; then
    echo "  [scienceqa] Checkpoint already exists: ${SCIENCEQA_CKPT}"
    echo "  Skipping training."
else
    echo "  [scienceqa] Training PPO (100 ep, 50 samples)..."
    mkdir -p "${TRAIN_DIR}/scienceqa"
    "${PYTHON}" -m amgot_vqa.controller.train_controller \
        --config configs/ppo.yaml --real-models \
        --dataset scienceqa --split test \
        --max-samples 50 --episodes 100 \
        --device "${DEVICE}" --state-dim 483 --load-in-8bit \
        --out-dir "${TRAIN_DIR}/scienceqa" 2>&1 | tee "${TRAIN_DIR}/scienceqa/training_log.txt"
fi
echo ""

# -- okvqa: needs training (split=val, NOT validation) --
OKVQA_CKPT="${TRAIN_DIR}/okvqa/checkpoint_best.pt"
if [ -f "${OKVQA_CKPT}" ]; then
    echo "  [okvqa] Checkpoint already exists: ${OKVQA_CKPT}"
    echo "  Skipping training."
else
    echo "  [okvqa] Training PPO (100 ep, 50 samples, split=val)..."
    mkdir -p "${TRAIN_DIR}/okvqa"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || true
    "${PYTHON}" -m amgot_vqa.controller.train_controller \
        --config configs/ppo.yaml --real-models \
        --dataset okvqa --split val \
        --max-samples 50 --episodes 100 \
        --device "${DEVICE}" --state-dim 483 --load-in-8bit \
        --out-dir "${TRAIN_DIR}/okvqa" 2>&1 | tee "${TRAIN_DIR}/okvqa/training_log.txt"
fi
echo ""

# -- math: needs training --
MATH_CKPT="${TRAIN_DIR}/math/checkpoint_best.pt"
if [ -f "${MATH_CKPT}" ]; then
    echo "  [math] Checkpoint already exists: ${MATH_CKPT}"
    echo "  Skipping training."
else
    echo "  [math] Training PPO (100 ep, 50 samples, split=test)..."
    mkdir -p "${TRAIN_DIR}/math"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || true
    "${PYTHON}" -m amgot_vqa.controller.train_controller \
        --config configs/ppo.yaml --real-models \
        --dataset math --split test \
        --max-samples 50 --episodes 100 \
        --device "${DEVICE}" --state-dim 483 --load-in-8bit \
        --out-dir "${TRAIN_DIR}/math" 2>&1 | tee "${TRAIN_DIR}/math/training_log.txt"
fi
echo ""

echo "============================================================"
echo "  TRAINING SUMMARY"
echo "============================================================"
for DS in scienceqa okvqa math; do
    CKPT="${TRAIN_DIR}/${DS}/checkpoint_best.pt"
    if [ -f "${CKPT}" ]; then
        SIZE=$(du -h "${CKPT}" | cut -f1)
        echo "  ${DS}: ${CKPT} (${SIZE})"
    else
        CKPT="${TRAIN_DIR}/${DS}/checkpoint_final.pt"
        if [ -f "${CKPT}" ]; then
            SIZE=$(du -h "${CKPT}" | cut -f1)
            echo "  ${DS}: ${CKPT} (${SIZE}) [final, no best]"
        else
            echo "  ${DS}: NO CHECKPOINT FOUND"
        fi
    fi
done
echo ""

# ══════════════════════════════════════════════════════════════════
# STEP 2: Run PPO evaluation on 3 samples per dataset
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  STEP 2: PPO Evaluation (3 samples/dataset)"
echo "============================================================"

MERGED_TRACES="${EVAL_DIR}/traces"
mkdir -p "${MERGED_TRACES}"

for DS in scienceqa okvqa math; do
    CKPT="${TRAIN_DIR}/${DS}/checkpoint_best.pt"
    [ ! -f "${CKPT}" ] && CKPT="${TRAIN_DIR}/${DS}/checkpoint_final.pt"
    if [ ! -f "${CKPT}" ]; then
        echo "  [${DS}] No checkpoint, skipping eval."
        continue
    fi

    # Correct split for each dataset
    case "${DS}" in
        scienceqa) SPLIT="test" ;;
        okvqa)     SPLIT="val" ;;
        math)      SPLIT="test" ;;
    esac

    echo "  [${DS}] Evaluating PPO (3 samples, split=${SPLIT})..."
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || true

    "${PYTHON}" scripts/run_eval.py \
        --device "${DEVICE}" \
        --policy ppo --checkpoint "${CKPT}" \
        --state-dim 483 --max-samples 3 --max-rounds 5 \
        --datasets "${DS}" --split "${SPLIT}" \
        --seed 42 --load-in-8bit \
        --out-dir "${EVAL_DIR}/${DS}" 2>&1

    # Copy traces to merged dir
    if [ -d "${EVAL_DIR}/${DS}/traces" ]; then
        cp "${EVAL_DIR}/${DS}/traces/"*.jsonl "${MERGED_TRACES}/" 2>/dev/null || true
    fi

    echo "  [${DS}] PPO eval done."
    echo ""
done

# ══════════════════════════════════════════════════════════════════
# STEP 3: One detailed walkthrough per dataset with trained PPO
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  STEP 3: PPO Walkthroughs (1 sample/dataset)"
echo "============================================================"

for DS in scienceqa okvqa math; do
    CKPT="${TRAIN_DIR}/${DS}/checkpoint_best.pt"
    [ ! -f "${CKPT}" ] && CKPT="${TRAIN_DIR}/${DS}/checkpoint_final.pt"

    case "${DS}" in
        scienceqa) SPLIT="test" ;;
        okvqa)     SPLIT="val" ;;
        math)      SPLIT="test" ;;
    esac

    if [ -f "${CKPT}" ]; then
        POLICY_ARGS="--policy ppo --checkpoint ${CKPT}"
    else
        POLICY_ARGS="--policy heuristic"
    fi

    echo "  [${DS}] Walkthrough idx=0 (split=${SPLIT})..."
    "${PYTHON}" scripts/inspect_pipeline_sample.py \
        --device "${DEVICE}" \
        --dataset "${DS}" --split "${SPLIT}" \
        --sample-idx 0 ${POLICY_ARGS} \
        --state-dim 483 --max-rounds 5 --load-in-8bit \
        --out-file "${WALK_DIR}/walkthrough_${DS}_idx0.md" 2>&1

    echo "  [${DS}] Walkthrough done."
    echo ""
done

# ══════════════════════════════════════════════════════════════════
# STEP 4: Generate tables from traces
# ══════════════════════════════════════════════════════════════════
echo "============================================================"
echo "  STEP 4: Generate Tables & Figures"
echo "============================================================"

BEST_CURVES=""
for DS in scienceqa okvqa math; do
    if [ -f "${TRAIN_DIR}/${DS}/training_curves.json" ]; then
        BEST_CURVES="${TRAIN_DIR}/${DS}/training_curves.json"
        break
    fi
done

CURVES_FLAG=""
[ -n "${BEST_CURVES}" ] && CURVES_FLAG="--training-curves ${BEST_CURVES}"

"${PYTHON}" scripts/generate_tables.py \
    --traces "${MERGED_TRACES}" \
    ${CURVES_FLAG} \
    --out-dir "${TABLES_DIR}" 2>&1

echo ""

# ══════════════════════════════════════════════════════════════════
# FINAL: Summary
# ══════════════════════════════════════════════════════════════════
echo "###################################################################"
echo "#  VALIDATION COMPLETE"
echo "#  Date: $(date)"
echo "###################################################################"
echo ""
echo "  Results:"
find "${DELIVERABLES}" -type f -newer "${DELIVERABLES}/ppo_training/scienceqa/checkpoint_best.pt" | sort | while read f; do
    SIZE=$(du -h "$f" | cut -f1)
    echo "    ${SIZE}  ${f#${REPO}/}"
done
echo ""
echo "  GPU final state:"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || true
