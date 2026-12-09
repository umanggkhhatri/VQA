#!/usr/bin/env bash
# =============================================================================
# run_final_deliverables.sh — Full RL Training + Full Evaluation + Deliverables
#
# Runs on a single 80GB GPU (fp16, NO 8-bit quantization needed) inside 4-day max:
#   0. GPU memory probe (requires >= 40 GB free VRAM on an 80 GB GPU)
#   1. Unit & integration test suite verification
#   2. Full PPO RL training across all 4 datasets (RL_T.pdf Table 3 hyperparams)
#   3. 32 detailed PPO pipeline demos (8 diverse examples per dataset)
#   4. Comparison baselines (Heuristic + Random, 200 samples/ds) & 10 Ablations (50/ds)
#   5. Frozen-backbone baseline evaluation (full ScienceQA, OK-VQA, MATH + 10k Introspect)
#   6. Full disjoint AMGoT-VQA PPO evaluation (4,241 ScienceQA, 4,546 OK-VQA,
#      4,500 MATH, 5,000 VQA-Introspect) with incremental resume & live table/plot refresh
#   7. Self-correction analysis, final CSVs, 300-DPI graphs, logs & INDEX.md
#
# Excluded per user request:
#   - BLIP-2 vs Grounding DINO grounding comparison (NOT run)
#   - PDF project report (NOT generated)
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

# =============================================================================
# PHASE 0: GPU Memory Probe (Target 80 GB Free GPU)
# =============================================================================
echo "============================================================"
echo "  PHASE 0: GPU Memory Probe"
echo "============================================================"
nvidia-smi
echo ""

MIN_FREE_MIB=40000
BEST_GPU=-1
BEST_FREE=0

for GPU_IDX in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
    FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPU_IDX}")
    TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU_IDX}")
    echo "  GPU ${GPU_IDX}: ${FREE_MIB} MiB free / ${TOTAL_MIB} MiB total"
    if [[ "${FREE_MIB}" -gt "${BEST_FREE}" ]]; then
        BEST_FREE="${FREE_MIB}"
        BEST_GPU="${GPU_IDX}"
    fi
done

if [[ "${BEST_GPU}" -eq -1 || "${BEST_FREE}" -lt "${MIN_FREE_MIB}" ]]; then
    echo "ERROR: Expected >= ${MIN_FREE_MIB} MiB free on an 80 GB GPU; best was GPU ${BEST_GPU} (${BEST_FREE} MiB)."
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
DEVICE="cuda:0"
echo "  >>> Pinned CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (${BEST_FREE} MiB free)"
echo ""

# =============================================================================
# Deliverable Folder Layout
# =============================================================================
OUT_ROOT="results/final_deliverables"
CKPT_DIR="${OUT_ROOT}/checkpoints"
CSV_DIR="${OUT_ROOT}/csv_results"
GRAPH_DIR="${OUT_ROOT}/graphs_300dpi"
DEMO_DIR="${OUT_ROOT}/pipeline_demos"
RAW_DIR="${OUT_ROOT}/raw_outputs"
LOG_DIR="${OUT_ROOT}/logs"

PPO_EVAL_DIR="${RAW_DIR}/ppo_eval"
HEUR_EVAL_DIR="${RAW_DIR}/heuristic_eval"
RAND_EVAL_DIR="${RAW_DIR}/random_eval"
ABL_DIR="${RAW_DIR}/ablations"
BASE_DIR="${RAW_DIR}/frozen_baseline"
BASE_VI_DIR="${RAW_DIR}/frozen_baseline_vqaintrospect"
SELF_CORR_DIR="${RAW_DIR}/self_correction"
TABLES_TMP="${RAW_DIR}/tables_workspace"

mkdir -p "${CKPT_DIR}" "${CSV_DIR}" "${GRAPH_DIR}" "${DEMO_DIR}" \
         "${RAW_DIR}" "${LOG_DIR}" "${PPO_EVAL_DIR}/traces" \
         "${HEUR_EVAL_DIR}/traces" "${RAND_EVAL_DIR}/traces" \
         "${ABL_DIR}" "${BASE_DIR}" "${BASE_VI_DIR}" \
         "${SELF_CORR_DIR}" "${TABLES_TMP}" logs

refresh_deliverables() {
    echo "  >>> Refreshing CSV tables, 300-DPI graphs, and self-correction analysis..."
    BASE_FLAG=""
    if [[ -f "${BASE_DIR}/baseline_100pct_results.json" ]]; then
        BASE_FLAG="--baseline-json ${BASE_DIR}/baseline_100pct_results.json"
    fi

    "${PYTHON}" scripts/generate_tables.py \
        --traces "${PPO_EVAL_DIR}/traces" \
        --training-curves "${CKPT_DIR}/scienceqa/training_curves.json" \
        --training-curves-dir "${CKPT_DIR}" \
        --ablation-dir "${ABL_DIR}" \
        ${BASE_FLAG} \
        --compare-traces "Random=${RAND_EVAL_DIR}/traces" "Heuristic=${HEUR_EVAL_DIR}/traces" "AMGoT-VQA (PPO)=${PPO_EVAL_DIR}/traces" \
        --out-dir "${TABLES_TMP}" 2>&1 | tee "${LOG_DIR}/generate_tables.log"

    if ls "${PPO_EVAL_DIR}/traces/"*.jsonl >/dev/null 2>&1; then
        "${PYTHON}" scripts/visualize_self_correction.py \
            --traces "${PPO_EVAL_DIR}/traces" \
            --out-dir "${SELF_CORR_DIR}" 2>&1 | tee "${LOG_DIR}/self_correction.log"
    fi

    # Collect all CSVs into csv_results/ and all PNGs into graphs_300dpi/
    find "${TABLES_TMP}" "${ABL_DIR}" "${DEMO_DIR}" \
        -maxdepth 2 -name "*.csv" -exec cp -f {} "${CSV_DIR}/" \; 2>/dev/null || true
    for f in "${PPO_EVAL_DIR}"/eval_summary*.csv; do
        [[ -f "$f" ]] && cp -f "$f" "${CSV_DIR}/ppo_$(basename "$f")"
    done
    for f in "${HEUR_EVAL_DIR}"/eval_summary*.csv; do
        [[ -f "$f" ]] && cp -f "$f" "${CSV_DIR}/heuristic_$(basename "$f")"
    done
    for f in "${RAND_EVAL_DIR}"/eval_summary*.csv; do
        [[ -f "$f" ]] && cp -f "$f" "${CSV_DIR}/random_$(basename "$f")"
    done
    find "${TABLES_TMP}" -maxdepth 2 -name "*.png" -exec cp -f {} "${GRAPH_DIR}/" \; 2>/dev/null || true

    # Export unified frozen baseline CSV if available
    "${PYTHON}" -c "
import csv, json
from pathlib import Path
rows = []
for p in [Path('${BASE_DIR}/baseline_100pct_results.json'), Path('${BASE_VI_DIR}/baseline_20pct_results.json'), Path('${BASE_VI_DIR}/baseline_100pct_results.json')]:
    if p.is_file():
        d = json.loads(p.read_text())
        for ds, info in d.get('datasets', {}).items():
            rows.append({'dataset': ds, **info})
if rows:
    keys = list(rows[0].keys())
    with open('${CSV_DIR}/frozen_baseline_results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
" 2>/dev/null || true
}

echo "###################################################################"
echo "#  AMGoT-VQA FINAL DELIVERABLES FULL RUN"
echo "#  Node: $(hostname) | GPU: ${BEST_GPU} (${BEST_FREE} MiB free)"
echo "#  Start: $(date)"
echo "#  Output: ${OUT_ROOT}/"
echo "###################################################################"
echo ""

# =============================================================================
# PHASE 1: Unit & Integration Tests
# =============================================================================
echo "============================================================"
echo "  PHASE 1: Unit & Integration Tests"
echo "============================================================"
set +e
"${PYTEST}" tests/ -v \
    --ignore=tests/test_real_models.py \
    --ignore=tests/test_real_gpu_integration.py \
    --tb=short 2>&1 | tee "${LOG_DIR}/unit_test_output.txt"
UNIT_EXIT=${PIPESTATUS[0]}
set -e
echo "UNIT_EXIT=${UNIT_EXIT}" > "${LOG_DIR}/unit_test_status.txt"
echo ""

# =============================================================================
# PHASE 2: Full RL (PPO) Training on All 4 Datasets (RL_T.pdf Table 3)
# =============================================================================
echo "============================================================"
echo "  PHASE 2: Full PPO Meta-Controller Training"
echo "============================================================"
DATASETS=("scienceqa" "okvqa" "vqa_introspect" "math")

for DS in "${DATASETS[@]}"; do
    if [[ "${DS}" == "scienceqa" ]]; then
        SPLIT="validation"
        TRAIN_SAMPLES=1000
        TRAIN_EPISODES=1000
    elif [[ "${DS}" == "math" ]]; then
        SPLIT="test"
        TRAIN_SAMPLES=500
        TRAIN_EPISODES=500
    else
        SPLIT="val"
        TRAIN_SAMPLES=500
        TRAIN_EPISODES=500
    fi

    DS_CKPT="${CKPT_DIR}/${DS}"
    mkdir -p "${DS_CKPT}"

    echo "------------------------------------------------------------"
    echo "  Training PPO: dataset=${DS} split=${SPLIT} samples=${TRAIN_SAMPLES} episodes=${TRAIN_EPISODES}"
    echo "  Start: $(date)"
    echo "------------------------------------------------------------"

    "${PYTHON}" -m amgot_vqa.controller.train_controller \
        --config configs/ppo.yaml \
        --real-models \
        --dataset "${DS}" \
        --split "${SPLIT}" \
        --max-samples "${TRAIN_SAMPLES}" \
        --episodes "${TRAIN_EPISODES}" \
        --device "${DEVICE}" \
        --state-dim 483 \
        --out-dir "${DS_CKPT}" 2>&1 | tee "${DS_CKPT}/training_log.txt"

    cp -f "${DS_CKPT}/training_log.txt" "${LOG_DIR}/ppo_train_${DS}.log"
    echo "  Completed PPO training on ${DS}: $(date)"
done

refresh_deliverables

# =============================================================================
# PHASE 3: Complete Pipeline Demos (8 Examples x 4 Datasets = 32 Walkthroughs)
# =============================================================================
echo "============================================================"
echo "  PHASE 3: Pipeline Demos (8 Examples x 4 Datasets = 32)"
echo "============================================================"
"${PYTHON}" scripts/batch_walkthrough.py \
    --device "${DEVICE}" \
    --policy ppo \
    --checkpoints-dir "${CKPT_DIR}" \
    --samples-per-dataset 8 \
    --offset 500 \
    --stride 50 \
    --max-rounds 6 \
    --state-dim 483 \
    --out-dir "${DEMO_DIR}" 2>&1 | tee "${LOG_DIR}/pipeline_demos.log"

refresh_deliverables

# =============================================================================
# PHASE 4: Comparison Baselines (Heuristic + Random) & Component Ablations
# =============================================================================
echo "============================================================"
echo "  PHASE 4: Heuristic, Random & 10-Component Ablations"
echo "============================================================"

# Disjoint eval splits: scienceqa/test offset=0; single-split datasets offset=500
for DS in "${DATASETS[@]}"; do
    OFFSET=500
    if [[ "${DS}" == "scienceqa" ]]; then
        OFFSET=0
    fi
    "${PYTHON}" scripts/run_eval.py \
        --device "${DEVICE}" \
        --policy heuristic \
        --split auto \
        --offset "${OFFSET}" \
        --max-samples 200 \
        --max-rounds 6 \
        --datasets "${DS}" \
        --resume \
        --out-dir "${HEUR_EVAL_DIR}" 2>&1 | tee "${LOG_DIR}/heuristic_${DS}.log"

    "${PYTHON}" scripts/run_eval.py \
        --device "${DEVICE}" \
        --policy random \
        --split auto \
        --offset "${OFFSET}" \
        --max-samples 200 \
        --max-rounds 6 \
        --datasets "${DS}" \
        --resume \
        --out-dir "${RAND_EVAL_DIR}" 2>&1 | tee "${LOG_DIR}/random_${DS}.log"
done

"${PYTHON}" scripts/run_ablations.py \
    --device "${DEVICE}" \
    --split auto \
    --offset 500 \
    --max-samples 50 \
    --max-rounds 6 \
    --out-dir "${ABL_DIR}" 2>&1 | tee "${LOG_DIR}/ablations.log"

refresh_deliverables

# =============================================================================
# PHASE 5: Frozen-Backbone Baseline Full Evaluation
# =============================================================================
echo "============================================================"
echo "  PHASE 5: Frozen-Backbone Baseline Evaluation"
echo "============================================================"
"${PYTHON}" scripts/evaluate_baseline_subset.py \
    --device "${DEVICE}" \
    --sample-ratio 1.0 \
    --seed 42 \
    --datasets scienceqa okvqa math \
    --output-dir "${BASE_DIR}" 2>&1 | tee "${LOG_DIR}/frozen_baseline_full.log"

"${PYTHON}" scripts/evaluate_baseline_subset.py \
    --device "${DEVICE}" \
    --max-samples 10000 \
    --seed 42 \
    --datasets vqa_introspect \
    --output-dir "${BASE_VI_DIR}" 2>&1 | tee "${LOG_DIR}/frozen_baseline_vqaintrospect.log"

refresh_deliverables

# =============================================================================
# PHASE 6: Full Disjoint AMGoT-VQA PPO Evaluation (With Incremental Refresh)
# =============================================================================
echo "============================================================"
echo "  PHASE 6: Full Disjoint PPO Evaluation"
echo "============================================================"

# 6a. ScienceQA Test (all 4,241 samples — disjoint from validation training)
"${PYTHON}" scripts/run_eval.py \
    --device "${DEVICE}" \
    --policy ppo \
    --checkpoint "${CKPT_DIR}/scienceqa/checkpoint_best.pt" \
    --state-dim 483 \
    --split test \
    --offset 0 \
    --max-rounds 6 \
    --datasets scienceqa \
    --resume \
    --out-dir "${PPO_EVAL_DIR}" 2>&1 | tee "${LOG_DIR}/ppo_eval_scienceqa.log"
refresh_deliverables

# 6b. OK-VQA Val (all 4,546 disjoint samples after first 500 train samples)
"${PYTHON}" scripts/run_eval.py \
    --device "${DEVICE}" \
    --policy ppo \
    --checkpoint "${CKPT_DIR}/okvqa/checkpoint_best.pt" \
    --state-dim 483 \
    --split val \
    --offset 500 \
    --max-rounds 6 \
    --datasets okvqa \
    --resume \
    --out-dir "${PPO_EVAL_DIR}" 2>&1 | tee "${LOG_DIR}/ppo_eval_okvqa.log"
refresh_deliverables

# 6c. MATH Test (all 4,500 disjoint samples after first 500 train samples)
"${PYTHON}" scripts/run_eval.py \
    --device "${DEVICE}" \
    --policy ppo \
    --checkpoint "${CKPT_DIR}/math/checkpoint_best.pt" \
    --state-dim 483 \
    --split test \
    --offset 500 \
    --max-rounds 6 \
    --datasets math \
    --resume \
    --out-dir "${PPO_EVAL_DIR}" 2>&1 | tee "${LOG_DIR}/ppo_eval_math.log"
refresh_deliverables

# 6d. VQA-Introspect Val (5,000 disjoint samples after first 500 train samples;
#     all 71,714 samples at ~12s/sample would exceed the 4-day cluster MaxWall)
"${PYTHON}" scripts/run_eval.py \
    --device "${DEVICE}" \
    --policy ppo \
    --checkpoint "${CKPT_DIR}/vqa_introspect/checkpoint_best.pt" \
    --state-dim 483 \
    --split val \
    --offset 500 \
    --max-samples 5000 \
    --max-rounds 6 \
    --datasets vqa_introspect \
    --resume \
    --out-dir "${PPO_EVAL_DIR}" 2>&1 | tee "${LOG_DIR}/ppo_eval_vqa_introspect.log"
refresh_deliverables

# =============================================================================
# PHASE 7: Final Manifest & Logs Snapshot
# =============================================================================
cat > "${OUT_ROOT}/INDEX.md" << 'INDEXEOF'
# AMGoT-VQA Final Deliverables

Generated from real frozen backbones (`blip2_3b`, `Qwen/Qwen2.5-3B-Instruct`, `all-MiniLM-L6-v2`) on an 80 GB NVIDIA A100 GPU.

## Contents
- `checkpoints/` — Trained PPO `checkpoint_best.pt`, `checkpoint_final.pt`, `training_curves.json`, and `training_log.txt` for `scienceqa`, `okvqa`, `vqa_introspect`, and `math`
- `csv_results/` — CSV results tables (`table0_method_comparison.csv`, `table1_main_results.csv`, `table2_efficiency_faithfulness.csv`, `table3_agent_distribution.csv`, `table4_stopping_analysis.csv`, `ablation_table.csv`, `eval_summary.csv`, `frozen_baseline_results.csv`, `training_curves_summary_*.csv`, `walkthrough_summary.csv`)
- `graphs_300dpi/` — High-resolution 300 DPI PNG plots (PPO training curves per dataset, method accuracy comparison, operation/agent distribution, adaptive stopping analysis, ablation impact)
- `pipeline_demos/` — 32 step-by-step pipeline walkthrough reports (8 diverse examples per dataset) + `walkthrough_summary.csv`
- `raw_outputs/` — Full JSONL reasoning traces, JSON results, ablation outputs, and self-correction cases
- `logs/` — Full training, evaluation, ablation, and unit-test logs

## Intentionally Excluded (Per Request)
- BLIP-2 vs Grounding DINO grounding comparison
- Project Report PDF
INDEXEOF

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    cp -f "/home/shivangk_iitp/VQA/logs/final_deliverables_${SLURM_JOB_ID}.out" "${LOG_DIR}/" 2>/dev/null || true
    cp -f "/home/shivangk_iitp/VQA/logs/final_deliverables_${SLURM_JOB_ID}.err" "${LOG_DIR}/" 2>/dev/null || true
fi

echo "###################################################################"
echo "#  FINAL DELIVERABLES COMPLETE: $(date)"
echo "#  Directory: ${OUT_ROOT}/"
echo "###################################################################"
