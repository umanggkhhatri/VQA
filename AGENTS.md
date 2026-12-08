# AGENTS.md — Operating AMGoT-VQA on PARAM-Rudra (IITP HPC)

This file defines exact instructions and guardrails for AI coding agents controlling the **PARAM-Rudra** SLURM cluster to sync code, inspect GPU availability, reserve GPUs, and run AMGoT-VQA tests, walkthroughs, baselines, and PPO training.

---

## 1. Environment & Path Reference

### Local Workstation (macOS)
- **Repository:** `/Users/shivangkarthikey/Desktop/Projects/BTP2`
- **SSH Host Alias:** `paramrudra` (`paramrudra.iitp.ac.in`, port `4422`, user `shivangk_iitp`, configured in `~/.ssh/config`)

### Remote Cluster (PARAM-Rudra)
- **Repository:** `/home/shivangk_iitp/VQA`
- **Conda Environment:** `/home/shivangk_iitp/.conda/envs/smarter`
  - **Python:** `/home/shivangk_iitp/.conda/envs/smarter/bin/python`
  - **Pytest:** `/home/shivangk_iitp/.conda/envs/smarter/bin/pytest`
- **Scratch Caches (compute nodes have NO internet access):**
  - **HuggingFace / SentenceTransformer Cache:** `/scratch/shivangk_iitp/hf_cache`
  - **Pre-downloaded Arrow Datasets:** `/scratch/shivangk_iitp/amgot_datasets`
- **Cluster Runner & SLURM Script:**
  - [run_on_cluster.sh](run_on_cluster.sh)
  - [run_gpu.slurm](run_gpu.slurm)

---

## 2. Non-Negotiable Operational Rules

1. **You CAN and SHOULD run tests (including real-model GPU tests) on PARAM-Rudra GPUs** by connecting via bash `ssh paramrudra` (which lands on `login01`).
2. **Never run GPU or heavy Python jobs on `login01`.** Only use `login01` for `git`, `sinfo`, `scontrol`, `squeue`, `srun`, `sbatch`, and file inspection.
3. **Never SSH directly to compute nodes** to bypass SLURM. Always allocate via `srun` or `sbatch`.
4. **Check available GPU RAM before running:** Real backbones (`blip2_3b` + `qwen2.5-3b` + `MiniLM`) need sufficient free VRAM (~16–20+ GB free). Check node/GPU availability first, and inside any session check `nvidia-smi` (if GPU 0 has ~68–70 GiB used by another job, pin `CUDA_VISIBLE_DEVICES` to the empty GPU).
5. **20-Second Rule — Never wait for slow queues or long GPU runs:**
   - **If no GPU with enough available RAM is immediately free, OR if the execution will take more than ~20 seconds** (real model loading, GPU tests, walkthroughs, baselines, training): **do NOT wait or poll in a loop**.
   - **Submit via `sbatch` and end your chat turn immediately:** give the user the SLURM `<JOBID>` and output/log file paths, and **ask the user to reply when execution is done** so you can inspect the logs/results afterwards.
6. **Never write model weights or datasets to `/home/shivangk_iitp`**. Always keep `HF_HOME` / `AMGOT_DATA_DIR` under `/scratch/shivangk_iitp/`.
7. **Compute nodes are offline.** Always set `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1` (as in `run_on_cluster.sh`). If a new model or dataset is needed, download it on the local Mac via `scripts/download_models.py` / `scripts/download_datasets.py` and `rsync` it to `/scratch/shivangk_iitp/`.
8. **Always sync code before remote runs**, and verify `Active Backbone Status` shows `REAL` (never silent mock fallbacks when running GPU experiments).
9. **Always test with REAL models and REAL datasets on the cluster.** Never submit mock/synthetic tests to SLURM GPU jobs. Mock tests run locally on the Mac for quick iteration only. When the user asks to "run tests" or "check on GPU", always use `run_on_cluster.sh real` or `run_on_cluster.sh all` (which includes real-model verification), never `unit` alone. Unit tests with mocks are for local development only.

---

## 3. Syncing Code & Downloading New Assets

### Push Code Changes from Mac → PARAM-Rudra
```bash
rsync -avz /Users/shivangkarthikey/Desktop/Projects/BTP2/src/ paramrudra:/home/shivangk_iitp/VQA/src/
rsync -avz /Users/shivangkarthikey/Desktop/Projects/BTP2/tests/ paramrudra:/home/shivangk_iitp/VQA/tests/
rsync -avz /Users/shivangkarthikey/Desktop/Projects/BTP2/scripts/ paramrudra:/home/shivangk_iitp/VQA/scripts/
rsync -avz /Users/shivangkarthikey/Desktop/Projects/BTP2/configs/ paramrudra:/home/shivangk_iitp/VQA/configs/
rsync -avz /Users/shivangkarthikey/Desktop/Projects/BTP2/run_on_cluster.sh /Users/shivangkarthikey/Desktop/Projects/BTP2/run_gpu.slurm paramrudra:/home/shivangk_iitp/VQA/
```

### Pull Results / Logs Back from PARAM-Rudra → Mac
```bash
rsync -avz paramrudra:/home/shivangk_iitp/VQA/results/ /Users/shivangkarthikey/Desktop/Projects/BTP2/results/
rsync -avz paramrudra:/home/shivangk_iitp/VQA/logs/ /Users/shivangkarthikey/Desktop/Projects/BTP2/logs/
```

### Adding Models or Datasets (Run on Mac with Internet, Then Sync to `/scratch`)
```bash
python scripts/download_models.py --cache-dir /tmp/hf_model_cache
rsync -avz /tmp/hf_model_cache/ paramrudra:/scratch/shivangk_iitp/hf_cache/

python scripts/download_datasets.py --out-dir /tmp/amgot_datasets
rsync -avz /tmp/amgot_datasets/ paramrudra:/scratch/shivangk_iitp/amgot_datasets/
```

---

## 4. Checking GPU Availability & Requesting GPUs

Connect to the login node:
```bash
ssh paramrudra
```

### Step A — Inspect GPU Partition & Per-Node GPU Allocation
> **Syntax rule:** `scontrol show node` requires **comma-separated** node names (spaces fail with `too many arguments for keyword:show`).

```bash
sinfo -p gpu
scontrol show node $(sinfo -p gpu -h -o "%n" | paste -sd,) | grep -E "NodeName=|State=|CfgTRES=|AllocTRES="
```

If all `gpu` nodes look busy, inspect other partitions and running job time remaining:
```bash
sinfo -o "%15P %5a %12l %5D %6t %20G %N"
squeue -p gpu -o "%.10i %.12u %.2t %.10M %.10l %.10b %R"
```

**How to read `scontrol` output:**
- A node is **schedulable** only if `State=` is `IDLE` or `MIXED` (ignore `ALLOCATED`, `DOWN`, `DRAIN`, or `MIXED+DRAIN` — SLURM will NOT place new jobs on drained nodes even if GPUs appear unallocated).
- Compare `CfgTRES=...gres/gpu=2` vs `AllocTRES=...gres/gpu=<N>`. If `<N> < 2` (or `gres/gpu=` is absent from `AllocTRES`), at least `2 - N` GPUs are free on that node.

### Step B — Request a GPU Allocation

* **Option 1: Interactive `srun` (targeted node when a specific node is confirmed free):**
  ```bash
  srun -p gpu --nodelist=<FREE_NODE> --nodes=1 --gres=gpu:1 --ntasks=1 --time=01:00:00 --pty bash
  ```
* **Option 2: Interactive `srun` (queue for next available GPU on any node):**
  ```bash
  srun -p gpu --nodes=1 --gres=gpu:1 --ntasks=1 --time=01:00:00 --pty bash
  ```
* **Option 3: Non-interactive `sbatch` (recommended when queue wait is long or SSH might drop):**
  ```bash
  cd /home/shivangk_iitp/VQA
  sbatch run_gpu.slurm all          # or: unit | real | walkthrough | baseline
  squeue -u $USER
  ```
  Batch logs write to `/home/shivangk_iitp/VQA/logs/amgot_gpu_<JOBID>.out` and `.err`. Cancel with `scancel <JOBID>`.

---

## 5. Mandatory Setup Inside a GPU Session (`srun`)

SLURM `srun` starts a fresh shell in `~` (`/home/shivangk_iitp`). Always run these checks first:

### 1. Check `nvidia-smi` and Pin Free GPU
Some GPU nodes (e.g., `ragpu005`, 2× NVIDIA A100 80GB) may expose both GPUs while another job occupies GPU 0 (~68–70 GiB used). Check before running Python:
```bash
nvidia-smi
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
```
If multiple GPUs are listed and GPU `1` is empty (`0MiB`) while GPU `0` is heavily occupied, pin to GPU `1` (and still pass `--device cuda:0` to scripts, since CUDA re-indexes the single visible device to `0`):
```bash
export CUDA_VISIBLE_DEVICES=1
```
*(Use `0` if GPU `0` is the empty one, or skip if SLURM already isolated `CUDA_VISIBLE_DEVICES` to a single free GPU.)*

### 2. Export Cluster Environment Variables
```bash
cd /home/shivangk_iitp/VQA

export PY="/home/shivangk_iitp/.conda/envs/smarter/bin/python"
export PYTEST="/home/shivangk_iitp/.conda/envs/smarter/bin/pytest"

export HF_CACHE="/scratch/shivangk_iitp/hf_cache"
export DATA_CACHE="/scratch/shivangk_iitp/amgot_datasets"
export HF_HOME="${HF_CACHE}"
export HF_HUB_CACHE="${HF_CACHE}"
export HUGGINGFACE_HUB_CACHE="${HF_CACHE}"
export TRANSFORMERS_CACHE="${HF_CACHE}"
export SENTENCE_TRANSFORMERS_HOME="${HF_CACHE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AMGOT_DATA_DIR="${DATA_CACHE}"
export PYTHONPATH="/home/shivangk_iitp/VQA/src:/home/shivangk_iitp/VQA:${PYTHONPATH:-}"
```

---

## 6. Standard Execution Workflows

### Option A — Use the Unified Cluster Runner (`run_on_cluster.sh`)
```bash
bash run_on_cluster.sh unit                  # Unit & integration tests (ignores test_real_models.py)
bash run_on_cluster.sh real                  # Load real BLIP-2, Qwen2.5-3B, MiniLM & run smoke episode
bash run_on_cluster.sh walkthrough okvqa 0   # Step-by-step sample inspection (dataset, idx)
bash run_on_cluster.sh baseline              # 20% random-subset frozen baseline evaluation
bash run_on_cluster.sh all                   # unit + real
```

### Option B — Direct Commands (Custom Output Files / Training)

1. **Unit & Integration Test Suite:**
   ```bash
   $PYTEST tests/ --ignore=tests/test_real_models.py -q
   ```

2. **Real-Model Verification:**
   ```bash
   $PY scripts/test_real_models.py --device cuda:0 --vlm blip2_3b --llm qwen2.5-3b --embedder all-MiniLM-L6-v2
   ```

3. **Step-by-Step Pipeline Walkthroughs (`okvqa`, `scienceqa`, `math`):**
   ```bash
   $PY scripts/inspect_pipeline_sample.py --dataset okvqa --sample-idx 0 --device cuda:0 --out-file results/walkthrough_okvqa_idx0.md
   $PY scripts/inspect_pipeline_sample.py --dataset scienceqa --sample-idx 0 --device cuda:0 --out-file results/walkthrough_scienceqa_idx0.md
   $PY scripts/inspect_pipeline_sample.py --dataset math --sample-idx 0 --device cuda:0 --out-file results/walkthrough_math_idx0.md
   ```
   *(Pass `--state-dim 483` [default] or `--policy ppo --checkpoint <ckpt.pt>` when evaluating a trained controller.)*

4. **PPO Meta-Controller Training (Real Backbones & Dataset):**
   ```bash
   $PY -m amgot_vqa.controller.train_controller \
       --config configs/ppo.yaml \
       --real-models \
       --dataset scienceqa \
       --split validation \
       --max-samples 50 \
       --episodes 100 \
       --device cuda:0 \
       --state-dim 483 \
       --out-dir results/checkpoints/ppo_scienceqa
   ```
   *(Adjust `--time` on `srun`/`sbatch` accordingly; `run_gpu.slurm` defaults to `--time=00:45:00`.)*

---

## 7. Agent Execution Workflow via `ssh paramrudra`

When an AI agent runs tests or GPU jobs from the local Mac via bash (`ssh paramrudra`):

1. **Sync code first** (§3 `rsync` commands).
2. **Log into `login01` and check GPU availability & memory:**
   ```bash
   ssh paramrudra 'sinfo -p gpu && scontrol show node $(sinfo -p gpu -h -o "%n" | paste -sd,) | grep -E "NodeName=|State=|CfgTRES=|AllocTRES="'
   ```
   Verify whether a schedulable node (`IDLE` or `MIXED`, not `DRAIN`) has a free GPU with enough available VRAM (when inspecting inside a node, verify with `nvidia-smi` and set `CUDA_VISIBLE_DEVICES` to an empty GPU if another job occupies GPU 0).
3. **Decide: Fast Run (< 20s) vs. Submit & Stop (> 20s or GPU busy):**
   - **Fast check (< 20 seconds, GPU confirmed free immediately):** You may run synchronously with a short `srun`:
     ```bash
     ssh paramrudra 'srun -p gpu --nodes=1 --gres=gpu:1 --ntasks=1 --time=00:05:00 bash -c "nvidia-smi; cd /home/shivangk_iitp/VQA && bash run_on_cluster.sh unit"'
     ```
   - **GPU not immediately available OR job takes > 20 seconds (all real-model tests, walkthroughs, baselines, PPO training):** **Exit waiting immediately**, submit via `sbatch`, confirm queued with `squeue`, and **stop your turn**:
     ```bash
     ssh paramrudra 'cd /home/shivangk_iitp/VQA && sbatch run_gpu.slurm all && squeue -u shivangk_iitp'
     ```
     *(Or submit a custom script/command with `sbatch -p gpu --nodes=1 --gres=gpu:1 --ntasks=1 --time=01:00:00 -o /home/shivangk_iitp/VQA/logs/%x_%j.out -e /home/shivangk_iitp/VQA/logs/%x_%j.err --wrap "..."`.)*
4. **End chat & hand back to the user after submitting:**
   - Do **not** sleep, poll repeatedly, or wait for `sbatch` completion.
   - Report the submitted `<JOBID>`, exact log paths (`/home/shivangk_iitp/VQA/logs/...`), and expected result files (`/home/shivangk_iitp/VQA/results/...`), and **ask the user to notify you once execution completes** so you can inspect the files/logs or pull them back with `rsync`.
5. **After the user reports execution is done:**
   ```bash
   ssh paramrudra 'cat /home/shivangk_iitp/VQA/logs/amgot_gpu_<JOBID>.out /home/shivangk_iitp/VQA/logs/amgot_gpu_<JOBID>.err'
   rsync -avz paramrudra:/home/shivangk_iitp/VQA/results/ /Users/shivangkarthikey/Desktop/Projects/BTP2/results/
   ```
