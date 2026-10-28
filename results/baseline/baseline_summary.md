# Frozen-Backbone Baseline Results

- **Date**: 2026-10-28 16:28:14
- **VLM Model**: `blip2_3b`
- **LLM Model**: `Qwen/Qwen2.5-3B-Instruct`
- **Config Hash**: `431266640859b1be`
- **Mode**: Mock / Offline Heuristic

| Dataset | Metric | Samples | Baseline Accuracy (%) | Latency (s/sample) | Traces |
|---|---|:---:|:---:|:---:|---|
| **SCIENCEQA** | Choice Accuracy | 10 | **0.00%** | 0.0s | [`scienceqa_baseline.jsonl`](results/baseline/traces/scienceqa_baseline.jsonl) |
| **OKVQA** | Official VQA Soft Score | 10 | **0.00%** | 0.0s | [`okvqa_baseline.jsonl`](results/baseline/traces/okvqa_baseline.jsonl) |
| **VQA_INTROSPECT** | VQA Soft Score | 10 | **0.00%** | 0.0s | [`vqa_introspect_baseline.jsonl`](results/baseline/traces/vqa_introspect_baseline.jsonl) |
| **MATH** | Symbolic Equivalence | 10 | **20.00%** | 0.018s | [`math_baseline.jsonl`](results/baseline/traces/math_baseline.jsonl) |

