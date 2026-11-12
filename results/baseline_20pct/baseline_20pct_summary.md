# Frozen-Backbone Baseline Results (20% Random Subset)

- **Date**: 2026-11-05 09:54:20
- **Sampling Ratio**: 20.0% (Seed: 42)
- **VLM Backbone**: `blip2_3b`
- **LLM Backbone**: `Qwen/Qwen2.5-3B-Instruct`
- **Config Hash**: `431266640859b1be`
- **Mode**: Mock / Offline Heuristic

| Dataset | Metric | Available | Sampled (20%) | Baseline Accuracy (%) | Latency (s/sample) | Traces |
|---|---|:---:|:---:|:---:|:---:|---|
| **SCIENCEQA** | Choice Accuracy | 100 | 20 | **0.00%** | 0.0s | [`scienceqa_baseline_20pct.jsonl`](results/baseline_20pct/traces/scienceqa_baseline_20pct.jsonl) |
| **OKVQA** | Official VQA Soft Score | 100 | 20 | **0.00%** | 0.0s | [`okvqa_baseline_20pct.jsonl`](results/baseline_20pct/traces/okvqa_baseline_20pct.jsonl) |
| **VQA_INTROSPECT** | VQA Soft Score | 100 | 20 | **0.00%** | 0.0s | [`vqa_introspect_baseline_20pct.jsonl`](results/baseline_20pct/traces/vqa_introspect_baseline_20pct.jsonl) |
| **MATH** | Symbolic Equivalence | 100 | 20 | **0.00%** | 0.016s | [`math_baseline_20pct.jsonl`](results/baseline_20pct/traces/math_baseline_20pct.jsonl) |

