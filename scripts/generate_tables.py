#!/usr/bin/env python3
"""
Auto-generate paper tables and figures from saved JSONL traces and results (Phase 8).

Reads evaluation traces, training curves, and ablation results to produce:
- Main results table (accuracy across 4 datasets)
- Ablation comparison table
- Efficiency table (latency, tokens, model calls)
- Faithfulness table
- RL training curves (reward, loss, task_score over episodes)
- Agent selection distribution plots

Usage:
    python scripts/generate_tables.py --traces results/eval/traces --out-dir results/tables

    # Include training curves
    python scripts/generate_tables.py --traces results/eval/traces \\
        --training-curves results/checkpoints/training_curves.json \\
        --ablation-dir results/ablations
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AMGoT-VQA.Tables")

METRIC_NAMES = {
    "scienceqa": "Choice Accuracy",
    "okvqa": "VQA Soft Score",
    "vqa_introspect": "VQA Soft Score",
    "math": "Symbolic Equivalence",
}


def load_jsonl_traces(trace_dir: Path) -> Dict[str, List[Dict]]:
    """Load all JSONL trace files, grouped by dataset."""
    traces_by_dataset: Dict[str, List[Dict]] = defaultdict(list)
    for f in sorted(trace_dir.glob("*.jsonl")):
        with open(f) as fp:
            for line in fp:
                line = line.strip()
                if line:
                    trace = json.loads(line)
                    ds = trace.get("dataset", f.stem.replace("_traces", ""))
                    traces_by_dataset[ds].append(trace)
    return dict(traces_by_dataset)


# ===========================================================================
# Table 1: Main Results
# ===========================================================================
def generate_main_results_table(
    traces: Dict[str, List[Dict]],
    output_dir: Path,
) -> None:
    """Generate main results table: accuracy, avg reward, avg latency per dataset."""
    md_path = output_dir / "table1_main_results.md"
    csv_path = output_dir / "table1_main_results.csv"

    rows = []
    for ds_name in ["scienceqa", "okvqa", "vqa_introspect", "math"]:
        ds_traces = traces.get(ds_name, [])
        if not ds_traces:
            continue
        scores = [t.get("task_score", 0.0) for t in ds_traces]
        rewards = [t.get("total_reward", 0.0) for t in ds_traces]
        latencies = [t.get("runtime", 0.0) for t in ds_traces]
        rounds = [len(t.get("rounds", [])) for t in ds_traces]
        tokens = [t.get("tokens", 0) for t in ds_traces]

        rows.append({
            "dataset": ds_name,
            "metric": METRIC_NAMES.get(ds_name, "Accuracy"),
            "n": len(ds_traces),
            "accuracy": float(np.mean(scores)),
            "avg_reward": float(np.mean(rewards)),
            "avg_rounds": float(np.mean(rounds)),
            "avg_latency": float(np.mean(latencies)),
            "avg_tokens": float(np.mean(tokens)),
        })

    # Markdown
    with open(md_path, "w") as fp:
        fp.write("# Table 1: AMGoT-VQA Main Results\n\n")
        fp.write("| Dataset | Metric | N | Accuracy | Avg Reward | Avg Rounds | Avg Latency (s) | Avg Tokens |\n")
        fp.write("|---------|--------|---|----------|------------|------------|------------------|------------|\n")
        for r in rows:
            fp.write(f"| {r['dataset']} | {r['metric']} | {r['n']} | "
                     f"{r['accuracy']:.4f} | {r['avg_reward']:.3f} | {r['avg_rounds']:.1f} | "
                     f"{r['avg_latency']:.2f} | {r['avg_tokens']:.0f} |\n")

    # CSV
    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys() if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Main results table: {md_path}")


# ===========================================================================
# Table 2: Efficiency & Faithfulness
# ===========================================================================
def generate_efficiency_faithfulness_table(
    traces: Dict[str, List[Dict]],
    output_dir: Path,
) -> None:
    """Generate efficiency and faithfulness table."""
    md_path = output_dir / "table2_efficiency_faithfulness.md"
    csv_path = output_dir / "table2_efficiency_faithfulness.csv"

    rows = []
    for ds_name in ["scienceqa", "okvqa", "vqa_introspect", "math"]:
        ds_traces = traces.get(ds_name, [])
        if not ds_traces:
            continue

        latencies = [t.get("runtime", 0.0) for t in ds_traces]
        tokens = [t.get("tokens", 0) for t in ds_traces]
        model_calls = [t.get("model_calls", 0) for t in ds_traces]

        # Extract faithfulness from candidates
        faithfulness_scores = []
        for t in ds_traces:
            cands = t.get("candidates", [])
            if cands:
                f_scores = [c.get("F_final", 0.5) for c in cands]
                faithfulness_scores.append(max(f_scores))
            else:
                faithfulness_scores.append(0.5)

        # Extract termination reasons
        term_reasons = Counter(t.get("termination_reason", "unknown") for t in ds_traces)

        rows.append({
            "dataset": ds_name,
            "avg_latency": float(np.mean(latencies)),
            "avg_tokens": float(np.mean(tokens)),
            "avg_model_calls": float(np.mean(model_calls)),
            "avg_faithfulness": float(np.mean(faithfulness_scores)),
            "stop_pct": term_reasons.get("stop_action", 0) / max(1, len(ds_traces)) * 100,
            "budget_pct": term_reasons.get("budget_exhausted", 0) / max(1, len(ds_traces)) * 100,
        })

    with open(md_path, "w") as fp:
        fp.write("# Table 2: Efficiency & Faithfulness\n\n")
        fp.write("| Dataset | Avg Latency (s) | Avg Tokens | Avg Model Calls | Avg Faithfulness | Stop% | Budget% |\n")
        fp.write("|---------|-----------------|------------|-----------------|------------------|-------|---------|\n")
        for r in rows:
            fp.write(f"| {r['dataset']} | {r['avg_latency']:.2f} | {r['avg_tokens']:.0f} | "
                     f"{r['avg_model_calls']:.1f} | {r['avg_faithfulness']:.4f} | "
                     f"{r['stop_pct']:.1f} | {r['budget_pct']:.1f} |\n")

    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys() if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Efficiency/faithfulness table: {md_path}")


# ===========================================================================
# Table 3: Agent Selection Distribution
# ===========================================================================
def generate_agent_distribution_table(
    traces: Dict[str, List[Dict]],
    output_dir: Path,
) -> None:
    """Generate agent/operation selection distribution."""
    md_path = output_dir / "table3_agent_distribution.md"

    op_counts: Dict[str, Counter] = defaultdict(Counter)
    for ds_name, ds_traces in traces.items():
        for t in ds_traces:
            for action_str in t.get("action_sequence", []):
                op_name = action_str.split("(")[0] if "(" in action_str else action_str
                op_counts[ds_name][op_name] += 1

    all_ops = sorted(set(op for counts in op_counts.values() for op in counts))

    with open(md_path, "w") as fp:
        fp.write("# Table 3: Agent/Operation Selection Distribution\n\n")
        fp.write("| Dataset | " + " | ".join(all_ops) + " | Total |\n")
        fp.write("|---------|" + "|".join(["------"] * len(all_ops)) + "|-------|\n")
        for ds_name in ["scienceqa", "okvqa", "vqa_introspect", "math"]:
            if ds_name not in op_counts:
                continue
            counts = op_counts[ds_name]
            total = sum(counts.values())
            vals = [str(counts.get(op, 0)) for op in all_ops]
            fp.write(f"| {ds_name} | " + " | ".join(vals) + f" | {total} |\n")

    logger.info(f"Agent distribution table: {md_path}")


# ===========================================================================
# Figure 1: RL Training Curves
# ===========================================================================
def generate_training_curves(
    curves_path: Path,
    output_dir: Path,
) -> None:
    """Generate training curve plots (reward, loss, task_score, entropy)."""
    if not curves_path.exists():
        logger.warning(f"Training curves not found at {curves_path}")
        return

    with open(curves_path) as fp:
        curves = json.load(fp)

    if not curves:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        episodes = [c["episode"] for c in curves]

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("AMGoT-VQA PPO Training Curves", fontsize=14)

        # 1. Reward
        ax = axes[0, 0]
        ax.plot(episodes, [c["reward"] for c in curves], alpha=0.3, label="Per-episode")
        ax.plot(episodes, [c.get("avg_reward_20", c["reward"]) for c in curves], linewidth=2, label="Avg-20")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.set_title("Episode Reward")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Task Score
        ax = axes[0, 1]
        task_scores = [c.get("task_score", 0.0) for c in curves]
        ax.plot(episodes, task_scores, alpha=0.3, label="Per-episode")
        # Rolling average
        window = min(20, len(task_scores))
        if window > 1:
            avg_ts = np.convolve(task_scores, np.ones(window)/window, mode='valid')
            ax.plot(episodes[window-1:], avg_ts, linewidth=2, label=f"Avg-{window}")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Task Score")
        ax.set_title("VQA Task Score")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Policy Loss
        ax = axes[0, 2]
        ax.plot(episodes, [c["policy_loss"] for c in curves])
        ax.set_xlabel("Episode")
        ax.set_ylabel("Policy Loss")
        ax.set_title("Policy Loss (L_CLIP)")
        ax.grid(True, alpha=0.3)

        # 4. Value Loss
        ax = axes[1, 0]
        ax.plot(episodes, [c["value_loss"] for c in curves])
        ax.set_xlabel("Episode")
        ax.set_ylabel("Value Loss")
        ax.set_title("Critic Value Loss (L_V)")
        ax.grid(True, alpha=0.3)

        # 5. Entropy
        ax = axes[1, 1]
        ax.plot(episodes, [c["entropy"] for c in curves])
        ax.set_xlabel("Episode")
        ax.set_ylabel("Entropy")
        ax.set_title("Policy Entropy H(pi)")
        ax.grid(True, alpha=0.3)

        # 6. Reward Components (stacked area or lines)
        ax = axes[1, 2]
        rc_keys = ["potential_shaping", "faithfulness_improvement", "graph_reliability_gain",
                    "information_gain", "computation_cost", "redundancy_penalty",
                    "verification_penalty", "terminal_reward"]
        for key in rc_keys:
            vals = [c.get("reward_components", {}).get(key, 0.0) for c in curves]
            if any(v != 0 for v in vals):
                ax.plot(episodes, vals, label=key[:15], alpha=0.7)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Component Value")
        ax.set_title("Reward Components")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path = output_dir / "figure1_training_curves.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Training curves figure: {fig_path}")

    except ImportError:
        logger.warning("matplotlib not available, skipping training curve plots")

    # Also save a CSV of training curves
    csv_path = output_dir / "training_curves_summary.csv"
    with open(csv_path, "w", newline="") as fp:
        fieldnames = ["episode", "reward", "avg_reward_20", "task_score",
                      "policy_loss", "value_loss", "entropy", "approx_kl"]
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for c in curves:
            writer.writerow(c)
    logger.info(f"Training curves CSV: {csv_path}")


# ===========================================================================
# Figure 2: Adaptive Stopping Analysis
# ===========================================================================
def generate_stopping_analysis(
    traces: Dict[str, List[Dict]],
    output_dir: Path,
) -> None:
    """Analyze adaptive stopping behavior."""
    md_path = output_dir / "table4_stopping_analysis.md"

    with open(md_path, "w") as fp:
        fp.write("# Table 4: Adaptive Stopping Analysis\n\n")
        fp.write("| Dataset | Avg Rounds | Std Rounds | Stop% | Budget% | MaxRound% | Avg Score (Stop) | Avg Score (Budget) |\n")
        fp.write("|---------|-----------|-----------|-------|---------|-----------|------------------|--------------------|\n")

        for ds_name in ["scienceqa", "okvqa", "vqa_introspect", "math"]:
            ds_traces = traces.get(ds_name, [])
            if not ds_traces:
                continue

            rounds = [len(t.get("rounds", [])) for t in ds_traces]
            reasons = [t.get("termination_reason", "unknown") for t in ds_traces]

            stop_scores = [t["task_score"] for t, r in zip(ds_traces, reasons) if r == "stop_action"]
            budget_scores = [t["task_score"] for t, r in zip(ds_traces, reasons) if r == "budget_exhausted"]
            maxround_scores = [t["task_score"] for t, r in zip(ds_traces, reasons) if r == "max_rounds"]

            n = len(ds_traces)
            avg_stop = f"{np.mean(stop_scores):.3f}" if stop_scores else "N/A"
            avg_budget = f"{np.mean(budget_scores):.3f}" if budget_scores else "N/A"
            fp.write(
                f"| {ds_name} | {np.mean(rounds):.1f} | {np.std(rounds):.1f} | "
                f"{reasons.count('stop_action')/max(1,n)*100:.1f} | "
                f"{reasons.count('budget_exhausted')/max(1,n)*100:.1f} | "
                f"{reasons.count('max_rounds')/max(1,n)*100:.1f} | "
                f"{avg_stop} | {avg_budget} |\n"
            )

    logger.info(f"Stopping analysis: {md_path}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate paper tables and figures from AMGoT-VQA traces")
    parser.add_argument("--traces", type=str, default="results/eval/traces",
                        help="Directory containing JSONL trace files")
    parser.add_argument("--training-curves", type=str, default=None,
                        help="Path to training_curves.json")
    parser.add_argument("--ablation-dir", type=str, default=None,
                        help="Directory containing ablation results")
    parser.add_argument("--out-dir", type=str, default="results/tables")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load traces
    trace_dir = Path(args.traces)
    if trace_dir.exists():
        traces = load_jsonl_traces(trace_dir)
        logger.info(f"Loaded traces for {list(traces.keys())}")

        generate_main_results_table(traces, out_dir)
        generate_efficiency_faithfulness_table(traces, out_dir)
        generate_agent_distribution_table(traces, out_dir)
        generate_stopping_analysis(traces, out_dir)
    else:
        logger.warning(f"Trace directory not found: {trace_dir}")
        traces = {}

    # Training curves
    if args.training_curves:
        generate_training_curves(Path(args.training_curves), out_dir)

    # Ablation table (copy from ablation results if available)
    if args.ablation_dir:
        abl_dir = Path(args.ablation_dir)
        abl_json = abl_dir / "all_ablation_results.json"
        if abl_json.exists():
            with open(abl_json) as fp:
                abl_results = json.load(fp)
            # Re-generate in the output dir
            from scripts.run_ablations import generate_ablation_table
            generate_ablation_table(abl_results, out_dir)
        else:
            logger.warning(f"Ablation results not found at {abl_json}")

    logger.info(f"\nAll tables and figures saved to {out_dir}")


if __name__ == "__main__":
    main()
