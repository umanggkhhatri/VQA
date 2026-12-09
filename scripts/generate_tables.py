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
    """Generate agent/operation selection distribution (Markdown + CSV + 300-DPI plot)."""
    md_path = output_dir / "table3_agent_distribution.md"
    csv_path = output_dir / "table3_agent_distribution.csv"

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

    with open(csv_path, "w", newline="") as fp:
        fieldnames = ["dataset"] + all_ops + ["total"]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for ds_name in ["scienceqa", "okvqa", "vqa_introspect", "math"]:
            if ds_name not in op_counts:
                continue
            counts = op_counts[ds_name]
            row = {"dataset": ds_name, "total": sum(counts.values())}
            for op in all_ops:
                row[op] = counts.get(op, 0)
            writer.writerow(row)

    if all_ops and op_counts:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            ds_list = [d for d in ["scienceqa", "okvqa", "vqa_introspect", "math"] if d in op_counts]
            x = np.arange(len(ds_list))
            width = 0.8 / max(1, len(all_ops))
            fig, ax = plt.subplots(figsize=(10, 5))
            for i, op in enumerate(all_ops):
                pcts = [
                    op_counts[d].get(op, 0) / max(1, sum(op_counts[d].values())) * 100.0
                    for d in ds_list
                ]
                ax.bar(x + (i - len(all_ops) / 2 + 0.5) * width, pcts, width, label=op)
            ax.set_xticks(x)
            ax.set_xticklabels(ds_list)
            ax.set_ylabel("Selection Share (%)")
            ax.set_title("AMGoT-VQA Operation Selection Distribution by Dataset")
            ax.legend(ncol=3, fontsize=8)
            ax.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()
            fig_path = output_dir / "figure3_agent_action_distribution.png"
            plt.savefig(fig_path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info(f"Agent distribution plot: {fig_path}")
        except ImportError:
            pass

    logger.info(f"Agent distribution table: {md_path} and {csv_path}")


# ===========================================================================
# Figure 1: RL Training Curves
# ===========================================================================
def generate_training_curves(
    curves_path: Path,
    output_dir: Path,
    tag: Optional[str] = None,
) -> None:
    """Generate training curve plots (reward, loss, task_score, entropy) and CSV."""
    if not curves_path.exists():
        logger.warning(f"Training curves not found at {curves_path}")
        return

    with open(curves_path) as fp:
        curves = json.load(fp)

    if not curves:
        return

    suffix = f"_{tag}" if tag else ""
    title_suffix = f" ({tag})" if tag else ""

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        episodes = [c["episode"] for c in curves]

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f"AMGoT-VQA PPO Training Curves{title_suffix}", fontsize=14)

        # 1. Reward
        ax = axes[0, 0]
        ax.plot(episodes, [c["reward"] for c in curves], alpha=0.4, marker="o", markersize=3, label="Batch Reward")
        ax.plot(episodes, [c.get("avg_reward_20", c["reward"]) for c in curves], linewidth=2, label="Avg-20")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.set_title("Episode Reward")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Task Score (Train + Val if available)
        ax = axes[0, 1]
        task_scores = [c.get("task_score", 0.0) for c in curves]
        ax.plot(episodes, task_scores, alpha=0.5, marker="o", markersize=3, label="Train TaskScore")
        val_scores = [(c["episode"], c["val_task_score"]) for c in curves if "val_task_score" in c]
        if val_scores:
            ax.plot([x for x, _ in val_scores], [y for _, y in val_scores], linewidth=2, marker="s", markersize=4, label="Val TaskScore")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Task Score")
        ax.set_title("Train & Validation Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Policy Loss
        ax = axes[0, 2]
        ax.plot(episodes, [c["policy_loss"] for c in curves], marker="o", markersize=3)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Policy Loss")
        ax.set_title("Policy Loss (L_CLIP)")
        ax.grid(True, alpha=0.3)

        # 4. Value Loss
        ax = axes[1, 0]
        ax.plot(episodes, [c["value_loss"] for c in curves], marker="o", markersize=3)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Value Loss")
        ax.set_title("Critic Value Loss (L_V)")
        ax.grid(True, alpha=0.3)

        # 5. Entropy
        ax = axes[1, 1]
        ax.plot(episodes, [c["entropy"] for c in curves], marker="o", markersize=3)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Entropy")
        ax.set_title("Policy Entropy H(pi)")
        ax.grid(True, alpha=0.3)

        # 6. Reward Components
        ax = axes[1, 2]
        rc_keys = ["potential_shaping", "faithfulness_improvement", "graph_reliability_gain",
                    "information_gain", "computation_cost", "redundancy_penalty",
                    "verification_penalty", "terminal_reward"]
        for key in rc_keys:
            vals = [c.get("reward_components", {}).get(key, 0.0) for c in curves]
            if any(v != 0 for v in vals):
                ax.plot(episodes, vals, label=key[:15], alpha=0.8)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Component Value")
        ax.set_title("Reward Components")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path = output_dir / f"figure1_training_curves{suffix}.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Training curves figure: {fig_path}")

    except ImportError:
        logger.warning("matplotlib not available, skipping training curve plots")

    # Also save a CSV of training curves
    csv_path = output_dir / f"training_curves_summary{suffix}.csv"
    with open(csv_path, "w", newline="") as fp:
        fieldnames = ["episode", "ppo_iteration", "num_transitions", "reward", "avg_reward_20",
                      "task_score", "val_task_score", "val_avg_reward",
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
    """Analyze adaptive stopping behavior (Markdown + CSV + 300-DPI plot)."""
    md_path = output_dir / "table4_stopping_analysis.md"
    csv_path = output_dir / "table4_stopping_analysis.csv"
    rows = []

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

            n = len(ds_traces)
            avg_stop = f"{np.mean(stop_scores):.3f}" if stop_scores else "N/A"
            avg_budget = f"{np.mean(budget_scores):.3f}" if budget_scores else "N/A"
            stop_pct = reasons.count("stop_action") / max(1, n) * 100
            budget_pct = reasons.count("budget_exhausted") / max(1, n) * 100
            maxround_pct = reasons.count("max_rounds") / max(1, n) * 100
            fp.write(
                f"| {ds_name} | {np.mean(rounds):.1f} | {np.std(rounds):.1f} | "
                f"{stop_pct:.1f} | {budget_pct:.1f} | {maxround_pct:.1f} | "
                f"{avg_stop} | {avg_budget} |\n"
            )
            rows.append({
                "dataset": ds_name,
                "avg_rounds": float(np.mean(rounds)),
                "std_rounds": float(np.std(rounds)),
                "stop_pct": stop_pct,
                "budget_pct": budget_pct,
                "max_round_pct": maxround_pct,
                "avg_score_stop": float(np.mean(stop_scores)) if stop_scores else None,
                "avg_score_budget": float(np.mean(budget_scores)) if budget_scores else None,
            })

    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["dataset", "avg_rounds", "std_rounds", "stop_pct", "budget_pct", "max_round_pct", "avg_score_stop", "avg_score_budget"],
        )
        writer.writeheader()
        writer.writerows(rows)

    if rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            ds_names = [r["dataset"] for r in rows]
            x = np.arange(len(ds_names))
            stop_v = [r["stop_pct"] for r in rows]
            budg_v = [r["budget_pct"] for r in rows]
            maxr_v = [r["max_round_pct"] for r in rows]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
            ax1.bar(x, stop_v, label="Learned Stop")
            ax1.bar(x, budg_v, bottom=stop_v, label="Budget Exhausted")
            ax1.bar(x, maxr_v, bottom=np.array(stop_v) + np.array(budg_v), label="Max Rounds")
            ax1.set_xticks(x)
            ax1.set_xticklabels(ds_names)
            ax1.set_ylabel("Percentage of Episodes (%)")
            ax1.set_title("Termination Reason Breakdown")
            ax1.legend()
            ax1.grid(True, axis="y", alpha=0.3)

            ax2.bar(x, [r["avg_rounds"] for r in rows], yerr=[r["std_rounds"] for r in rows], capsize=4)
            ax2.set_xticks(x)
            ax2.set_xticklabels(ds_names)
            ax2.set_ylabel("Average Reasoning Rounds")
            ax2.set_title("Adaptive Reasoning Depth (Mean ± Std)")
            ax2.grid(True, axis="y", alpha=0.3)

            plt.tight_layout()
            fig_path = output_dir / "figure4_adaptive_stopping_analysis.png"
            plt.savefig(fig_path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info(f"Stopping analysis figure: {fig_path}")
        except ImportError:
            pass

    logger.info(f"Stopping analysis: {md_path} and {csv_path}")


def generate_method_comparison(
    method_trace_specs: List[str],
    baseline_json: Optional[Path],
    output_dir: Path,
) -> None:
    """Compare Frozen Baseline / Random / Heuristic / PPO accuracy across datasets (CSV + 300-DPI figure)."""
    method_accs: Dict[str, Dict[str, float]] = {}

    if baseline_json and baseline_json.is_file():
        with open(baseline_json) as fp:
            bdata = json.load(fp)
        b_map = {}
        for ds, info in bdata.get("datasets", {}).items():
            b_map[ds] = float(info.get("accuracy", 0.0)) / 100.0
        if b_map:
            method_accs["Frozen Backbone"] = b_map

    for spec in method_trace_specs:
        if "=" in spec:
            label, tpath = spec.split("=", 1)
        else:
            tpath = spec
            label = Path(tpath).parent.name
        tdir = Path(tpath)
        if not tdir.exists():
            continue
        tmap = load_jsonl_traces(tdir)
        m_map = {}
        for ds, dtraces in tmap.items():
            if dtraces:
                m_map[ds] = float(np.mean([t.get("task_score", 0.0) for t in dtraces]))
        if m_map:
            method_accs[label] = m_map

    if not method_accs:
        return

    ds_list = ["scienceqa", "okvqa", "vqa_introspect", "math"]
    csv_path = output_dir / "table0_method_comparison.csv"
    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["method"] + ds_list + ["average"])
        writer.writeheader()
        for label, dmap in method_accs.items():
            vals = [dmap.get(d, 0.0) for d in ds_list]
            row = {"method": label, "average": float(np.mean(vals))}
            for d in ds_list:
                row[d] = dmap.get(d, 0.0)
            writer.writerow(row)
    logger.info(f"Method comparison CSV: {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        methods = list(method_accs.keys())
        x = np.arange(len(ds_list))
        width = 0.8 / max(1, len(methods))
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, m in enumerate(methods):
            accs = [method_accs[m].get(d, 0.0) * 100.0 for d in ds_list]
            ax.bar(x + (i - len(methods) / 2 + 0.5) * width, accs, width, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_list)
        ax.set_ylabel("Accuracy / Score (%)")
        ax.set_title("Benchmark Comparison Across Baselines and AMGoT-VQA (PPO)")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        fig_path = output_dir / "figure2_method_comparison.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Method comparison figure: {fig_path}")
    except ImportError:
        pass


def generate_ablation_plot(abl_results: List[Dict], output_dir: Path) -> None:
    """Generate 300-DPI bar chart summarizing ablation study impact."""
    if not abl_results:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [r.get("name", f"abl_{r.get('ablation_id')}") for r in abl_results]
        avgs = []
        for r in abl_results:
            ds_accs = [v.get("accuracy", 0.0) for v in r.get("datasets", {}).values()]
            avgs.append(float(np.mean(ds_accs)) * 100.0 if ds_accs else 0.0)

        fig, ax = plt.subplots(figsize=(11, 5))
        y = np.arange(len(names))
        ax.barh(y, avgs)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Accuracy Across Benchmarks (%)")
        ax.set_title("Component-Wise Ablation Study")
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        fig_path = output_dir / "figure5_ablation_study.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Ablation plot: {fig_path}")
    except ImportError:
        pass


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate paper tables and figures from AMGoT-VQA traces")
    parser.add_argument("--traces", type=str, default="results/eval/traces",
                        help="Directory containing JSONL trace files")
    parser.add_argument("--training-curves", type=str, default=None,
                        help="Path to training_curves.json")
    parser.add_argument("--training-curves-dir", type=str, default=None,
                        help="Root directory with <dataset>/training_curves.json subdirectories")
    parser.add_argument("--ablation-dir", type=str, default=None,
                        help="Directory containing ablation results")
    parser.add_argument("--baseline-json", type=str, default=None,
                        help="Optional baseline_100pct_results.json or baseline_20pct_results.json")
    parser.add_argument("--compare-traces", nargs="*", default=[],
                        help="Optional list of 'Label=/path/to/traces' for method comparison chart")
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

    # Training curves (single file and/or per-dataset directory)
    if args.training_curves:
        generate_training_curves(Path(args.training_curves), out_dir)
    if args.training_curves_dir:
        tc_root = Path(args.training_curves_dir)
        for sub in sorted(tc_root.iterdir()):
            cfile = sub / "training_curves.json"
            if sub.is_dir() and cfile.is_file():
                generate_training_curves(cfile, out_dir, tag=sub.name)

    # Method comparison CSV + chart
    if args.compare_traces or args.baseline_json:
        generate_method_comparison(
            args.compare_traces,
            Path(args.baseline_json) if args.baseline_json else None,
            out_dir,
        )

    # Ablation table + chart
    if args.ablation_dir:
        abl_dir = Path(args.ablation_dir)
        abl_json = abl_dir / "all_ablation_results.json"
        if abl_json.exists():
            with open(abl_json) as fp:
                abl_results = json.load(fp)
            from scripts.run_ablations import generate_ablation_table
            generate_ablation_table(abl_results, out_dir)
            generate_ablation_plot(abl_results, out_dir)
        else:
            logger.warning(f"Ablation results not found at {abl_json}")

    logger.info(f"\nAll tables and figures saved to {out_dir}")


if __name__ == "__main__":
    main()
