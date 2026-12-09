#!/usr/bin/env python3
"""
Baseline Evaluation on a Random Dataset Subset (Default: 20%).

Evaluates the direct zero-shot performance of frozen VLM and LLM backbones
over a random percentage (default 20%) of samples from each benchmark dataset:
- ScienceQA (Multimodal Multiple-Choice -> Choice Accuracy)
- OK-VQA (Open-Domain VQA -> Official VQA Soft Score)
- VQA-Introspect (Reasoning VQA -> VQA Soft Score)
- MATH (Competition Mathematics -> Symbolic Equivalence via SymPy)

Outputs:
1. Per-sample §17 JSONL traces saved to `results/baseline_20pct/traces/`
2. Consolidated JSON results saved to `results/baseline_20pct/baseline_20pct_results.json`
3. Markdown summary report saved to `results/baseline_20pct/baseline_20pct_summary.md`

Usage:
    # Run with default 20% random sample in mock mode (fast, no GPU needed)
    python scripts/evaluate_baseline_subset.py --mock

    # Run with 20% random sample using real model weights (requires GPU)
    python scripts/evaluate_baseline_subset.py --sample-ratio 0.20 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root and src to path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from amgot_vqa.backbones.llm import get_llm_client
from amgot_vqa.backbones.vlm import get_vlm_client
from amgot_vqa.core.config import load_config
from amgot_vqa.core.types import Sample, Trace
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.datasets.scorers import score_prediction
from amgot_vqa.utils.text_norm import extract_math_answer
from amgot_vqa.utils.trace_logger import TraceLogger, build_blank_round

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AMGoT-VQA.Baseline20Pct")


def format_multiple_choice_prompt(question: str, choices: Optional[List[str]]) -> str:
    """Formats multiple-choice options for VLM/LLM direct answering."""
    prompt = f"Question: {question}\n"
    if choices:
        prompt += "Choices:\n"
        letters = ["A", "B", "C", "D", "E", "F"]
        for idx, c in enumerate(choices):
            letter = letters[idx] if idx < len(letters) else str(idx)
            prompt += f"({letter}) {c}\n"
        prompt += "Answer with the single correct option letter and answer text:"
    else:
        prompt += "Answer short answer:"
    return prompt


def sample_random_subset(
    samples: List[Sample],
    sample_ratio: float = 0.20,
    seed: int = 42,
) -> List[Sample]:
    """
    Deterministically samples a random fraction (e.g. 20%) from the dataset.
    Guarantees at least 1 sample is selected if the dataset is non-empty.
    """
    if not samples:
        return []

    total_count = len(samples)
    k = max(1, int(round(total_count * sample_ratio)))
    k = min(k, total_count)

    rng = random.Random(seed)
    sampled = rng.sample(samples, k)
    return sampled


def run_subset_baseline_evaluation(
    config_path: str = "configs/default.yaml",
    sample_ratio: float = 0.20,
    seed: int = 42,
    datasets: Optional[List[str]] = None,
    output_dir: str = "results/baseline_20pct",
    mock: bool = False,
    device: Optional[str] = None,
    vlm_override: Optional[str] = None,
    llm_override: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluates baseline models on a random percentage (default 20%) of each benchmark dataset.
    """
    out_path = Path(output_dir).resolve()
    trace_dir = out_path / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load configuration
    cfg = load_config(config_path)
    config_hash = cfg.compute_hash()

    vlm_choice = vlm_override or cfg.models.vlm_choice
    llm_choice = llm_override or cfg.models.llm_model
    target_device = device or cfg.models.device

    target_datasets = datasets or ["scienceqa", "okvqa", "vqa_introspect", "math"]

    # 2. Initialize Backbones
    logger.info(f"Initializing VLM Backbone: {vlm_choice} (Mock: {mock})")
    vlm_client = get_vlm_client(
        model_choice=vlm_choice,
        device=target_device,
        load_in_8bit=cfg.models.load_in_8bit,
        mock=mock,
    )

    logger.info(f"Initializing LLM Backbone: {llm_choice} (Mock: {mock})")
    llm_client = get_llm_client(
        model_choice=llm_choice,
        device=target_device,
        mock=mock,
    )

    overall_results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config_path": str(config_path),
        "config_hash": config_hash,
        "sample_ratio": sample_ratio,
        "random_seed": seed,
        "vlm_model": vlm_choice,
        "llm_model": llm_choice,
        "is_mock": mock or vlm_client.mock,
        "datasets": {},
    }

    pct_display = int(sample_ratio * 100)
    print("\n" + "=" * 75)
    print(f"AMGoT-VQA Frozen-Backbone Baseline Evaluation ({pct_display}% Random Subset)")
    print("=" * 75)
    print(f"Sampling Ratio: {sample_ratio * 100:.1f}% (Random Seed: {seed})")
    print(f"VLM Backbone  : {vlm_choice} [Mock: {vlm_client.mock}]")
    print(f"LLM Backbone  : {llm_choice} [Mock: {llm_client.mock}]")
    print(f"Datasets      : {', '.join(target_datasets)}")
    print(f"Output Dir    : {out_path}")
    print("=" * 75 + "\n")

    for ds_name in target_datasets:
        logger.info(f">>> Evaluating Dataset: {ds_name.upper()} ({pct_display}% subset) <<<")
        split = "test" if ds_name in ("scienceqa", "math") else "val"

        # Load available split
        full_samples = load_benchmark(name=ds_name, split=split, max_samples=None)
        total_available = len(full_samples)

        # Sample subset
        if max_samples is not None:
            # Use fixed count per dataset
            sampled = sample_random_subset(full_samples, sample_ratio=1.0, seed=seed)
            sampled = sampled[:max_samples]
        else:
            # Sample by ratio
            sampled = sample_random_subset(full_samples, sample_ratio=sample_ratio, seed=seed)
        num_sampled = len(sampled)
        logger.info(
            f"Dataset {ds_name.upper()}: Total available = {total_available} | "
            f"Sampled ({pct_display}%) = {num_sampled} samples."
        )

        trace_file = trace_dir / f"{ds_name}_baseline_{pct_display}pct.jsonl"
        if trace_file.is_file():
            trace_file.unlink()
        trace_logger = TraceLogger(trace_file)

        total_score = 0.0
        start_time = time.time()

        for idx, sample in enumerate(sampled, 1):
            t0 = time.time()

            # Direct generation based on task modality
            try:
                if ds_name == "math" or sample.metadata.get("is_text_only"):
                    # MATH: LLM text-only reasoning with math-specific prompt
                    math_prompt = (
                        "Solve the following math problem step by step. "
                        "Put your final numerical answer in \\boxed{}.\n\n"
                        f"{sample.question}"
                    )
                    pred_raw = llm_client.complete(math_prompt, max_tokens=256)
                    pred_clean = extract_math_answer(pred_raw)
                    candidates_log = [{"text": pred_clean, "p0": 1.0, "p_final": 1.0, "F_final": 1.0}]
                else:
                    # Multimodal: VLM direct answer
                    if ds_name == "scienceqa":
                        prompt = format_multiple_choice_prompt(sample.question, sample.choices)
                    else:
                        prompt = f"Question: {sample.question}\nShort answer:"

                    raw_cand = vlm_client.generate(image=sample.image, prompt=prompt, top_k=2)
                    pred_clean = raw_cand[0][0] if raw_cand else "unknown"
                    candidates_log = [
                        {"text": ans, "p0": float(sc), "p_final": float(sc), "F_final": 1.0}
                        for ans, sc in raw_cand
                    ]
            except Exception as gen_err:
                logger.warning(
                    "[%s] Sample %s generation failed: %s — scoring as 'unknown'",
                    ds_name.upper(), sample.id, gen_err,
                )
                pred_clean = "unknown"
                candidates_log = [{"text": "unknown", "p0": 0.0, "p_final": 0.0, "F_final": 0.0}]

            # Official scoring
            score = score_prediction(prediction=pred_clean, sample=sample)
            total_score += score
            sample_time = time.time() - t0

            # Atomic §17 JSONL trace logging
            gt_repr = sample.answers[0] if sample.answers else ""
            round_zero = build_blank_round(t=0)
            round_zero["selected_action"] = "Stop"
            round_zero["evidence"] = {"claim": pred_clean, "confidence": 1.0}

            trace_obj = Trace(
                sample_id=sample.id,
                dataset=sample.dataset,
                question=sample.question,
                prediction=pred_clean,
                ground_truth=gt_repr,
                task_score=float(score),
                candidates=candidates_log,
                rounds=[round_zero],
                termination_reason="direct_baseline",
                final_supporting_subgraph={"nodes": [], "edges": []},
                provenance_explanation={"method": f"frozen_backbone_{pct_display}pct_baseline"},
                runtime=float(sample_time),
                tokens=len(pred_clean.split()),
                model_calls=1,
                seed=seed,
                config_hash=config_hash,
            )
            trace_logger.log(trace_obj)

            if idx % 5 == 0 or idx == num_sampled:
                running_acc = (total_score / idx) * 100
                logger.info(
                    f"[{ds_name.upper()}] Evaluated {idx}/{num_sampled} | "
                    f"Running Acc: {running_acc:.2f}% | Latency: {sample_time:.3f}s"
                )

        elapsed = time.time() - start_time
        avg_score = (total_score / num_sampled) if num_sampled > 0 else 0.0

        try:
            rel_trace = str(trace_file.relative_to(_ROOT))
        except ValueError:
            rel_trace = str(trace_file)

        ds_summary = {
            "total_available": total_available,
            "sampled_count": num_sampled,
            "sample_ratio": sample_ratio,
            "accuracy": round(avg_score * 100, 2),
            "total_score": round(total_score, 4),
            "wall_clock_sec": round(elapsed, 2),
            "avg_latency_sec": round(elapsed / max(num_sampled, 1), 3),
            "trace_file": rel_trace,
        }
        overall_results["datasets"][ds_name] = ds_summary

    # Save JSON and Markdown artifacts
    json_path = out_path / f"baseline_{pct_display}pct_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(overall_results, f, indent=2)

    md_path = out_path / f"baseline_{pct_display}pct_summary.md"
    _generate_markdown_summary(overall_results, md_path, pct_display)

    # Display final terminal summary table
    _display_summary_table(overall_results, pct_display)

    logger.info(f"✓ Results saved to: {json_path}")
    logger.info(f"✓ Summary report saved to: {md_path}")
    return overall_results


def _generate_markdown_summary(results: Dict[str, Any], path: Path, pct: int) -> None:
    """Generates a Markdown summary table."""
    lines = [
        f"# Frozen-Backbone Baseline Results ({pct}% Random Subset)",
        "",
        f"- **Date**: {results['timestamp']}",
        f"- **Sampling Ratio**: {results['sample_ratio'] * 100:.1f}% (Seed: {results['random_seed']})",
        f"- **VLM Backbone**: `{results['vlm_model']}`",
        f"- **LLM Backbone**: `{results['llm_model']}`",
        f"- **Config Hash**: `{results['config_hash']}`",
        f"- **Mode**: {'Mock / Offline Heuristic' if results['is_mock'] else 'Real Model Weights'}",
        "",
        "| Dataset | Metric | Available | Sampled (20%) | Baseline Accuracy (%) | Latency (s/sample) | Traces |",
        "|---|---|:---:|:---:|:---:|:---:|---|",
    ]

    metric_names = {
        "scienceqa": "Choice Accuracy",
        "okvqa": "Official VQA Soft Score",
        "vqa_introspect": "VQA Soft Score",
        "math": "Symbolic Equivalence",
    }

    for ds, data in results["datasets"].items():
        m_name = metric_names.get(ds, "Exact Match")
        lines.append(
            f"| **{ds.upper()}** | {m_name} | {data['total_available']} | {data['sampled_count']} | "
            f"**{data['accuracy']:.2f}%** | {data['avg_latency_sec']}s | [`{Path(data['trace_file']).name}`]({data['trace_file']}) |"
        )

    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _display_summary_table(results: Dict[str, Any], pct: int) -> None:
    """Displays structured results table in console."""
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title=f"AMGoT-VQA Baseline Evaluation Summary ({pct}% Random Sample)")
        table.add_column("Dataset", style="cyan", justify="left")
        table.add_column("Total Available", justify="right")
        table.add_column(f"Sampled ({pct}%)", justify="right")
        table.add_column("Baseline Accuracy", style="bold green", justify="right")
        table.add_column("Avg Latency", justify="right")
        table.add_column("Trace File", style="dim", justify="left")

        for ds, data in results["datasets"].items():
            table.add_row(
                ds.upper(),
                str(data["total_available"]),
                str(data["sampled_count"]),
                f"{data['accuracy']:.2f}%",
                f"{data['avg_latency_sec']}s",
                data["trace_file"],
            )
        console.print(table)
    except Exception:
        print("\n" + "=" * 75)
        print(f"{'DATASET':<16} {'AVAILABLE':<10} {'SAMPLED':<10} {'ACCURACY':<14} {'LATENCY'}")
        print("-" * 75)
        for ds, data in results["datasets"].items():
            print(
                f"{ds.upper():<16} {data['total_available']:<10} {data['sampled_count']:<10} "
                f"{data['accuracy']:>6.2f}%       {data['avg_latency_sec']}s"
            )
        print("=" * 75 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen-backbone baseline on a random percentage of benchmark datasets."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=0.20,
        help="Fraction of dataset to randomly sample (default: 0.20 for 20%%).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subset sampling (default: 42).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["scienceqa", "okvqa", "vqa_introspect", "math"],
        help="Datasets to evaluate.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap the number of samples per dataset (overrides --sample-ratio if set).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/baseline_20pct",
        help="Directory to save evaluation results and traces.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode without downloading/loading large model weights.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override ('cuda', 'mps', 'cpu', 'auto').",
    )
    parser.add_argument(
        "--vlm",
        type=str,
        default=None,
        help="Override VLM model choice (e.g. 'blip2_3b', 'llava_7b', 'qwen2_vl_7b').",
    )
    parser.add_argument(
        "--llm",
        type=str,
        default=None,
        help="Override LLM model choice (e.g. 'qwen2.5-3b', 'phi3-mini', 'gpt-4o-mini').",
    )
    args = parser.parse_args()

    run_subset_baseline_evaluation(
        config_path=args.config,
        sample_ratio=args.sample_ratio,
        seed=args.seed,
        datasets=args.datasets,
        output_dir=args.output_dir,
        mock=args.mock,
        device=args.device,
        vlm_override=args.vlm,
        llm_override=args.llm,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()

