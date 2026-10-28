#!/usr/bin/env python3
"""
Frozen-Backbone Baseline Evaluation Script for AMGoT-VQA (Phase 2).

Evaluates the direct zero-shot performance of frozen VLM/LLM backbones
across ScienceQA, OK-VQA, VQA-Introspect, and MATH without multi-agent
deliberation or graph reasoning.

Outputs:
1. Per-sample §17 JSONL traces for each dataset
2. Consolidated JSON results table (results/baseline/baseline_results.json)
3. Markdown summary report (results/baseline/baseline_summary.md)
"""

from __future__ import annotations

import argparse
import json
import logging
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

from amgot_vqa.backbones.llm import get_llm_client, llm_complete
from amgot_vqa.backbones.vlm import get_vlm_client, vlm_generate
from amgot_vqa.core.config import load_config
from amgot_vqa.core.types import Sample, Trace
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.datasets.scorers import score_prediction
from amgot_vqa.utils.text_norm import normalize_answer
from amgot_vqa.utils.trace_logger import TraceLogger, build_blank_round

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AMGoT-VQA.Baseline")


def format_scienceqa_prompt(question: str, choices: Optional[List[str]]) -> str:
    """Formats multiple-choice prompt for VLM."""
    prompt = f"Question: {question}\n"
    if choices:
        prompt += "Choices:\n"
        letters = ["A", "B", "C", "D", "E"]
        for idx, c in enumerate(choices):
            letter = letters[idx] if idx < len(letters) else str(idx)
            prompt += f"({letter}) {c}\n"
        prompt += "Answer with the single correct option letter and text short answer:"
    else:
        prompt += "Answer short answer:"
    return prompt


def run_baseline_evaluation(
    config_path: str = "configs/default.yaml",
    datasets: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
    output_dir: str = "results/baseline",
    mock: bool = False,
) -> Dict[str, Any]:
    """
    Executes frozen-backbone baseline across requested datasets.
    """
    out_path = Path(output_dir).resolve()
    trace_dir = out_path / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load configuration
    cfg = load_config(config_path)
    config_hash = cfg.compute_hash()
    logger.info(f"Loaded config: {config_path} (hash: {config_hash})")

    target_datasets = datasets or ["scienceqa", "okvqa", "vqa_introspect", "math"]
    effective_max = max_samples if max_samples is not None else cfg.dataset.max_samples

    # 2. Initialize Backbones
    vlm_client = get_vlm_client(
        model_choice=cfg.models.vlm_choice,
        device=cfg.models.device,
        load_in_8bit=cfg.models.load_in_8bit,
        mock=mock,
    )
    llm_client = get_llm_client(
        model_choice=cfg.models.llm_model,
        device=cfg.models.device,
        mock=mock,
    )

    overall_results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config_path": str(config_path),
        "config_hash": config_hash,
        "vlm_model": cfg.models.vlm_choice,
        "llm_model": cfg.models.llm_model,
        "is_mock": mock or vlm_client.mock,
        "datasets": {},
    }

    print("\n" + "=" * 70)
    print("AMGoT-VQA Frozen-Backbone Baseline Evaluation")
    print("=" * 70)
    print(f"VLM Backbone : {cfg.models.vlm_choice} (Mock: {vlm_client.mock})")
    print(f"LLM Backbone : {cfg.models.llm_model} (Mock: {llm_client.mock})")
    print(f"Datasets     : {', '.join(target_datasets)}")
    print(f"Max Samples  : {effective_max} per dataset")
    print(f"Output Dir   : {out_path}")
    print("=" * 70 + "\n")

    for ds_name in target_datasets:
        logger.info(f"--- Evaluating Dataset: {ds_name.upper()} ---")
        split = "test" if ds_name in ("scienceqa", "math") else "val"
        samples = load_benchmark(
            name=ds_name, split=split, max_samples=effective_max
        )
        logger.info(f"Loaded {len(samples)} samples for {ds_name}")

        trace_file = trace_dir / f"{ds_name}_baseline.jsonl"
        # Reset trace file if exists
        if trace_file.is_file():
            trace_file.unlink()
        trace_logger = TraceLogger(trace_file)

        total_samples = len(samples)
        total_score = 0.0
        start_time = time.time()

        for idx, sample in enumerate(samples, 1):
            t0 = time.time()

            # 3. Direct Answering
            if ds_name == "math" or sample.metadata.get("is_text_only"):
                # MATH: Text-only causal generation
                prediction = llm_client.complete(sample.question, max_tokens=100)
                pred_clean = prediction.strip()
                candidates_log = [{"text": pred_clean, "p0": 1.0, "p_final": 1.0, "F_final": 1.0}]
            else:
                # Multimodal: VLM direct answer
                if ds_name == "scienceqa":
                    prompt = format_scienceqa_prompt(sample.question, sample.choices)
                else:
                    prompt = f"Question: {sample.question}\nShort answer:"

                raw_cand = vlm_client.generate(image=sample.image, prompt=prompt, top_k=2)
                pred_clean = raw_cand[0][0] if raw_cand else "unknown"
                candidates_log = [
                    {"text": ans, "p0": float(sc), "p_final": float(sc), "F_final": 1.0}
                    for ans, sc in raw_cand
                ]

            # 4. Score prediction
            score = score_prediction(prediction=pred_clean, sample=sample)
            total_score += score
            sample_time = time.time() - t0

            # 5. Log per-sample §17 compliant trace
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
                provenance_explanation={"method": "frozen_backbone_baseline"},
                runtime=float(sample_time),
                tokens=len(pred_clean.split()),
                model_calls=1,
                seed=cfg.general.seed,
                config_hash=config_hash,
            )
            trace_logger.log(trace_obj)

            if idx % 10 == 0 or idx == total_samples:
                curr_acc = (total_score / idx) * 100
                logger.info(
                    f"[{ds_name}] Sample {idx}/{total_samples} | "
                    f"Running Acc: {curr_acc:.2f}% | Latency: {sample_time:.3f}s"
                )

        elapsed = time.time() - start_time
        avg_score = (total_score / total_samples) if total_samples > 0 else 0.0

        try:
            rel_trace = str(trace_file.relative_to(_ROOT))
        except ValueError:
            rel_trace = str(trace_file)

        ds_summary = {
            "samples": total_samples,
            "accuracy": round(avg_score * 100, 2),
            "total_score": round(total_score, 4),
            "wall_clock_sec": round(elapsed, 2),
            "avg_latency_sec": round(elapsed / max(total_samples, 1), 3),
            "trace_file": rel_trace,
        }

        overall_results["datasets"][ds_name] = ds_summary

    # 6. Save JSON & Markdown
    json_path = out_path / "baseline_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(overall_results, f, indent=2)

    md_path = out_path / "baseline_summary.md"
    _generate_markdown_summary(overall_results, md_path)

    # 7. Print Final Table
    _display_results_table(overall_results)

    logger.info(f"✓ Baseline results saved: {json_path}")
    logger.info(f"✓ Baseline summary saved: {md_path}")
    return overall_results


def _generate_markdown_summary(results: Dict[str, Any], path: Path) -> None:
    """Writes clean Markdown summary table."""
    lines = [
        "# Frozen-Backbone Baseline Results",
        "",
        f"- **Date**: {results['timestamp']}",
        f"- **VLM Model**: `{results['vlm_model']}`",
        f"- **LLM Model**: `{results['llm_model']}`",
        f"- **Config Hash**: `{results['config_hash']}`",
        f"- **Mode**: {'Mock / Offline Heuristic' if results['is_mock'] else 'Real Model Weights'}",
        "",
        "| Dataset | Metric | Samples | Baseline Accuracy (%) | Latency (s/sample) | Traces |",
        "|---|---|:---:|:---:|:---:|---|",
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
            f"| **{ds.upper()}** | {m_name} | {data['samples']} | **{data['accuracy']:.2f}%** | {data['avg_latency_sec']}s | [`{Path(data['trace_file']).name}`]({data['trace_file']}) |"
        )

    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _display_results_table(results: Dict[str, Any]) -> None:
    """Displays structured table using rich if available, else plain text."""
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title="AMGoT-VQA Frozen-Backbone Baseline Summary")
        table.add_column("Dataset", style="cyan", justify="left")
        table.add_column("Samples", justify="right")
        table.add_column("Baseline Accuracy", style="green", justify="right")
        table.add_column("Avg Latency", justify="right")
        table.add_column("Trace File", style="dim", justify="left")

        for ds, data in results["datasets"].items():
            table.add_row(
                ds.upper(),
                str(data["samples"]),
                f"{data['accuracy']:.2f}%",
                f"{data['avg_latency_sec']}s",
                data["trace_file"],
            )
        console.print(table)
    except Exception:
        print("\n" + "=" * 65)
        print(f"{'DATASET':<16} {'SAMPLES':<10} {'ACCURACY':<14} {'LATENCY'}")
        print("-" * 65)
        for ds, data in results["datasets"].items():
            print(
                f"{ds.upper():<16} {data['samples']:<10} {data['accuracy']:>6.2f}%       {data['avg_latency_sec']}s"
            )
        print("=" * 65 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen-backbone baseline across AMGoT-VQA benchmarks."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["scienceqa", "okvqa", "vqa_introspect", "math"],
        help="Datasets to evaluate.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum samples to evaluate per dataset.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/baseline",
        help="Directory to save evaluation results and traces.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode without loading large model weights.",
    )
    args = parser.parse_args()

    run_baseline_evaluation(
        config_path=args.config,
        datasets=args.datasets,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
        mock=args.mock,
    )


if __name__ == "__main__":
    main()
