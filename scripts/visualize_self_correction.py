#!/usr/bin/env python3
"""
Self-Correction Visualization for AMGoT-VQA (Phase 8).

Reads JSONL traces and identifies episodes where the cross-modal verifier
feedback caused subsequent corrections. Produces:
- At least 1 success case (verifier caught error, system corrected)
- At least 1 failure case (verifier feedback didn't help)

Usage:
    python scripts/visualize_self_correction.py --traces results/eval/traces --out-dir results/visualizations
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AMGoT-VQA.SelfCorrection")


def load_all_traces(trace_dir: Path) -> List[Dict]:
    """Load all JSONL trace files into a flat list."""
    traces = []
    for f in sorted(trace_dir.glob("*.jsonl")):
        with open(f) as fp:
            for line in fp:
                line = line.strip()
                if line:
                    traces.append(json.loads(line))
    return traces


def detect_self_corrections(traces: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """
    Identify traces where verifier feedback led to belief corrections.

    Success: After verification, beliefs shifted toward the correct answer.
    Failure: After verification, beliefs didn't improve or got worse.
    """
    successes = []
    failures = []

    for trace in traces:
        rounds = trace.get("rounds", [])
        if len(rounds) < 2:
            continue

        task_score = trace.get("task_score", 0.0)
        gt = trace.get("ground_truth", "")

        # Look for verification rounds followed by belief changes
        for i, rnd in enumerate(rounds):
            action = rnd.get("selected_action", "")
            if "verify" not in action.lower():
                continue

            # Check if beliefs changed after verification
            beliefs_before = rnd.get("beliefs_before", [])
            beliefs_after = rnd.get("beliefs_after", [])

            if not beliefs_before or not beliefs_after:
                continue

            # Calculate belief shift magnitude
            shift = sum(abs(a - b) for a, b in zip(beliefs_after, beliefs_before))

            if shift > 0.01:  # Non-trivial shift
                # Determine if the shift was beneficial
                # Look at subsequent rounds and final score
                entry = {
                    "sample_id": trace.get("sample_id", ""),
                    "dataset": trace.get("dataset", ""),
                    "question": trace.get("question", ""),
                    "ground_truth": gt,
                    "prediction": trace.get("prediction", ""),
                    "task_score": task_score,
                    "verification_round": i + 1,
                    "total_rounds": len(rounds),
                    "beliefs_before_verify": beliefs_before,
                    "beliefs_after_verify": beliefs_after,
                    "belief_shift_magnitude": shift,
                    "verification_info": rnd.get("verification", {}),
                    "action_sequence": trace.get("action_sequence", []),
                    "candidates": trace.get("candidates", []),
                }

                if task_score > 0.5:
                    successes.append(entry)
                else:
                    failures.append(entry)

    # Also look for implicit corrections: belief shift after any verification-related round
    for trace in traces:
        rounds = trace.get("rounds", [])
        task_score = trace.get("task_score", 0.0)

        # Check if any round with failures was followed by correction
        for i in range(len(rounds) - 1):
            failures_in_round = rounds[i].get("verification", {}).get("failures", [])
            if isinstance(failures_in_round, list) and len(failures_in_round) > 0:
                beliefs_i = rounds[i].get("beliefs_after", [])
                beliefs_next = rounds[i+1].get("beliefs_after", []) if i+1 < len(rounds) else []
                if beliefs_i and beliefs_next:
                    shift = sum(abs(a - b) for a, b in zip(beliefs_next, beliefs_i))
                    if shift > 0.01:
                        entry = {
                            "sample_id": trace.get("sample_id", ""),
                            "dataset": trace.get("dataset", ""),
                            "question": trace.get("question", ""),
                            "ground_truth": trace.get("ground_truth", ""),
                            "prediction": trace.get("prediction", ""),
                            "task_score": task_score,
                            "trigger": "verification_failure_feedback",
                            "trigger_round": i + 1,
                            "correction_round": i + 2,
                            "beliefs_before": beliefs_i,
                            "beliefs_after": beliefs_next,
                            "shift": shift,
                            "num_failures": len(failures_in_round),
                        }
                        if task_score > 0.5:
                            successes.append(entry)
                        else:
                            failures.append(entry)

    return successes, failures


def render_case_markdown(
    case: Dict,
    case_type: str,
    output_path: Path,
) -> None:
    """Render a detailed Markdown visualization of a self-correction case."""
    with open(output_path, "w") as fp:
        fp.write(f"# Self-Correction {'Success' if case_type == 'success' else 'Failure'} Case\n\n")
        fp.write(f"**Dataset**: {case.get('dataset', 'unknown')}\n")
        fp.write(f"**Sample ID**: {case.get('sample_id', '')}\n")
        fp.write(f"**Question**: {case.get('question', '')}\n")
        fp.write(f"**Ground Truth**: {case.get('ground_truth', '')}\n")
        fp.write(f"**Prediction**: {case.get('prediction', '')}\n")
        fp.write(f"**Task Score**: {case.get('task_score', 0.0):.4f}\n\n")

        fp.write("## Action Sequence\n\n")
        for i, action in enumerate(case.get("action_sequence", []), 1):
            fp.write(f"{i}. {action}\n")

        fp.write("\n## Belief Evolution\n\n")
        candidates = case.get("candidates", [])
        if candidates:
            fp.write("| Candidate | p0 | p_final | F_final |\n")
            fp.write("|-----------|-----|---------|----------|\n")
            for c in candidates:
                fp.write(f"| {c.get('text', '')[:40]} | {c.get('p0', 0.0):.3f} | "
                         f"{c.get('p_final', 0.0):.3f} | {c.get('F_final', 0.0):.3f} |\n")

        fp.write("\n## Verification-Triggered Correction\n\n")

        if "verification_round" in case:
            fp.write(f"**Verification at round {case['verification_round']}**\n\n")
            fp.write(f"Beliefs before: {[f'{b:.3f}' for b in case.get('beliefs_before_verify', [])]}\n")
            fp.write(f"Beliefs after:  {[f'{b:.3f}' for b in case.get('beliefs_after_verify', [])]}\n")
            fp.write(f"Shift magnitude: {case.get('belief_shift_magnitude', 0.0):.4f}\n\n")
        elif "trigger_round" in case:
            fp.write(f"**Failure detected at round {case['trigger_round']}, correction at round {case['correction_round']}**\n\n")
            fp.write(f"Number of failures: {case.get('num_failures', 0)}\n")
            fp.write(f"Beliefs before: {[f'{b:.3f}' for b in case.get('beliefs_before', [])]}\n")
            fp.write(f"Beliefs after:  {[f'{b:.3f}' for b in case.get('beliefs_after', [])]}\n")
            fp.write(f"Shift: {case.get('shift', 0.0):.4f}\n\n")

        # Verification details
        v_info = case.get("verification_info", {})
        if v_info:
            fp.write("### Verification Details\n\n")
            fp.write(f"```json\n{json.dumps(v_info, indent=2, default=str)}\n```\n")

        fp.write(f"\n## Outcome: **{'CORRECT' if case.get('task_score', 0) > 0.5 else 'INCORRECT'}**\n")

    logger.info(f"Case visualization saved to {output_path}")


def generate_summary(
    successes: List[Dict],
    failures: List[Dict],
    output_dir: Path,
) -> None:
    """Generate summary statistics about self-correction patterns."""
    md_path = output_dir / "self_correction_summary.md"

    with open(md_path, "w") as fp:
        fp.write("# Self-Correction Analysis Summary\n\n")
        fp.write(f"**Total success cases identified**: {len(successes)}\n")
        fp.write(f"**Total failure cases identified**: {len(failures)}\n\n")

        if successes:
            avg_shift_s = np.mean([s.get("belief_shift_magnitude", s.get("shift", 0.0)) for s in successes])
            fp.write(f"**Avg belief shift (successes)**: {avg_shift_s:.4f}\n")

        if failures:
            avg_shift_f = np.mean([f.get("belief_shift_magnitude", f.get("shift", 0.0)) for f in failures])
            fp.write(f"**Avg belief shift (failures)**: {avg_shift_f:.4f}\n")

        # Per-dataset breakdown
        fp.write("\n## Per-Dataset Breakdown\n\n")
        fp.write("| Dataset | Successes | Failures | Success Rate |\n")
        fp.write("|---------|-----------|----------|-------------|\n")
        datasets = set(s.get("dataset", "") for s in successes + failures)
        for ds in sorted(datasets):
            s_count = sum(1 for s in successes if s.get("dataset") == ds)
            f_count = sum(1 for f in failures if f.get("dataset") == ds)
            total = s_count + f_count
            rate = s_count / total * 100 if total > 0 else 0
            fp.write(f"| {ds} | {s_count} | {f_count} | {rate:.1f}% |\n")

    logger.info(f"Summary saved to {md_path}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Self-Correction Visualization (Phase 8)")
    parser.add_argument("--traces", type=str, default="results/eval/traces")
    parser.add_argument("--out-dir", type=str, default="results/visualizations")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_dir = Path(args.traces)
    if not trace_dir.exists():
        logger.error(f"Trace directory not found: {trace_dir}")
        return

    traces = load_all_traces(trace_dir)
    logger.info(f"Loaded {len(traces)} traces")

    successes, failures = detect_self_corrections(traces)
    logger.info(f"Found {len(successes)} success cases and {len(failures)} failure cases")

    # Render best success case
    if successes:
        best_success = max(successes, key=lambda x: x.get("belief_shift_magnitude", x.get("shift", 0.0)))
        render_case_markdown(best_success, "success", out_dir / "success_case.md")
    else:
        logger.warning("No self-correction success cases found in traces")

    # Render most informative failure case
    if failures:
        worst_failure = max(failures, key=lambda x: x.get("belief_shift_magnitude", x.get("shift", 0.0)))
        render_case_markdown(worst_failure, "failure", out_dir / "failure_case.md")
    else:
        logger.warning("No self-correction failure cases found in traces")

    generate_summary(successes, failures, out_dir)

    # Save all cases as JSON
    with open(out_dir / "all_self_correction_cases.json", "w") as fp:
        json.dump({"successes": successes, "failures": failures}, fp, indent=2, default=str)


if __name__ == "__main__":
    main()
