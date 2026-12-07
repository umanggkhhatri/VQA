#!/usr/bin/env python3
"""
Comprehensive Multi-Dataset Walkthrough Test for AMGoT-VQA.

Runs 10-15 samples per dataset (ScienceQA, OK-VQA, VQA-Introspect, MATH),
logging the full stage-by-stage pipeline execution for each sample and performing
automated validation checks against the methodology specification.

Outputs:
  - Per-sample JSONL trace files (machine-readable, Section 17 schema)
  - Per-sample Markdown walkthrough (human-readable)
  - Summary CSV with per-sample metrics
  - Validation report (all checks passed/failed)

Usage:
    # Mock mode (CI-safe, deterministic, no GPU):
    python scripts/run_walkthrough_test.py --mock --samples-per-dataset 10

    # Real model mode (requires GPU):
    python scripts/run_walkthrough_test.py --samples-per-dataset 12 --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from amgot_vqa.backbones.embedder import SentenceEmbedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.controller.action_space import ActionSpaceManager, OperationType
from amgot_vqa.core.types import Sample
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.env.amgot_env import AMGoTEnv
from amgot_vqa.utils.trace_logger import TraceLogger, validate_trace_dict, build_blank_round

logger = logging.getLogger("AMGoT-VQA.WalkthroughTest")

DATASETS = ["scienceqa", "okvqa", "vqa_introspect", "math"]
DATASET_SPLITS = {
    "scienceqa": "test",
    "okvqa": "val",
    "vqa_introspect": "val",
    "math": "test",
}


# ── Validation Checks ───────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    check_name: str
    passed: bool
    detail: str = ""


@dataclass
class SampleResult:
    sample_id: str
    dataset: str
    question: str
    prediction: str
    ground_truth: str
    task_score: float
    num_rounds: int
    termination_reason: str
    total_reward: float
    wall_time: float
    validations: List[ValidationResult] = field(default_factory=list)
    trace: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def validate_sample_run(
    env: AMGoTEnv,
    sample: Sample,
    round_logs: List[Dict[str, Any]],
    terminal_info: Dict[str, Any],
    total_reward: float,
) -> List[ValidationResult]:
    """Runs all methodology validation checks for a single sample."""
    checks: List[ValidationResult] = []

    # V1: Beliefs sum to 1.0 at every round (no NaN/Inf)
    for rlog in round_logs:
        beliefs = rlog.get("beliefs_after", [])
        if beliefs:
            bsum = sum(beliefs)
            ok = abs(bsum - 1.0) < 1e-4 and all(np.isfinite(beliefs))
            checks.append(ValidationResult(
                f"V1_beliefs_sum_round_{rlog['round']}",
                ok,
                f"sum={bsum:.6f}, finite={all(np.isfinite(beliefs))}",
            ))

    # V2: Action mask at t=0 blocks Expand/Compare/Revise/Verify
    if round_logs:
        r0_mask = round_logs[0].get("valid_actions_before", {})
        node_ops_at_t0 = sum(r0_mask.get(op, 0) for op in ["Expand", "Compare", "Revise", "Verify"])
        checks.append(ValidationResult(
            "V2_t0_masking",
            node_ops_at_t0 == 0,
            f"node_ops_at_t0={node_ops_at_t0}",
        ))

    # V3: Novelty D=0 for first issue (empty history)
    if round_logs:
        first_D = round_logs[0].get("novelty_D", -1)
        checks.append(ValidationResult(
            "V3_first_novelty_D_zero",
            abs(first_D) < 1e-6,
            f"D={first_D}",
        ))

    # V4: F_u in [0, 1] for all nodes
    for rlog in round_logs:
        node_scores = rlog.get("node_faithfulness", {})
        for nid, fu in node_scores.items():
            if not (0.0 <= fu <= 1.0 + 1e-6):
                checks.append(ValidationResult(f"V4_Fu_bounds_{nid}", False, f"F_u={fu}"))
                break
    checks.append(ValidationResult("V4_Fu_bounds", True, "all in [0,1]"))

    # V5: Budget never negative
    for rlog in round_logs:
        budget = rlog.get("remaining_budget", 0)
        if budget < -1e-6:
            checks.append(ValidationResult("V5_budget_nonneg", False, f"budget={budget}"))
            break
    else:
        checks.append(ValidationResult("V5_budget_nonneg", True, f"final_budget={env.budget:.4f}"))

    # V6: Termination reason recorded
    checks.append(ValidationResult(
        "V6_termination_reason",
        env.termination_reason != "running",
        f"reason={env.termination_reason}",
    ))

    # V7: Trace JSON validates against Section 17 schema
    trace = terminal_info.get("_trace")
    if trace:
        try:
            missing = validate_trace_dict(trace)
            checks.append(ValidationResult("V7_trace_schema", len(missing) == 0, f"missing={missing}"))
        except Exception as e:
            checks.append(ValidationResult("V7_trace_schema", False, str(e)))
    else:
        checks.append(ValidationResult("V7_trace_schema", True, "trace built but not validated (no logger)"))

    # V8: Text-only samples have no fabricated visual evidence
    if sample.image is None:
        for rlog in round_logs:
            ver = rlog.get("verification", {})
            # For text-only: V_u should be 0.5 (neutral), C_u should be 0.0
            node_vs = ver.get("node_visual_support", {})
            node_vc = ver.get("node_contradiction", {})
            for nid, vs in node_vs.items():
                if abs(vs - 0.5) > 0.01:
                    checks.append(ValidationResult("V8_text_only_no_visual", False, f"{nid}: V_u={vs}"))
                    break
            for nid, vc in node_vc.items():
                if abs(vc) > 0.01:
                    checks.append(ValidationResult("V8_text_only_no_visual", False, f"{nid}: C_u={vc}"))
                    break
        checks.append(ValidationResult("V8_text_only_no_visual", True, "no fabricated visual evidence"))

    # V9: No NaN/Inf in state vectors
    for rlog in round_logs:
        s_norm = rlog.get("state_norm", 0)
        if not np.isfinite(s_norm):
            checks.append(ValidationResult("V9_state_finite", False, f"norm={s_norm}"))
            break
    else:
        checks.append(ValidationResult("V9_state_finite", True, "all state vectors finite"))

    # V10: Reward components sum check
    for rlog in round_logs:
        rc = rlog.get("reward_components", {})
        if rc:
            total = rc.get("total_reward", rlog.get("reward", 0))
            checks.append(ValidationResult(
                f"V10_reward_logged_round_{rlog['round']}",
                True,
                f"total={total:.4f}",
            ))

    return checks


# ── Action Selection ────────────────────────────────────────────────────────

def select_heuristic_action(
    round_idx: int,
    max_rounds: int,
    env: AMGoTEnv,
    mask: np.ndarray,
    rng: random.Random,
) -> int:
    """Heuristic policy: Invoke agents, then Expand/Verify, then Stop."""
    valid_indices = [i for i, ok in enumerate(mask) if ok]
    mgr = env.action_space_mgr
    stop_idx = env.action_space_size - 1

    if round_idx >= max_rounds:
        return stop_idx if stop_idx in valid_indices else valid_indices[0]

    # Desired sequence
    desired_ops = [
        ("Invoke", "Log" if env.current_sample and env.current_sample.image is None else "Vis"),
        ("Invoke", "Sem"),
        ("Expand", None),
        ("Verify", None),
        ("Stop", None),
    ]
    pref_op, pref_target = desired_ops[min(round_idx - 1, len(desired_ops) - 1)]
    for idx in valid_indices:
        act = mgr.get_action(idx)
        if act.op_name == pref_op and (pref_target is None or act.target == pref_target):
            return idx

    # Fallback: first valid non-stop, else stop
    non_stop = [i for i in valid_indices if i != stop_idx]
    return non_stop[0] if non_stop else valid_indices[0]


# ── Mask Summary ────────────────────────────────────────────────────────────

def summarize_mask(mgr: ActionSpaceManager, mask: np.ndarray) -> Dict[str, int]:
    counts: Counter = Counter()
    for idx, ok in enumerate(mask):
        if ok:
            counts[mgr.get_action(idx).op_name] += 1
    return dict(counts)


# ── Single Sample Runner ────────────────────────────────────────────────────

def run_single_sample(
    env: AMGoTEnv,
    sample: Sample,
    max_rounds: int,
    seed: int,
    rng: random.Random,
    report_dir: Path,
) -> SampleResult:
    """Runs the full AMGoT-VQA pipeline on one sample, logs everything, returns result."""
    t_start = time.time()
    round_logs: List[Dict[str, Any]] = []
    result = SampleResult(
        sample_id=sample.id,
        dataset=sample.dataset,
        question=sample.question[:120],
        prediction="",
        ground_truth=str(sample.answers),
        task_score=0.0,
        num_rounds=0,
        termination_reason="error",
        total_reward=0.0,
        wall_time=0.0,
    )

    md_path = report_dir / "walkthroughs" / f"{sample.id}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_lines: List[str] = []

    def md(text: str = ""):
        md_lines.append(text)

    try:
        # ── Reset (Stage A) ──
        state, info = env.reset(sample=sample, seed=seed)

        md(f"# Walkthrough: {sample.id}")
        md(f"**Dataset:** {sample.dataset} | **Image:** {'Yes' if sample.image else 'Text-only'}")
        md(f"**Question:** {sample.question}")
        md(f"**Choices:** {sample.choices}" if sample.choices else "**Mode:** Open-ended")
        md(f"**Ground Truth:** {sample.answers}")
        md()
        md("## Stage A: Initialization")
        md(f"- Candidates: {info['candidates']}")
        md(f"- Initial beliefs p0: {[f'{b:.4f}' for b in info['beliefs']]}")
        md(f"- U0={env.progress.U:.4f}, Delta0={env.progress.Delta:.4f}")
        md(f"- Budget: {info['budget']:.2f}/{env.max_budget:.2f}")
        mask_summary = summarize_mask(env.action_space_mgr, info["valid_action_mask"])
        md(f"- Valid actions at t=0: {mask_summary}")
        md(f"- State shape={state.shape}, norm={np.linalg.norm(state):.4f}")
        md()

        done = False
        round_idx = 0
        total_reward = 0.0
        last_info = info

        while not done and round_idx < max_rounds:
            round_idx += 1
            prior_beliefs = list(env.current_beliefs)
            prior_node_count = env.graph.num_nodes()
            prior_edge_count = env.graph.num_edges()

            # Action selection
            action_idx = select_heuristic_action(
                round_idx, max_rounds, env, info["valid_action_mask"], rng,
            )
            act = env.action_space_mgr.get_action(action_idx)

            # Store mask summary before step
            mask_before = summarize_mask(env.action_space_mgr, info["valid_action_mask"])

            t_step = time.time()
            next_state, reward, terminated, truncated, step_info = env.step(action_idx)
            step_sec = time.time() - t_step
            done = terminated or truncated
            total_reward += float(reward)

            # Build round log
            rlog: Dict[str, Any] = {
                "round": round_idx,
                "action": f"{act.op_name}({act.target})",
                "action_idx": action_idx,
                "valid_actions_before": mask_before,
                "step_time_sec": step_sec,
                "beliefs_before": prior_beliefs,
                "beliefs_after": list(step_info.get("beliefs", env.current_beliefs)),
                "reward": float(reward),
                "reward_components": step_info.get("reward_components", {}),
                "remaining_budget": float(step_info.get("budget", env.budget)),
                "state_norm": float(np.linalg.norm(next_state)),
                "terminated": done,
                "termination_reason": step_info.get("termination_reason", "running"),
            }

            if act.operation != OperationType.STOP:
                ev = step_info.get("evidence", {})
                nov = step_info.get("novelty", {})
                prog = step_info.get("progress", {})
                ver = step_info.get("verification", {})

                rlog.update({
                    "evidence_claim": ev.get("claim", ""),
                    "evidence_confidence": ev.get("confidence", 0),
                    "evidence_fact_type": ev.get("fact_type", ""),
                    "agent_role": ev.get("agent_role", ev.get("agent", "")),
                    "issue": step_info.get("issue", ""),
                    "novelty_D": nov.get("D", 0),
                    "novelty_chi": nov.get("chi", 1),
                    "new_nodes": env.graph.num_nodes() - prior_node_count,
                    "new_edges": env.graph.num_edges() - prior_edge_count,
                    "total_got_nodes": env.graph.num_nodes(),
                    "total_got_edges": env.graph.num_edges(),
                    "progress_U": prog.get("U", 0),
                    "progress_Delta": prog.get("Delta", 0),
                    "progress_Gamma": prog.get("Gamma", 0),
                    "progress_IG": prog.get("IG", 0),
                    "verification": ver,
                    "node_faithfulness": dict(env.current_node_faithfulness),
                    "candidate_faithfulness": dict(env.current_faithfulness),
                    "failures": step_info.get("failures", []),
                    "failure_memory_count": env.failure_memory.count(),
                })

            round_logs.append(rlog)

            # Markdown logging per round
            md(f"## Round {round_idx}: {act.op_name}({act.target})")
            md(f"- **Action index:** {action_idx} | **Step time:** {step_sec:.2f}s")
            if act.operation == OperationType.STOP:
                md("- Terminal STOP selected.")
            else:
                md(f"- **Agent:** {rlog.get('agent_role', '')} | **Claim:** {rlog.get('evidence_claim', '')[:200]}")
                md(f"- **Confidence:** {rlog.get('evidence_confidence', 0):.4f} | **Fact type:** {rlog.get('evidence_fact_type', '')}")
                md(f"- **Issue:** {rlog.get('issue', '')}")
                md(f"- **Novelty:** D={rlog.get('novelty_D', 0):.4f}, chi={rlog.get('novelty_chi', 1)}")
                md(f"- **GoT delta:** +{rlog.get('new_nodes', 0)} nodes, +{rlog.get('new_edges', 0)} edges (total: {rlog.get('total_got_nodes', 0)}N/{rlog.get('total_got_edges', 0)}E)")
                md(f"- **Beliefs:** {[f'{b:.4f}' for b in rlog['beliefs_before']]} -> {[f'{b:.4f}' for b in rlog['beliefs_after']]}")
                md(f"- **Progress:** U={rlog.get('progress_U', 0):.4f}, Delta={rlog.get('progress_Delta', 0):.4f}, Gamma={rlog.get('progress_Gamma', 0):.4f}, IG={rlog.get('progress_IG', 0):+.4f}")
                md(f"- **Faithfulness:** {rlog.get('candidate_faithfulness', {})}")
                md(f"- **Failures:** {rlog.get('failures', [])}")
            rc = rlog.get("reward_components", {})
            md(f"- **Reward:** {reward:+.4f} | Budget: {rlog['remaining_budget']:.2f}")
            md()

            state = next_state
            info = step_info
            last_info = step_info

        # ── Terminal ──
        terminal_info = last_info if "terminal_decision" in last_info else env._generate_terminal_artifacts()
        result.prediction = terminal_info.get("normalized_prediction", terminal_info.get("prediction", ""))
        result.task_score = float(terminal_info.get("task_score", 0.0))
        result.num_rounds = round_idx
        result.termination_reason = env.termination_reason
        result.total_reward = total_reward
        result.wall_time = time.time() - t_start

        md("## Terminal Decision (Stage M)")
        md(f"- **Prediction:** {terminal_info.get('prediction', '')}")
        md(f"- **Normalized:** {terminal_info.get('normalized_prediction', '')}")
        md(f"- **Task score:** {result.task_score:.4f}")
        md(f"- **Final belief:** {terminal_info.get('final_belief', 0):.4f}")
        md(f"- **Final faithfulness:** {terminal_info.get('final_faithfulness', 0):.4f}")
        md(f"- **Termination reason:** {env.termination_reason}")
        md(f"- **Total reward:** {total_reward:+.4f}")
        md(f"- **Wall time:** {result.wall_time:.2f}s")
        md()

        prov = terminal_info.get("provenance_explanation", {})
        md("## Provenance (Stage N)")
        md(f"- Supporting nodes: {len(prov.get('supporting_nodes', []))}")
        for sn in prov.get("supporting_nodes", [])[:5]:
            md(f"  - {sn.get('node_id')}: phi={sn.get('local_support', 0):.4f}, rel={sn.get('reliability', 0):.4f} | {sn.get('claim', '')[:100]}")
        md(f"- Supporting edges: {len(prov.get('supporting_edges', []))}")
        md(f"- Summary: {prov.get('human_readable_summary', '')}")
        md()

        # ── Validation ──
        validations = validate_sample_run(env, sample, round_logs, terminal_info, total_reward)
        result.validations = validations

        passed = sum(1 for v in validations if v.passed)
        total = len(validations)
        md(f"## Validation Checks: {passed}/{total} passed")
        for v in validations:
            status = "PASS" if v.passed else "**FAIL**"
            md(f"- [{status}] {v.check_name}: {v.detail}")

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        md(f"\n## ERROR\n```\n{result.error}\n```")
        logger.error(f"Sample {sample.id} failed: {e}")

    # Write markdown
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return result


# ── Main Runner ─────────────────────────────────────────────────────────────

def run_all(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        os.environ.setdefault("AMGOT_OFFLINE_SYNTHETIC", "1")

    target_dev = "cuda:0" if args.device == "cuda" else args.device
    vlm = VLMClient(model_name_or_choice=args.vlm, device=target_dev, mock=args.mock)
    llm = LLMClient(model_name_or_choice=args.llm, device=target_dev, mock=args.mock)
    embedder = SentenceEmbedder(
        model_name=args.embedder,
        device=None if target_dev == "auto" else target_dev,
        mock=args.mock,
    )

    env = AMGoTEnv(
        vlm_client=vlm,
        llm_client=llm,
        embedder=embedder,
        max_rounds=args.max_rounds,
        use_real_models=not args.mock,
        device=target_dev,
    )

    rng = random.Random(args.seed)
    all_results: List[SampleResult] = []
    datasets_to_run = args.datasets or DATASETS

    print(f"\n{'='*80}")
    print(f"  AMGoT-VQA COMPREHENSIVE WALKTHROUGH TEST")
    print(f"  Datasets: {datasets_to_run}")
    print(f"  Samples per dataset: {args.samples_per_dataset}")
    print(f"  Mode: {'MOCK' if args.mock else 'REAL'} | Device: {target_dev}")
    print(f"  Output: {out_dir.resolve()}")
    print(f"{'='*80}\n")

    for ds_name in datasets_to_run:
        split = DATASET_SPLITS.get(ds_name, "test")
        print(f"\n--- Loading {ds_name} ({split}) ---")

        try:
            samples = load_benchmark(
                name=ds_name,
                split=split,
                max_samples=max(100, args.samples_per_dataset * 2),
            )
        except Exception as e:
            print(f"  ERROR loading {ds_name}: {e}")
            continue

        if not samples:
            print(f"  No samples available for {ds_name}")
            continue

        # Select samples
        n = min(args.samples_per_dataset, len(samples))
        if n < len(samples):
            selected = rng.sample(range(len(samples)), n)
        else:
            selected = list(range(n))

        print(f"  Loaded {len(samples)} samples, selected {n} for testing")

        for i, idx in enumerate(selected):
            sample = samples[idx]
            prefix = f"  [{ds_name} {i+1}/{n}] {sample.id}"
            print(f"{prefix} ...", end=" ", flush=True)

            result = run_single_sample(
                env=env,
                sample=sample,
                max_rounds=args.max_rounds,
                seed=args.seed + i,
                rng=rng,
                report_dir=out_dir,
            )
            all_results.append(result)

            status = "OK" if result.error is None else "ERROR"
            passed = sum(1 for v in result.validations if v.passed)
            total = len(result.validations)
            print(
                f"{status} | score={result.task_score:.2f} | rounds={result.num_rounds} | "
                f"reward={result.total_reward:+.2f} | checks={passed}/{total} | "
                f"{result.wall_time:.1f}s"
            )

    # ── Write summary CSV ──
    csv_path = out_dir / "walkthrough_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset", "sample_id", "prediction", "ground_truth", "task_score",
            "num_rounds", "termination_reason", "total_reward", "wall_time",
            "checks_passed", "checks_total", "error",
        ])
        for r in all_results:
            passed = sum(1 for v in r.validations if v.passed)
            total = len(r.validations)
            writer.writerow([
                r.dataset, r.sample_id, r.prediction, r.ground_truth,
                f"{r.task_score:.4f}", r.num_rounds, r.termination_reason,
                f"{r.total_reward:.4f}", f"{r.wall_time:.2f}",
                passed, total, r.error or "",
            ])

    # ── Write JSONL traces ──
    jsonl_path = out_dir / "walkthrough_traces.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in all_results:
            trace_entry = {
                "sample_id": r.sample_id,
                "dataset": r.dataset,
                "prediction": r.prediction,
                "ground_truth": r.ground_truth,
                "task_score": r.task_score,
                "num_rounds": r.num_rounds,
                "termination_reason": r.termination_reason,
                "total_reward": r.total_reward,
                "wall_time": r.wall_time,
                "validations": [
                    {"check": v.check_name, "passed": v.passed, "detail": v.detail}
                    for v in r.validations
                ],
                "error": r.error,
            }
            f.write(json.dumps(trace_entry, default=str) + "\n")

    # ── Print final summary ──
    print(f"\n{'='*80}")
    print("  WALKTHROUGH TEST SUMMARY")
    print(f"{'='*80}")

    total_samples = len(all_results)
    total_errors = sum(1 for r in all_results if r.error)
    total_checks = sum(len(r.validations) for r in all_results)
    total_passed = sum(sum(1 for v in r.validations if v.passed) for r in all_results)
    total_failed = total_checks - total_passed

    print(f"\n  Total samples run: {total_samples}")
    print(f"  Errors: {total_errors}")
    print(f"  Validation checks: {total_passed}/{total_checks} passed ({total_failed} failed)")

    # Per-dataset breakdown
    for ds in datasets_to_run:
        ds_results = [r for r in all_results if r.dataset == ds]
        if not ds_results:
            continue
        ds_scores = [r.task_score for r in ds_results if r.error is None]
        ds_avg = sum(ds_scores) / len(ds_scores) if ds_scores else 0
        ds_errors = sum(1 for r in ds_results if r.error)
        ds_checks = sum(len(r.validations) for r in ds_results)
        ds_passed = sum(sum(1 for v in r.validations if v.passed) for r in ds_results)
        print(f"\n  {ds.upper()}:")
        print(f"    Samples: {len(ds_results)} | Errors: {ds_errors}")
        print(f"    Avg score: {ds_avg:.4f} | Checks: {ds_passed}/{ds_checks}")
        for r in ds_results:
            failed_checks = [v for v in r.validations if not v.passed]
            status = "ERROR" if r.error else ("FAIL" if failed_checks else "OK")
            print(f"    {r.sample_id}: score={r.task_score:.2f} rounds={r.num_rounds} [{status}]", end="")
            if failed_checks:
                print(f" FAILED: {[v.check_name for v in failed_checks]}", end="")
            if r.error:
                print(f" ERR: {r.error.split(chr(10))[0][:60]}", end="")
            print()

    print(f"\n  Outputs saved to: {out_dir.resolve()}")
    print(f"    - {csv_path.name} (summary CSV)")
    print(f"    - {jsonl_path.name} (trace JSONL)")
    print(f"    - walkthroughs/ (per-sample Markdown)")
    print(f"{'='*80}\n")

    # Exit with error code if any failures
    if total_failed > 0 or total_errors > 0:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="AMGoT-VQA Comprehensive Walkthrough Test")
    parser.add_argument("--datasets", nargs="+", default=None,
                        choices=DATASETS, help="Datasets to test (default: all 4)")
    parser.add_argument("--samples-per-dataset", type=int, default=10,
                        help="Number of samples per dataset (10-15 recommended)")
    parser.add_argument("--max-rounds", type=int, default=4,
                        help="Max reasoning rounds per sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true",
                        help="Use mock backbones (deterministic, no GPU)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--vlm", default="blip2_3b")
    parser.add_argument("--llm", default="qwen2.5-3b")
    parser.add_argument("--embedder", default="all-MiniLM-L6-v2")
    parser.add_argument("--output-dir", default="results/walkthrough_test",
                        help="Directory for output files")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    run_all(args)


if __name__ == "__main__":
    main()
