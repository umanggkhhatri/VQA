#!/usr/bin/env python3
"""
Full AMGoT-VQA Pipeline Evaluation (Phase 8).

Runs the complete AMGoT-VQA deliberation pipeline on all 4 benchmark datasets
using either a trained PPO controller, heuristic policy, or random-valid policy.
Saves per-sample JSONL traces conforming to Section 17 schema, per-dataset
accuracy scores, and a consolidated results JSON + Markdown summary.

Usage:
    # Heuristic policy on all datasets (real models on GPU)
    python scripts/run_eval.py --device cuda:0 --policy heuristic --max-samples 50

    # Trained PPO controller
    python scripts/run_eval.py --device cuda:0 --policy ppo --checkpoint results/checkpoints/checkpoint_best.pt

    # Quick test with 7 samples per dataset
    python scripts/run_eval.py --device cuda:0 --max-samples 7

    # Mock mode (fast, no GPU)
    python scripts/run_eval.py --mock --max-samples 10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from amgot_vqa.controller.policy import HierarchicalActorCritic, STATE_DIM_483
from amgot_vqa.core.types import Sample
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.datasets.scorers import score_prediction
from amgot_vqa.env.amgot_env import AMGoTEnv
from amgot_vqa.controller.reward import RewardEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AMGoT-VQA.Eval")

DATASETS = ["scienceqa", "okvqa", "vqa_introspect", "math"]
DEFAULT_EVAL_SPLITS = {
    "scienceqa": "test",
    "okvqa": "val",
    "vqa_introspect": "val",
    "math": "test",
}
METRIC_NAMES = {
    "scienceqa": "Choice Accuracy",
    "okvqa": "VQA Soft Score",
    "vqa_introspect": "VQA Soft Score",
    "math": "Symbolic Equivalence",
}


def select_action_heuristic(
    round_idx: int,
    max_rounds: int,
    env: AMGoTEnv,
    mask: np.ndarray,
    rng: random.Random,
) -> int:
    """Heuristic policy: Invoke -> Expand -> Compare -> Verify -> Stop."""
    mgr = env.action_space_mgr

    # Preferred operation sequence
    if round_idx <= 2:
        preferred_ops = [OperationType.INVOKE]
    elif round_idx <= 3:
        preferred_ops = [OperationType.EXPAND, OperationType.COMPARE]
    elif round_idx <= max_rounds - 1:
        preferred_ops = [OperationType.VERIFY, OperationType.REVISE]
    else:
        preferred_ops = [OperationType.STOP]

    # Find valid actions matching preferred ops
    for op in preferred_ops:
        valid_indices = []
        for idx in range(len(mask)):
            if mask[idx]:
                action = mgr.get_action(idx)
                if action.operation == op:
                    valid_indices.append(idx)
        if valid_indices:
            return rng.choice(valid_indices)

    # Fallback: random valid action
    valid = [i for i, m in enumerate(mask) if m]
    return rng.choice(valid) if valid else 0


def select_action_random(mask: np.ndarray, rng: random.Random) -> int:
    """Random-valid policy."""
    valid = [i for i, m in enumerate(mask) if m]
    return rng.choice(valid) if valid else 0


def run_episode(
    env: AMGoTEnv,
    sample: Sample,
    policy_mode: str,
    policy_net: Optional[HierarchicalActorCritic],
    max_rounds: int,
    seed: int,
) -> Dict[str, Any]:
    """Run a single AMGoT-VQA episode and return a full trace dict."""
    rng = random.Random(seed)
    t0 = time.time()

    state, info = env.reset(sample=sample, seed=seed)
    rounds_data = []
    done = False
    total_reward = 0.0
    total_tokens = 0
    total_model_calls = 0
    action_sequence = []

    for round_idx in range(1, max_rounds + 1):
        mask = info.get("valid_action_mask")
        beliefs_before = list(env.current_beliefs)

        # Action selection
        if policy_mode == "ppo" and policy_net is not None:
            action_idx, _, _ = policy_net.act(state, mask=mask, deterministic=True)
        elif policy_mode == "heuristic":
            action_idx = select_action_heuristic(round_idx, max_rounds, env, mask, rng)
        else:
            action_idx = select_action_random(mask, rng)

        action_obj = env.action_space_mgr.get_action(action_idx)
        action_sequence.append(f"{action_obj.op_name}({action_obj.target})")

        next_state, reward, terminated, truncated, step_info = env.step(action_idx)
        done = bool(terminated or truncated)
        total_reward += float(reward)

        # Estimate tokens and model calls from evidence
        evidence = step_info.get("evidence", {})
        claim = evidence.get("claim", "") if isinstance(evidence, dict) else ""
        total_tokens += max(1, len(claim.split()))
        total_model_calls += 1

        rc = step_info.get("reward_components", {})
        progress = step_info.get("progress", {})

        round_data = {
            "t": round_idx,
            "selected_action": action_obj.op_name,
            "target": str(action_obj.target),
            "issue": step_info.get("issue", ""),
            "novelty": step_info.get("novelty", {}),
            "beliefs_before": beliefs_before,
            "beliefs_after": list(env.current_beliefs),
            "progress": progress,
            "verification": {},
            "reward_components": rc,
            "reward": float(reward),
            "cost": rc.get("computation_cost", rc.get("cost", 0.0)),
            "remaining_budget": step_info.get("budget", 0.0),
        }

        # Verification info
        v_info = step_info.get("verification", {})
        if hasattr(v_info, "to_dict"):
            round_data["verification"] = v_info.to_dict() if callable(getattr(v_info, "to_dict", None)) else {}
        elif isinstance(v_info, dict):
            round_data["verification"] = v_info

        rounds_data.append(round_data)
        state = next_state
        info = step_info

        if done:
            break

    wall_time = time.time() - t0

    # Terminal info
    task_score = float(step_info.get("task_score", rc.get("task_score", 0.0)))
    prediction = step_info.get("normalized_prediction", step_info.get("prediction", ""))
    terminal_decision = step_info.get("terminal_decision", {})
    provenance = step_info.get("provenance_explanation", {})

    # Build candidates info
    candidates_info = []
    cand_texts = env.cand_texts if hasattr(env, "cand_texts") else []
    beliefs_final = list(env.current_beliefs) if hasattr(env, "current_beliefs") else []
    faith_scores = env.current_faithfulness if hasattr(env, "current_faithfulness") else {}
    # p0 from first round's beliefs_before (env doesn't store initial_beliefs)
    p0 = rounds_data[0].get("beliefs_before", []) if rounds_data else []

    for i, text in enumerate(cand_texts):
        candidates_info.append({
            "text": text,
            "p0": float(p0[i]) if i < len(p0) else 0.0,
            "p_final": float(beliefs_final[i]) if i < len(beliefs_final) else 0.0,
            "F_final": float(faith_scores.get(text, 0.5)),
        })

    gt = ""
    if sample.answers:
        gt = sample.answers[0] if isinstance(sample.answers, list) else str(sample.answers)

    trace = {
        "sample_id": sample.id,
        "dataset": sample.dataset,
        "question": sample.question,
        "prediction": prediction,
        "ground_truth": gt,
        "task_score": task_score,
        "candidates": candidates_info,
        "rounds": rounds_data,
        "termination_reason": step_info.get("termination_reason", "unknown"),
        "action_sequence": action_sequence,
        "final_supporting_subgraph": {},
        "provenance_explanation": provenance if isinstance(provenance, dict) else {},
        "runtime": wall_time,
        "tokens": total_tokens,
        "model_calls": total_model_calls,
        "total_reward": total_reward,
        "seed": seed,
    }

    return trace


def evaluate_dataset(
    env: AMGoTEnv,
    dataset_name: str,
    samples: List[Sample],
    policy_mode: str,
    policy_net: Optional[HierarchicalActorCritic],
    max_rounds: int,
    seed: int,
    trace_dir: Path,
    resume: bool = False,
) -> Dict[str, Any]:
    """Evaluate all samples from one dataset and return aggregated results."""
    logger.info(f"Evaluating {dataset_name}: {len(samples)} samples, policy={policy_mode}")

    trace_file = trace_dir / f"{dataset_name}_traces.jsonl"
    trace_file.parent.mkdir(parents=True, exist_ok=True)

    scores = []
    rewards = []
    latencies = []
    all_traces = []
    seen_ids = set()

    if resume and trace_file.is_file():
        with open(trace_file, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    t = json.loads(line)
                    sid = t.get("sample_id")
                    if sid:
                        seen_ids.add(sid)
                    scores.append(float(t.get("task_score", 0.0)))
                    rewards.append(float(t.get("total_reward", 0.0)))
                    latencies.append(float(t.get("runtime", 0.0)))
                    all_traces.append(t)
                except Exception:
                    continue
        logger.info(f"  Resuming {dataset_name}: {len(seen_ids)} existing traces kept.")

    open_mode = "a" if (resume and trace_file.is_file()) else "w"
    with open(trace_file, open_mode, encoding="utf-8") as fp:
        for idx, sample in enumerate(samples):
            if sample.id in seen_ids:
                continue
            try:
                trace = run_episode(
                    env=env,
                    sample=sample,
                    policy_mode=policy_mode,
                    policy_net=policy_net,
                    max_rounds=max_rounds,
                    seed=seed + idx,
                )
                scores.append(trace["task_score"])
                rewards.append(trace["total_reward"])
                latencies.append(trace["runtime"])

                fp.write(json.dumps(trace, default=str) + "\n")
                fp.flush()
                all_traces.append(trace)

                status = "PASS" if trace["task_score"] > 0 else "FAIL"
                logger.info(
                    f"  [{idx+1}/{len(samples)}] {status} score={trace['task_score']:.2f} "
                    f"pred='{trace['prediction'][:50]}' gt='{trace['ground_truth'][:50]}' "
                    f"({trace['runtime']:.1f}s)"
                )
            except Exception as e:
                logger.error(f"  [{idx+1}/{len(samples)}] ERROR: {e}")
                scores.append(0.0)
                rewards.append(0.0)
                latencies.append(0.0)

    accuracy = float(np.mean(scores)) if scores else 0.0
    avg_reward = float(np.mean(rewards)) if rewards else 0.0
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    return {
        "dataset": dataset_name,
        "metric_name": METRIC_NAMES.get(dataset_name, "Accuracy"),
        "num_samples": len(samples),
        "accuracy": accuracy,
        "total_score": float(np.sum(scores)),
        "avg_reward": avg_reward,
        "avg_latency_sec": avg_latency,
        "total_wall_clock_sec": float(np.sum(latencies)),
        "per_sample_scores": scores,
        "trace_file": str(trace_file),
    }


def generate_summary_markdown(results: List[Dict], output_path: Path, policy_mode: str) -> None:
    """Generate a Markdown summary table from evaluation results."""
    with open(output_path, "w", encoding="utf-8") as fp:
        fp.write("# AMGoT-VQA Full Pipeline Evaluation Results\n\n")
        fp.write(f"**Policy**: {policy_mode}\n\n")

        fp.write("| Dataset | Metric | Samples | Accuracy | Avg Reward | Avg Latency (s) |\n")
        fp.write("|---------|--------|---------|----------|------------|------------------|\n")

        total_correct = 0
        total_samples = 0

        for r in results:
            fp.write(
                f"| {r['dataset']} | {r['metric_name']} | {r['num_samples']} | "
                f"{r['accuracy']:.4f} | {r['avg_reward']:.3f} | {r['avg_latency_sec']:.2f} |\n"
            )
            total_correct += r["total_score"]
            total_samples += r["num_samples"]

        overall = total_correct / total_samples if total_samples > 0 else 0.0
        fp.write(f"\n**Overall Accuracy**: {overall:.4f} ({total_correct:.1f}/{total_samples})\n")

    logger.info(f"Summary saved to {output_path}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="AMGoT-VQA Full Pipeline Evaluation (Phase 8)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--policy", type=str, default="heuristic", choices=["heuristic", "random", "ppo"])
    parser.add_argument("--checkpoint", type=str, default=None, help="PPO checkpoint path")
    parser.add_argument("--state-dim", type=int, default=STATE_DIM_483)
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples per dataset")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--split", type=str, default="auto", help="Split name or 'auto' (test for scienceqa/math, val for okvqa/vqa_introspect)")
    parser.add_argument("--offset", type=int, default=0, help="Skip first N samples (e.g. to keep eval disjoint from train)")
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSONL traces if present")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/eval")
    parser.add_argument("--mock", action="store_true", help="Use mock backbones (fast, no GPU)")
    parser.add_argument("--vlm", type=str, default="blip2_3b")
    parser.add_argument("--llm", type=str, default="qwen2.5-3b")
    parser.add_argument("--embedder", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--load-in-8bit", action="store_true", help="Enable 8-bit quantization for VLM")
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    trace_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)

    # Resolve device
    if args.device == "auto":
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    mock_mode = args.mock
    logger.info(f"Device: {device}, Mock: {mock_mode}, Policy: {args.policy}")

    # Load backbones once
    vlm = VLMClient(model_name_or_choice=args.vlm, device=device, mock=mock_mode, load_in_8bit=args.load_in_8bit)
    llm = LLMClient(model_name_or_choice=args.llm, device=device, mock=mock_mode)
    embedder = SentenceEmbedder(model_name=args.embedder, device=None if device == "auto" else device, mock=mock_mode)

    # Load PPO policy if requested
    policy_net = None
    if args.policy == "ppo":
        import torch
        if args.checkpoint is None:
            raise ValueError("--checkpoint required when --policy=ppo")
        policy_net = HierarchicalActorCritic(state_dim=args.state_dim)
        policy_net.load_checkpoint(args.checkpoint)
        policy_net.to(torch.device(device))
        policy_net.eval()
        logger.info(f"Loaded PPO checkpoint from {args.checkpoint}")

    # Create env
    env = AMGoTEnv(
        vlm_client=vlm,
        llm_client=llm,
        embedder=embedder,
        use_real_models=not mock_mode,
        state_dim=args.state_dim,
        max_rounds=args.max_rounds,
    )

    # Evaluate each dataset
    all_results = []
    data_dir = args.data_dir or os.environ.get("AMGOT_DATA_DIR")

    for ds_name in args.datasets:
        try:
            ds_split = DEFAULT_EVAL_SPLITS.get(ds_name, "test") if args.split == "auto" else args.split
            fetch_limit = (args.offset + args.max_samples) if args.max_samples is not None else None
            samples = load_benchmark(
                name=ds_name,
                split=ds_split,
                max_samples=fetch_limit,
                data_dir=data_dir,
            )
            if args.offset > 0:
                samples = samples[args.offset:]
            if args.max_samples is not None:
                samples = samples[:args.max_samples]
            if not samples:
                logger.warning(f"No samples loaded for {ds_name} (split={ds_split}, offset={args.offset}), skipping.")
                continue

            result = evaluate_dataset(
                env=env,
                dataset_name=ds_name,
                samples=samples,
                policy_mode=args.policy,
                policy_net=policy_net,
                max_rounds=args.max_rounds,
                seed=args.seed,
                trace_dir=trace_dir,
                resume=args.resume,
            )
            all_results.append(result)

            logger.info(f"  {ds_name}: accuracy={result['accuracy']:.4f}, avg_latency={result['avg_latency_sec']:.2f}s")

        except Exception as e:
            logger.error(f"Failed to evaluate {ds_name}: {e}")
            import traceback
            traceback.print_exc()

    # Save consolidated results
    ds_tag = f"_{args.datasets[0]}" if len(args.datasets) == 1 else ""
    results_json = out_dir / f"eval_results{ds_tag}.json"
    with open(results_json, "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2, default=str)
    logger.info(f"Results saved to {results_json}")

    # Save CSV summary
    import csv
    summary_csv = out_dir / f"eval_summary{ds_tag}.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["dataset", "metric_name", "num_samples", "accuracy", "total_score", "avg_reward", "avg_latency_sec", "total_wall_clock_sec"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)
    logger.info(f"CSV summary saved to {summary_csv}")

    # Generate summary
    summary_md = out_dir / f"eval_summary{ds_tag}.md"
    generate_summary_markdown(all_results, summary_md, args.policy)

    # Print summary
    print("\n" + "=" * 70)
    print("  AMGoT-VQA EVALUATION SUMMARY")
    print("=" * 70)
    for r in all_results:
        print(f"  {r['dataset']:20s} | {r['metric_name']:25s} | Acc: {r['accuracy']:.4f} | N={r['num_samples']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
