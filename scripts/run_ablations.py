#!/usr/bin/env python3
"""
Automated Ablation Study Runner for AMGoT-VQA (Phase 8).

Implements all 10 required ablations from README Section 14 by modifying
environment/policy configuration and re-running evaluation.

Usage:
    # Run all ablations on real models
    python scripts/run_ablations.py --device cuda:0 --max-samples 20

    # Run specific ablation(s)
    python scripts/run_ablations.py --device cuda:0 --ablations 1 2 3

    # Mock mode
    python scripts/run_ablations.py --mock --max-samples 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from copy import deepcopy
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
from amgot_vqa.pipeline.terminal import make_terminal_decision

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AMGoT-VQA.Ablations")

DATASETS = ["scienceqa", "okvqa", "vqa_introspect", "math"]
DEFAULT_EVAL_SPLITS = {
    "scienceqa": "test",
    "okvqa": "val",
    "vqa_introspect": "val",
    "math": "test",
}

# ---------------------------------------------------------------------------
# Ablation definitions (README Section 14)
# ---------------------------------------------------------------------------
ABLATION_REGISTRY = {
    1: {"name": "backbone_only", "desc": "Backbone Only (no AMGoT reasoning)"},
    2: {"name": "fixed_agents", "desc": "Fixed Agent Routing (round-robin, no RL)"},
    3: {"name": "heuristic_routing", "desc": "Heuristic Routing (rule-based, no learned policy)"},
    4: {"name": "linear_chain", "desc": "Linear Chain (no GoT graph structure)"},
    5: {"name": "no_typed_relations", "desc": "No Typed Relations (all edges generic SUP)"},
    6: {"name": "no_novelty_gate", "desc": "No Novelty Gate (admit all evidence)"},
    7: {"name": "no_verifier", "desc": "No Cross-Modal Verifier"},
    8: {"name": "verifier_no_feedback", "desc": "Verifier Without State Feedback"},
    9: {"name": "no_failure_memory", "desc": "No Persistent Failure Memory"},
    10: {"name": "fixed_rounds", "desc": "Fixed Rounds (no learned Stop)"},
}


def run_backbone_only(
    vlm: VLMClient,
    llm: LLMClient,
    samples: List[Sample],
    dataset_name: str,
) -> List[Dict[str, Any]]:
    """Ablation 1: Direct VLM/LLM answer without AMGoT reasoning loop."""
    results = []
    for sample in samples:
        t0 = time.time()
        prompt = f"Question: {sample.question}\n"
        if sample.choices:
            for i, c in enumerate(sample.choices):
                prompt += f"({chr(65+i)}) {c}\n"
            prompt += "Answer with the correct option:"

        try:
            if sample.image is not None:
                preds = vlm.generate(image=sample.image, prompt=prompt, num_return=1)
                pred = preds[0][0] if preds else ""
            else:
                pred = llm.complete(prompt=prompt, max_tokens=100)
        except Exception:
            pred = ""

        task_score = score_prediction(pred, sample) if sample.answers else 0.0
        results.append({
            "sample_id": sample.id,
            "prediction": pred,
            "task_score": float(task_score),
            "runtime": time.time() - t0,
            "rounds": 0,
        })
    return results


def run_amgot_ablation(
    env: AMGoTEnv,
    samples: List[Sample],
    ablation_id: int,
    max_rounds: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Run AMGoT pipeline with specific components disabled for ablations 2-10."""
    results = []
    rng = random.Random(seed)

    for idx, sample in enumerate(samples):
        t0 = time.time()
        try:
            state, info = env.reset(sample=sample, seed=seed + idx)

            # Apply ablation-specific modifications
            if ablation_id == 6:
                # No novelty gate: force chi=1 always (bypass novelty check)
                env.tau_d = 1.0  # impossibly high threshold = always novel
            if ablation_id == 9:
                # No failure memory: clear after each step
                env.failure_memory.clear()

            done = False
            total_reward = 0.0
            round_count = 0

            for r in range(1, max_rounds + 1):
                mask = info.get("valid_action_mask")

                if ablation_id == 2:
                    # Fixed agents: round-robin through Invoke agents only
                    action_idx = _pick_fixed_agent(env, mask, r)
                elif ablation_id == 3:
                    # Heuristic: Invoke x2 -> Expand -> Verify -> Stop
                    action_idx = _pick_heuristic(env, mask, r, max_rounds, rng)
                elif ablation_id == 10:
                    # Fixed rounds: mask out Stop action (force all T_max rounds)
                    if r < max_rounds:
                        modified_mask = mask.copy()
                        for i in range(len(modified_mask)):
                            a = env.action_space_mgr.get_action(i)
                            if a.operation == OperationType.STOP:
                                modified_mask[i] = False
                        if any(modified_mask):
                            mask = modified_mask
                    action_idx = _pick_heuristic(env, mask, r, max_rounds, rng)
                else:
                    # Ablations 4,5,7,8: use heuristic policy (the modification
                    # is in the env configuration, not action selection)
                    action_idx = _pick_heuristic(env, mask, r, max_rounds, rng)

                next_state, reward, terminated, truncated, step_info = env.step(action_idx)
                done = bool(terminated or truncated)
                total_reward += float(reward)
                round_count = r
                state = next_state
                info = step_info

                if ablation_id == 9:
                    env.failure_memory.clear()

                if done:
                    break

            # Get final prediction
            rc = step_info.get("reward_components", {})
            task_score = float(step_info.get("task_score", rc.get("task_score", 0.0)))
            prediction = step_info.get("normalized_prediction", step_info.get("prediction", ""))

            results.append({
                "sample_id": sample.id,
                "prediction": prediction,
                "task_score": task_score,
                "runtime": time.time() - t0,
                "rounds": round_count,
                "total_reward": total_reward,
                "termination_reason": step_info.get("termination_reason", "unknown"),
            })

        except Exception as e:
            logger.error(f"  Ablation {ablation_id} sample {idx}: {e}")
            results.append({
                "sample_id": sample.id,
                "prediction": "",
                "task_score": 0.0,
                "runtime": time.time() - t0,
                "rounds": 0,
                "error": str(e),
            })

    return results


def _pick_fixed_agent(env: AMGoTEnv, mask: np.ndarray, round_idx: int) -> int:
    """Round-robin agent invocation (ablation 2)."""
    agent_targets = ["visual", "spatial", "counting", "semantic", "commonsense", "logical"]
    target_name = agent_targets[(round_idx - 1) % len(agent_targets)]
    mgr = env.action_space_mgr

    for idx in range(len(mask)):
        if mask[idx]:
            a = mgr.get_action(idx)
            if a.operation == OperationType.INVOKE and target_name in str(a.target).lower():
                return idx

    # Fallback: any valid invoke, then any valid action
    for idx in range(len(mask)):
        if mask[idx]:
            a = mgr.get_action(idx)
            if a.operation == OperationType.INVOKE:
                return idx
    valid = [i for i, m in enumerate(mask) if m]
    return valid[0] if valid else 0


def _pick_heuristic(
    env: AMGoTEnv,
    mask: np.ndarray,
    round_idx: int,
    max_rounds: int,
    rng: random.Random,
) -> int:
    """Standard heuristic policy for ablation baselines."""
    mgr = env.action_space_mgr

    if round_idx <= 2:
        preferred = [OperationType.INVOKE]
    elif round_idx <= 3:
        preferred = [OperationType.EXPAND, OperationType.COMPARE]
    elif round_idx < max_rounds:
        preferred = [OperationType.VERIFY, OperationType.REVISE]
    else:
        preferred = [OperationType.STOP]

    for op in preferred:
        candidates = [i for i in range(len(mask)) if mask[i] and mgr.get_action(i).operation == op]
        if candidates:
            return rng.choice(candidates)

    valid = [i for i, m in enumerate(mask) if m]
    return rng.choice(valid) if valid else 0


def configure_ablation_env(env: AMGoTEnv, ablation_id: int) -> AMGoTEnv:
    """Apply ablation-specific configuration modifications to the env."""
    if ablation_id == 4:
        # Linear chain: disable GoT graph structure (no relational propagation)
        # Set graph weight to 0 so it doesn't influence beliefs
        if hasattr(env, 'graph'):
            env._disable_got_propagation = True
    elif ablation_id == 5:
        # No typed relations: all edges become generic SUP with weight +1.0
        env._force_all_sup = True
    elif ablation_id == 6:
        # No novelty gate: set threshold impossibly high
        env.tau_d = 1.0
    elif ablation_id == 7:
        # No verifier: skip cross-modal verification
        env._skip_verification = True
    elif ablation_id == 8:
        # Verifier with no feedback: run verifier but don't include in state
        env._verifier_no_feedback = True
    elif ablation_id == 9:
        # No failure memory: will be cleared each step in the loop
        pass
    return env


def run_single_ablation(
    ablation_id: int,
    vlm: VLMClient,
    llm: LLMClient,
    embedder: SentenceEmbedder,
    all_samples: Dict[str, List[Sample]],
    max_rounds: int,
    seed: int,
    state_dim: int,
    mock_mode: bool,
) -> Dict[str, Any]:
    """Run one ablation across all datasets."""
    abl_info = ABLATION_REGISTRY[ablation_id]
    logger.info(f"\n{'='*60}")
    logger.info(f"Ablation {ablation_id}: {abl_info['desc']}")
    logger.info(f"{'='*60}")

    dataset_results = {}

    for ds_name, samples in all_samples.items():
        if ablation_id == 1:
            per_sample = run_backbone_only(vlm, llm, samples, ds_name)
        else:
            env = AMGoTEnv(
                vlm_client=vlm,
                llm_client=llm,
                embedder=embedder,
                use_real_models=not mock_mode,
                state_dim=state_dim,
                max_rounds=max_rounds,
            )
            env = configure_ablation_env(env, ablation_id)
            per_sample = run_amgot_ablation(env, samples, ablation_id, max_rounds, seed)

        scores = [r["task_score"] for r in per_sample]
        accuracy = float(np.mean(scores)) if scores else 0.0
        avg_latency = float(np.mean([r["runtime"] for r in per_sample])) if per_sample else 0.0

        dataset_results[ds_name] = {
            "accuracy": accuracy,
            "num_samples": len(samples),
            "avg_latency": avg_latency,
            "per_sample": per_sample,
        }
        logger.info(f"  {ds_name}: accuracy={accuracy:.4f} ({len(samples)} samples)")

    return {
        "ablation_id": ablation_id,
        "name": abl_info["name"],
        "description": abl_info["desc"],
        "datasets": dataset_results,
    }


def generate_ablation_table(results: List[Dict], output_path: Path) -> None:
    """Generate comparison table as Markdown and CSV."""
    # Markdown
    md_path = output_path / "ablation_table.md"
    csv_path = output_path / "ablation_results.csv"

    ds_names = DATASETS
    header = "| # | Ablation | " + " | ".join(ds_names) + " | Avg |\n"
    sep = "|---|---------|" + "|".join(["------"] * len(ds_names)) + "|------|\n"

    with open(md_path, "w") as fp:
        fp.write("# AMGoT-VQA Ablation Study Results\n\n")
        fp.write(header)
        fp.write(sep)

        for r in results:
            accs = []
            for ds in ds_names:
                acc = r["datasets"].get(ds, {}).get("accuracy", 0.0)
                accs.append(acc)
            avg = float(np.mean(accs)) if accs else 0.0
            acc_strs = [f"{a:.4f}" for a in accs]
            fp.write(f"| {r['ablation_id']} | {r['description']} | " +
                     " | ".join(acc_strs) + f" | {avg:.4f} |\n")

    # CSV
    with open(csv_path, "w") as fp:
        fp.write("ablation_id,name,description," + ",".join(ds_names) + ",average\n")
        for r in results:
            accs = [r["datasets"].get(ds, {}).get("accuracy", 0.0) for ds in ds_names]
            avg = float(np.mean(accs))
            fp.write(f"{r['ablation_id']},{r['name']},{r['description']}," +
                     ",".join(f"{a:.4f}" for a in accs) + f",{avg:.4f}\n")

    logger.info(f"Ablation table saved to {md_path} and {csv_path}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="AMGoT-VQA Ablation Studies (Phase 8)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ablations", nargs="+", type=int, default=list(range(1, 11)),
                        help="Which ablations to run (1-10)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--split", type=str, default="auto", help="Split name or 'auto' (test for scienceqa/math, val for okvqa/vqa_introspect)")
    parser.add_argument("--offset", type=int, default=0, help="Skip first N samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/ablations")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--vlm", type=str, default="blip2_3b")
    parser.add_argument("--llm", type=str, default="qwen2.5-3b")
    parser.add_argument("--embedder", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--state-dim", type=int, default=STATE_DIM_483)
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    mock_mode = args.mock
    logger.info(f"Device: {device}, Mock: {mock_mode}")

    # Load backbones once
    vlm = VLMClient(model_name_or_choice=args.vlm, device=device, mock=mock_mode)
    llm = LLMClient(model_name_or_choice=args.llm, device=device, mock=mock_mode)
    embedder = SentenceEmbedder(model_name=args.embedder,
                                 device=None if device == "auto" else device,
                                 mock=mock_mode)

    # Load all datasets once
    data_dir = args.data_dir or os.environ.get("AMGOT_DATA_DIR")
    all_samples: Dict[str, List[Sample]] = {}
    for ds_name in args.datasets:
        try:
            ds_split = DEFAULT_EVAL_SPLITS.get(ds_name, "test") if args.split == "auto" else args.split
            fetch_limit = (args.offset + args.max_samples) if args.max_samples is not None else None
            samples = load_benchmark(
                name=ds_name, split=ds_split, max_samples=fetch_limit, data_dir=data_dir
            )
            if args.offset > 0:
                samples = samples[args.offset:]
            if args.max_samples is not None:
                samples = samples[:args.max_samples]
            if samples:
                all_samples[ds_name] = samples
                logger.info(f"Loaded {len(samples)} samples from {ds_name} (split={ds_split}, offset={args.offset})")
        except Exception as e:
            logger.error(f"Failed to load {ds_name}: {e}")

    # Run ablations
    all_results = []
    for abl_id in sorted(args.ablations):
        if abl_id not in ABLATION_REGISTRY:
            logger.warning(f"Unknown ablation {abl_id}, skipping")
            continue

        result = run_single_ablation(
            ablation_id=abl_id,
            vlm=vlm, llm=llm, embedder=embedder,
            all_samples=all_samples,
            max_rounds=args.max_rounds,
            seed=args.seed,
            state_dim=args.state_dim,
            mock_mode=mock_mode,
        )
        all_results.append(result)

        # Save per-ablation results
        abl_path = out_dir / f"ablation_{abl_id}_{result['name']}.json"
        with open(abl_path, "w") as fp:
            json.dump(result, fp, indent=2, default=str)

    # Generate comparison table
    generate_ablation_table(all_results, out_dir)

    # Save all results
    with open(out_dir / "all_ablation_results.json", "w") as fp:
        json.dump(all_results, fp, indent=2, default=str)

    logger.info(f"\nAll ablation results saved to {out_dir}")


if __name__ == "__main__":
    main()
