#!/usr/bin/env python3
"""
Batch walkthrough: loads real models ONCE, then runs inspect_pipeline_sample's
walkthrough logic for 7 samples from each of the 4 benchmark datasets.

Outputs per-sample Markdown reports to results/walkthroughs/ and a summary
to stdout / the SLURM log.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

_REPO = Path(__file__).resolve().parent.parent
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from amgot_vqa.backbones.embedder import SentenceEmbedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.controller.policy import HierarchicalActorCritic
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.env.amgot_env import AMGoTEnv

# reuse the reporting helpers from the single-sample inspector
from scripts.inspect_pipeline_sample import (
    DualReporter,
    _log_initialization,
    _log_round,
    _log_sample_input,
    _log_terminal_summary,
    _select_action,
)

LOG = logging.getLogger("batch_walkthrough")


def _run_one_sample(
    env: AMGoTEnv,
    sample,
    dataset_name: str,
    sample_idx: int,
    total_in_split: int,
    out_dir: Path,
    max_rounds: int = 5,
    seed: int = 42,
    policy_mode: str = "heuristic",
    ppo_policy: Optional[HierarchicalActorCritic] = None,
) -> dict:
    """Run a full walkthrough on one sample, return summary dict."""
    import random

    out_file = out_dir / f"{dataset_name}_idx{sample_idx}.md"
    rep = DualReporter(out_file)
    rng = random.Random(seed + sample_idx)
    result = {
        "dataset": dataset_name,
        "idx": sample_idx,
        "sample_id": getattr(sample, "id", f"{dataset_name}_{sample_idx}"),
        "policy": policy_mode,
        "status": "FAIL",
        "task_score": 0.0,
        "prediction": "",
        "ground_truth": "",
        "rounds": 0,
        "wall_time": 0.0,
        "report_file": str(out_file),
        "error": None,
    }
    try:
        rep.banner(f"AMGoT-VQA WALKTHROUGH: {dataset_name.upper()} idx={sample_idx} (policy={policy_mode})")
        _log_sample_input(rep, sample, total_in_split, sample_idx)

        t0 = time.time()
        state, info = env.reset(sample=sample, seed=seed + sample_idx)

        rep.subheader("Active Backbone Status")
        rep.log(f"  VLM : REAL ({env.vlm.device})")
        rep.log(f"  LLM : REAL ({env.llm.device})")
        rep.log(f"  Embedder : REAL")

        _log_initialization(rep, env, state, info)

        done = False
        round_idx = 0
        total_reward = 0.0
        last_info = info

        while not done and round_idx < max_rounds:
            round_idx += 1
            prior_beliefs = list(env.current_beliefs)
            prior_nodes = env.graph.num_nodes()
            prior_edges = env.graph.num_edges()

            action_idx = _select_action(
                policy_mode=policy_mode,
                round_idx=round_idx,
                max_rounds=max_rounds,
                env=env,
                state=state,
                mask=info["valid_action_mask"],
                rng=rng,
                ppo_policy=ppo_policy,
            )

            t_step = time.time()
            next_state, reward, terminated, truncated, step_info = env.step(action_idx)
            step_sec = time.time() - t_step

            done = terminated or truncated
            total_reward += float(reward)

            _log_round(
                rep=rep,
                round_idx=round_idx,
                env=env,
                action_idx=action_idx,
                prior_beliefs=prior_beliefs,
                prior_node_count=prior_nodes,
                prior_edge_count=prior_edges,
                step_reward=reward,
                terminated=done,
                step_info=step_info,
                step_sec=step_sec,
                next_state=next_state,
            )
            state = next_state
            info = step_info
            last_info = step_info

        terminal_info = (
            last_info
            if "terminal_decision" in last_info
            else env._generate_terminal_artifacts()
        )
        _log_terminal_summary(rep, sample, env, terminal_info, total_reward, time.time() - t0)

        result["status"] = "PASS"
        result["task_score"] = terminal_info.get("task_score", 0.0)
        result["prediction"] = terminal_info.get("prediction", "")
        result["ground_truth"] = str(sample.answers)
        result["rounds"] = round_idx
        result["wall_time"] = time.time() - t0

        rep.banner(f"RESULT: PASS | score={result['task_score']:.4f} | {result['wall_time']:.1f}s")

    except Exception as e:
        result["error"] = str(e)
        result["wall_time"] = time.time() - t0 if "t0" in dir() else 0.0
        rep.banner(f"RESULT: FAIL | error={e}")
        LOG.exception(f"Error on {dataset_name} idx={sample_idx}")
    finally:
        rep.close()

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vlm", default="blip2_3b")
    parser.add_argument("--llm", default="qwen2.5-3b")
    parser.add_argument("--embedder", default="all-MiniLM-L6-v2")
    parser.add_argument("--policy", default="heuristic", choices=["heuristic", "random", "ppo"])
    parser.add_argument("--checkpoint", default=None, help="Single PPO checkpoint fallback")
    parser.add_argument("--checkpoints-dir", default=None, help="Root dir containing <dataset>/checkpoint_best.pt")
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--samples-per-dataset", type=int, default=7)
    parser.add_argument("--offset", type=int, default=0, help="Starting sample offset (for disjoint single-split datasets)")
    parser.add_argument("--stride", type=int, default=1, help="Stride between selected examples to sample diverse difficulties")
    parser.add_argument("--state-dim", type=int, default=483)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="results/walkthroughs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load models ONCE ─────────────────────────────────────────
    print("=" * 70)
    print("  LOADING REAL MODELS (once for all samples)")
    print("=" * 70)
    t_load = time.time()

    vlm = VLMClient(model_name_or_choice=args.vlm, device=args.device, mock=False, load_in_8bit=getattr(args, 'load_in_8bit', False))
    llm = LLMClient(model_name_or_choice=args.llm, device=args.device, mock=False)
    embedder = SentenceEmbedder(model_name=args.embedder, device=args.device, mock=False)

    # Force eager init so we measure load time and confirm real weights
    vlm._init_model()
    llm._init_model()
    embedder._init_model()
    load_sec = time.time() - t_load
    print(f"  Models loaded in {load_sec:.1f}s")
    print(f"  VLM: {vlm.model_path} | mock={vlm.mock}")
    print(f"  LLM: {llm.model_path} | mock={llm.mock}")
    print(f"  Embedder: {embedder.model_name} | mock={embedder.mock}")
    print()

    # ── Create env ONCE ──────────────────────────────────────────
    env = AMGoTEnv(
        vlm_client=vlm,
        llm_client=llm,
        embedder=embedder,
        max_rounds=args.max_rounds,
        use_real_models=True,
        device=args.device,
        state_dim=args.state_dim,
    )

    # ── Load datasets and iterate ────────────────────────────────
    datasets = ["scienceqa", "okvqa", "vqa_introspect", "math"]
    all_results = []
    n = args.samples_per_dataset

    for ds in datasets:
        split = "test" if ds in ("scienceqa", "math") else "val"
        ds_offset = 0 if ds == "scienceqa" else args.offset
        needed = ds_offset + (n - 1) * max(1, args.stride) + 1
        print(f"\n{'#' * 70}")
        print(f"  DATASET: {ds} (split={split}) — {n} samples (offset={ds_offset}, stride={args.stride})")
        print(f"{'#' * 70}")

        ppo_policy: Optional[HierarchicalActorCritic] = None
        if args.policy == "ppo":
            ckpt_path = None
            if args.checkpoints_dir:
                cand_best = Path(args.checkpoints_dir) / ds / "checkpoint_best.pt"
                cand_final = Path(args.checkpoints_dir) / ds / "checkpoint_final.pt"
                ckpt_path = cand_best if cand_best.is_file() else (cand_final if cand_final.is_file() else None)
            if ckpt_path is None and args.checkpoint and Path(args.checkpoint).is_file():
                ckpt_path = Path(args.checkpoint)
            if ckpt_path is not None:
                import torch
                ppo_policy = HierarchicalActorCritic(
                    state_dim=env.observation_dim, action_dim=env.action_space_size
                )
                ppo_policy.load_checkpoint(str(ckpt_path))
                ppo_policy.to(torch.device(args.device))
                ppo_policy.eval()
                print(f"  Loaded PPO checkpoint for {ds}: {ckpt_path}")
            else:
                print(f"  WARNING: No PPO checkpoint found for {ds}; falling back to heuristic.")

        ds_out = out_dir / ds
        ds_out.mkdir(parents=True, exist_ok=True)

        try:
            samples = load_benchmark(name=ds, split=split, max_samples=needed)
        except Exception as e:
            print(f"  SKIPPED: Could not load {ds}/{split}: {e}")
            continue
        if not samples:
            print(f"  WARNING: No samples loaded for {ds}/{split}, skipping.")
            continue

        indices = [ds_offset + k * max(1, args.stride) for k in range(n)]
        indices = [i for i in indices if i < len(samples)]
        effective_policy = "ppo" if (args.policy == "ppo" and ppo_policy is not None) else ("heuristic" if args.policy == "ppo" else args.policy)
        for idx in indices:
            print(f"\n  [{ds}] Sample idx={idx} ...")
            r = _run_one_sample(
                env=env,
                sample=samples[idx],
                dataset_name=ds,
                sample_idx=idx,
                total_in_split=len(samples),
                out_dir=ds_out,
                max_rounds=args.max_rounds,
                seed=args.seed,
                policy_mode=effective_policy,
                ppo_policy=ppo_policy,
            )
            all_results.append(r)
            print(
                f"  -> {r['status']} | score={r['task_score']:.4f} | "
                f"pred='{r['prediction'][:50]}' | gt='{r['ground_truth'][:50]}' | "
                f"{r['rounds']}rnd | {r['wall_time']:.1f}s"
            )

    # ── Final summary ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  BATCH WALKTHROUGH SUMMARY")
    print("=" * 70)
    total = len(all_results)
    passed = sum(1 for r in all_results if r["status"] == "PASS")
    failed = total - passed
    correct = sum(1 for r in all_results if r["task_score"] > 0.5)
    total_time = sum(r["wall_time"] for r in all_results)

    print(f"  Total samples  : {total}")
    print(f"  Passed (no err): {passed}")
    print(f"  Failed (errors): {failed}")
    print(f"  Correct (>0.5) : {correct}/{total}")
    print(f"  Total wall time: {total_time:.1f}s (models loaded in {load_sec:.1f}s)")
    print()

    for ds in datasets:
        ds_results = [r for r in all_results if r["dataset"] == ds]
        if not ds_results:
            continue
        ds_pass = sum(1 for r in ds_results if r["status"] == "PASS")
        ds_correct = sum(1 for r in ds_results if r["task_score"] > 0.5)
        avg_score = sum(r["task_score"] for r in ds_results) / len(ds_results)
        avg_time = sum(r["wall_time"] for r in ds_results) / len(ds_results)
        print(
            f"  {ds:<18} | {ds_pass}/{len(ds_results)} pass | "
            f"{ds_correct}/{len(ds_results)} correct | "
            f"avg_score={avg_score:.4f} | avg_time={avg_time:.1f}s"
        )

    if failed > 0:
        print("\n  FAILURES:")
        for r in all_results:
            if r["status"] == "FAIL":
                print(f"    {r['dataset']} idx={r['idx']}: {r['error']}")

    summary_csv = out_dir / "walkthrough_summary.csv"
    if all_results:
        with open(summary_csv, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n  Summary CSV: {summary_csv.resolve()}")
    print("\n  Per-sample reports: " + str(out_dir.resolve()) + "/*/*.md")
    print("=" * 70)


if __name__ == "__main__":
    main()
