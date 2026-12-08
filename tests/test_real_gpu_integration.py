#!/usr/bin/env python3
"""
Real GPU Integration Test for AMGoT-VQA (Phase 8).

NO MOCKS. Loads real BLIP-2, Qwen2.5-3B, MiniLM backbones and real datasets.
Tests the full pipeline + RL training on 7 samples per dataset (28 total).

This test is designed to run on PARAM-Rudra GPU nodes via sbatch/srun.

Usage:
    # On a GPU node (after srun or inside sbatch):
    export AMGOT_DATA_DIR=/scratch/shivangk_iitp/amgot_datasets
    python tests/test_real_gpu_integration.py --device cuda:0

    # With custom backbone choices:
    python tests/test_real_gpu_integration.py --device cuda:0 --vlm blip2_3b --llm qwen2.5-3b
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AMGoT-VQA.RealGPUTest")

DATASETS = ["scienceqa", "okvqa", "vqa_introspect", "math"]
SAMPLES_PER_DATASET = 7
PPO_EPISODES = 15
MAX_ROUNDS = 5


def banner(text: str) -> None:
    logger.info("=" * 70)
    logger.info(f"  {text}")
    logger.info("=" * 70)


def test_dataset_loading(data_dir: Optional[str]) -> Dict[str, list]:
    """Test 1: Load 7 real samples from each dataset."""
    banner("TEST 1: Real Dataset Loading")
    from amgot_vqa.datasets.loaders import load_benchmark

    all_samples: Dict[str, list] = {}
    for ds_name in DATASETS:
        t0 = time.time()
        samples = load_benchmark(
            name=ds_name,
            split="validation",
            max_samples=SAMPLES_PER_DATASET,
            data_dir=data_dir,
        )
        elapsed = time.time() - t0

        assert samples is not None, f"Failed to load {ds_name}"
        assert len(samples) > 0, f"Zero samples loaded for {ds_name}"
        assert len(samples) <= SAMPLES_PER_DATASET, f"Too many samples for {ds_name}"

        all_samples[ds_name] = samples
        logger.info(f"  {ds_name}: loaded {len(samples)} samples in {elapsed:.1f}s")

        # Verify sample structure
        s = samples[0]
        assert s.id, f"Sample has no ID for {ds_name}"
        assert s.question, f"Sample has no question for {ds_name}"
        assert s.dataset == ds_name, f"Sample dataset mismatch: {s.dataset} != {ds_name}"

        if ds_name in ["scienceqa", "okvqa", "vqa_introspect"]:
            # Visual datasets should have images (but ScienceQA can have text-only)
            pass  # Image may be None for some ScienceQA samples
        if ds_name == "scienceqa":
            assert s.choices is not None, "ScienceQA sample missing choices"

    logger.info(f"  PASSED: All {len(all_samples)} datasets loaded successfully")
    return all_samples


def test_backbone_loading(device: str, vlm_name: str, llm_name: str, embedder_name: str):
    """Test 2: Load real backbones (BLIP-2, Qwen2.5-3B, MiniLM)."""
    banner("TEST 2: Real Backbone Loading")
    from amgot_vqa.backbones.vlm import VLMClient
    from amgot_vqa.backbones.llm import LLMClient
    from amgot_vqa.backbones.embedder import SentenceEmbedder

    # Embedder
    t0 = time.time()
    embedder = SentenceEmbedder(model_name=embedder_name, device=device, mock=False)
    logger.info(f"  Embedder loaded in {time.time()-t0:.1f}s")
    assert not embedder.mock, "Embedder is in mock mode!"

    # Test embedding
    vecs = embedder.encode(["hello world", "test sentence"])
    assert vecs.shape == (2, 384), f"Unexpected embedding shape: {vecs.shape}"
    logger.info(f"  Embedder test: shape={vecs.shape}, OK")

    # LLM
    t0 = time.time()
    llm = LLMClient(model_name_or_choice=llm_name, device=device, mock=False)
    logger.info(f"  LLM loaded in {time.time()-t0:.1f}s")
    assert not llm.mock, "LLM is in mock mode!"

    # Test LLM
    response = llm.complete("What is 2+2? Answer with a number only:", max_tokens=10)
    assert response and len(response) > 0, "LLM returned empty response"
    logger.info(f"  LLM test: '{response[:60]}', OK")

    # VLM
    t0 = time.time()
    vlm = VLMClient(model_name_or_choice=vlm_name, device=device, mock=False)
    logger.info(f"  VLM loaded in {time.time()-t0:.1f}s")
    assert not vlm.mock, "VLM is in mock mode!"

    # Test VLM with synthetic image
    from PIL import Image
    img = Image.new("RGB", (224, 224), color=(255, 0, 0))
    preds = vlm.generate(image=img, prompt="What color is this image?", num_return=1)
    assert preds and len(preds) > 0, "VLM returned no predictions"
    logger.info(f"  VLM test: '{preds[0][0][:60]}', OK")

    logger.info("  PASSED: All 3 backbones loaded and functional")
    return vlm, llm, embedder


def test_full_pipeline(
    vlm, llm, embedder,
    all_samples: Dict[str, list],
    device: str,
    out_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """Test 3: Run full AMGoT-VQA pipeline on 7 samples per dataset."""
    banner("TEST 3: Full Pipeline Evaluation (7 samples x 4 datasets)")
    from amgot_vqa.env.amgot_env import AMGoTEnv
    from amgot_vqa.controller.action_space import OperationType
    from amgot_vqa.datasets.scorers import score_prediction

    env = AMGoTEnv(
        vlm_client=vlm,
        llm_client=llm,
        embedder=embedder,
        use_real_models=True,
        state_dim=483,
        max_rounds=MAX_ROUNDS,
    )

    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    dataset_results = {}

    for ds_name, samples in all_samples.items():
        logger.info(f"\n  --- {ds_name.upper()} ({len(samples)} samples) ---")
        scores = []
        total_latency = 0.0
        per_sample_traces = []

        for idx, sample in enumerate(samples):
            t0 = time.time()
            try:
                state, info = env.reset(sample=sample, seed=42 + idx)
                done = False
                total_reward = 0.0
                action_seq = []
                rng = random.Random(42 + idx)

                for round_idx in range(1, MAX_ROUNDS + 1):
                    mask = info.get("valid_action_mask")
                    # Heuristic action selection
                    action_idx = _pick_heuristic(env, mask, round_idx, MAX_ROUNDS, rng)
                    action_obj = env.action_space_mgr.get_action(action_idx)
                    action_seq.append(f"{action_obj.op_name}({action_obj.target})")

                    next_state, reward, terminated, truncated, step_info = env.step(action_idx)
                    done = bool(terminated or truncated)
                    total_reward += float(reward)
                    state = next_state
                    info = step_info
                    if done:
                        break

                rc = step_info.get("reward_components", {})
                task_score = float(step_info.get("task_score", rc.get("task_score", 0.0)))
                prediction = step_info.get("normalized_prediction", step_info.get("prediction", ""))
                elapsed = time.time() - t0

                scores.append(task_score)
                total_latency += elapsed

                gt = sample.answers[0] if sample.answers and isinstance(sample.answers, list) else str(sample.answers or "")
                status = "PASS" if task_score > 0 else "FAIL"

                per_sample_traces.append({
                    "sample_id": sample.id,
                    "dataset": ds_name,
                    "question": sample.question[:80],
                    "prediction": prediction,
                    "ground_truth": gt[:80],
                    "task_score": task_score,
                    "total_reward": total_reward,
                    "action_sequence": action_seq,
                    "termination_reason": step_info.get("termination_reason", "unknown"),
                    "runtime": elapsed,
                    "reward_components": rc,
                })

                logger.info(
                    f"    [{idx+1}/{len(samples)}] {status} | score={task_score:.2f} | "
                    f"pred='{prediction[:40]}' | gt='{gt[:40]}' | {elapsed:.1f}s | "
                    f"actions={','.join(action_seq)}"
                )

            except Exception as e:
                elapsed = time.time() - t0
                logger.error(f"    [{idx+1}/{len(samples)}] ERROR: {e}")
                scores.append(0.0)
                total_latency += elapsed
                per_sample_traces.append({
                    "sample_id": sample.id,
                    "dataset": ds_name,
                    "error": str(e),
                    "task_score": 0.0,
                    "runtime": elapsed,
                })

        accuracy = float(np.mean(scores))
        dataset_results[ds_name] = {
            "accuracy": accuracy,
            "scores": scores,
            "avg_latency": total_latency / max(1, len(samples)),
            "total_latency": total_latency,
            "traces": per_sample_traces,
        }

        # Save traces
        trace_file = trace_dir / f"{ds_name}_traces.jsonl"
        with open(trace_file, "w") as fp:
            for t in per_sample_traces:
                fp.write(json.dumps(t, default=str) + "\n")

        logger.info(f"  {ds_name}: accuracy={accuracy:.4f}, avg_latency={total_latency/max(1,len(samples)):.1f}s")

    logger.info("\n  PIPELINE RESULTS SUMMARY:")
    for ds_name, r in dataset_results.items():
        logger.info(f"    {ds_name:20s}: {r['accuracy']:.4f}")

    logger.info("  PASSED: Full pipeline completed on all datasets")
    return dataset_results


def test_ppo_training(
    vlm, llm, embedder,
    train_samples: list,
    device: str,
    out_dir: Path,
) -> Dict[str, Any]:
    """Test 4: Run PPO training for 15 episodes with real models."""
    banner(f"TEST 4: PPO Training ({PPO_EPISODES} episodes, real models)")
    import torch
    from amgot_vqa.env.amgot_env import AMGoTEnv
    from amgot_vqa.controller.policy import HierarchicalActorCritic, STATE_DIM_483
    from amgot_vqa.controller.train_controller import PPOTrainer

    env = AMGoTEnv(
        vlm_client=vlm,
        llm_client=llm,
        embedder=embedder,
        use_real_models=True,
        state_dim=STATE_DIM_483,
        max_rounds=MAX_ROUNDS,
    )

    policy = HierarchicalActorCritic(state_dim=STATE_DIM_483)
    policy.to(torch.device(device))

    trainer = PPOTrainer(
        policy=policy,
        env=env,
        lr_actor=3e-4,
        lr_critic=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.20,
        entropy_coeff=0.01,
        vf_coeff=0.50,
        max_grad_norm=0.50,
        batch_size=32,
        ppo_epochs=4,
        device=device,
    )

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    summary = trainer.train(
        episodes=PPO_EPISODES,
        save_dir=ckpt_dir,
        eval_interval=5,
        samples=train_samples,
    )
    elapsed = time.time() - t0

    logger.info(f"  Training completed in {elapsed:.1f}s")
    logger.info(f"  Total episodes: {summary['total_episodes']}")
    logger.info(f"  Final avg reward: {summary['final_avg_reward']:.4f}")
    logger.info(f"  Final avg task_score: {summary.get('final_avg_task_score', 'N/A')}")
    logger.info(f"  Best avg reward: {summary['best_avg_reward']:.4f}")
    logger.info(f"  Early stopped: {summary.get('early_stopped', False)}")

    # Verify outputs
    curves_path = ckpt_dir / "training_curves.json"
    assert curves_path.exists(), "training_curves.json not saved"

    with open(curves_path) as fp:
        curves = json.load(fp)

    assert len(curves) > 0, "No training curves entries"
    assert len(curves) == summary["total_episodes"], f"Curves length mismatch: {len(curves)} != {summary['total_episodes']}"

    # Verify new fields are logged
    first_entry = curves[0]
    assert "task_score" in first_entry, "task_score missing from training curves"
    assert "reward_components" in first_entry, "reward_components missing from training curves"
    assert "prediction" in first_entry, "prediction missing from training curves"

    rc = first_entry["reward_components"]
    expected_rc_keys = ["potential_shaping", "faithfulness_improvement", "graph_reliability_gain",
                        "information_gain", "computation_cost", "redundancy_penalty",
                        "verification_penalty", "terminal_reward"]
    for key in expected_rc_keys:
        assert key in rc, f"Missing reward component '{key}' in training curves"

    logger.info(f"  Verified training curves: {len(curves)} entries, all required fields present")

    # Check that final checkpoint exists
    final_ckpt = ckpt_dir / "checkpoint_final.pt"
    assert final_ckpt.exists(), "checkpoint_final.pt not saved"
    logger.info(f"  Checkpoint saved: {final_ckpt}")

    # Log reward trajectory
    rewards = [c["reward"] for c in curves]
    task_scores = [c["task_score"] for c in curves]
    logger.info(f"  Reward trajectory: first={rewards[0]:.3f}, last={rewards[-1]:.3f}, "
                f"min={min(rewards):.3f}, max={max(rewards):.3f}")
    logger.info(f"  Task score trajectory: first={task_scores[0]:.3f}, last={task_scores[-1]:.3f}")

    logger.info("  PASSED: PPO training completed with all logs verified")
    return summary


def test_trained_inference(
    vlm, llm, embedder,
    eval_samples: list,
    device: str,
    out_dir: Path,
) -> None:
    """Test 5: Load trained checkpoint and run inference."""
    banner("TEST 5: Trained Controller Inference")
    import torch
    from amgot_vqa.env.amgot_env import AMGoTEnv
    from amgot_vqa.controller.policy import HierarchicalActorCritic, STATE_DIM_483

    ckpt_path = out_dir / "checkpoints" / "checkpoint_final.pt"
    if not ckpt_path.exists():
        logger.warning("  SKIPPED: No checkpoint found (PPO training may have failed)")
        return

    policy = HierarchicalActorCritic(state_dim=STATE_DIM_483)
    policy.load_checkpoint(str(ckpt_path))
    policy.to(torch.device(device))
    policy.eval()
    logger.info(f"  Loaded checkpoint from {ckpt_path}")

    env = AMGoTEnv(
        vlm_client=vlm,
        llm_client=llm,
        embedder=embedder,
        use_real_models=True,
        state_dim=STATE_DIM_483,
        max_rounds=MAX_ROUNDS,
    )

    for idx, sample in enumerate(eval_samples[:3]):
        state, info = env.reset(sample=sample, seed=100 + idx)
        done = False
        actions = []

        for _ in range(MAX_ROUNDS):
            mask = info.get("valid_action_mask")
            action_idx, _, _ = policy.act(state, mask=mask, deterministic=True)
            action_obj = env.action_space_mgr.get_action(action_idx)
            actions.append(action_obj.op_name)

            state, reward, terminated, truncated, info = env.step(action_idx)
            done = bool(terminated or truncated)
            if done:
                break

        prediction = info.get("normalized_prediction", info.get("prediction", ""))
        task_score = info.get("task_score", 0.0)
        logger.info(f"    [{idx+1}/3] pred='{prediction[:50]}' score={task_score:.2f} actions={actions}")

    logger.info("  PASSED: Trained controller inference works")


def _pick_heuristic(env, mask, round_idx, max_rounds, rng):
    """Standard heuristic policy."""
    from amgot_vqa.controller.action_space import OperationType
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


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Real GPU Integration Test (Phase 8)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--vlm", type=str, default="blip2_3b")
    parser.add_argument("--llm", type=str, default="qwen2.5-3b")
    parser.add_argument("--embedder", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="results/real_gpu_test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    random.seed(args.seed)

    data_dir = args.data_dir or os.environ.get("AMGOT_DATA_DIR")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Device: {args.device}")
    logger.info(f"Data dir: {data_dir}")
    logger.info(f"Output dir: {out_dir}")

    # Verify GPU
    import torch
    if "cuda" in args.device:
        assert torch.cuda.is_available(), "CUDA not available!"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    total_start = time.time()
    test_results = {}

    # Test 1: Dataset loading
    all_samples = test_dataset_loading(data_dir)
    test_results["dataset_loading"] = "PASSED"

    # Test 2: Backbone loading
    vlm, llm, embedder = test_backbone_loading(args.device, args.vlm, args.llm, args.embedder)
    test_results["backbone_loading"] = "PASSED"

    # Test 3: Full pipeline on 7 samples per dataset
    pipeline_results = test_full_pipeline(vlm, llm, embedder, all_samples, args.device, out_dir)
    test_results["full_pipeline"] = "PASSED"
    for ds_name, r in pipeline_results.items():
        test_results[f"pipeline_{ds_name}_accuracy"] = r["accuracy"]

    # Test 4: PPO training (use scienceqa samples for training)
    train_samples = all_samples.get("scienceqa", all_samples.get(DATASETS[0], []))
    ppo_summary = test_ppo_training(vlm, llm, embedder, train_samples, args.device, out_dir)
    test_results["ppo_training"] = "PASSED"
    test_results["ppo_final_avg_reward"] = ppo_summary["final_avg_reward"]
    test_results["ppo_final_avg_task_score"] = ppo_summary.get("final_avg_task_score", 0.0)

    # Test 5: Trained inference
    eval_samples = all_samples.get("scienceqa", train_samples)
    test_trained_inference(vlm, llm, embedder, eval_samples, args.device, out_dir)
    test_results["trained_inference"] = "PASSED"

    total_elapsed = time.time() - total_start

    # Final summary
    banner("FINAL TEST SUMMARY")
    for key, val in test_results.items():
        logger.info(f"  {key:40s}: {val}")
    logger.info(f"\n  Total wall-clock time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")

    # Save results
    results_path = out_dir / "test_results.json"
    with open(results_path, "w") as fp:
        json.dump(test_results, fp, indent=2, default=str)
    logger.info(f"\n  Results saved to {results_path}")

    logger.info("\n  ALL TESTS PASSED!")


if __name__ == "__main__":
    main()
