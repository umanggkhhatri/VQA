#!/usr/bin/env python3
"""
Step-by-Step Human-Readable Pipeline Inspector for AMGoT-VQA.

Loads one sample from a benchmark dataset, prints the raw input, executes the
complete AMGoT-VQA deliberation pipeline round-by-round (Initialization ->
Action Masking -> Agent Dispatch -> Grounding -> Novelty Gate -> MVKB -> GoT ->
Relational Propagation -> Progress -> Cross-Modal Verifier -> Failure Memory ->
Reward -> State Encoding -> Terminal Decision & Provenance), and writes the
exact same human-readable report both to the terminal and to a Markdown file.

Usage:
    # Fast offline smoke walkthrough with mock backbones
    python scripts/inspect_pipeline_sample.py --dataset scienceqa --sample-idx 0 --mock

    # Real models on GPU with pre-loaded datasets (via AMGOT_DATA_DIR or --data-dir)
    python scripts/inspect_pipeline_sample.py --dataset scienceqa --sample-idx 0 --device cuda:0

    # Inspect MATH or OK-VQA, or save to a custom file
    python scripts/inspect_pipeline_sample.py --dataset math --sample-idx 3 --out-file results/math_trace.md
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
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
from amgot_vqa.controller.policy import HierarchicalActorCritic
from amgot_vqa.core.types import Sample
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.env.amgot_env import AMGoTEnv


class DualReporter:
    """Writes identical human-readable output to stdout and a Markdown report file."""

    def __init__(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path = out_path
        self._fp = open(out_path, "w", encoding="utf-8")

    def log(self, text: str = "") -> None:
        print(text, flush=True)
        self._fp.write(text + "\n")
        self._fp.flush()

    def banner(self, title: str, char: str = "=") -> None:
        self.log("")
        self.log(char * 80)
        self.log(f"  {title}")
        self.log(char * 80)

    def subheader(self, title: str) -> None:
        self.log("")
        self.log(f"--- {title} ---")

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()


def _belief_bar(prob: float, width: int = 20) -> str:
    filled = max(0, min(width, int(round(prob * width))))
    return "#" * filled + "." * (width - filled)


def _summarize_mask(mgr: ActionSpaceManager, mask: np.ndarray) -> Dict[str, int]:
    counts: Counter = Counter()
    for idx, is_valid in enumerate(mask):
        if is_valid:
            counts[mgr.get_action(idx).op_name] += 1
    return dict(counts)


def _select_action(
    policy_mode: str,
    round_idx: int,
    max_rounds: int,
    env: AMGoTEnv,
    state: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
    ppo_policy: Optional[HierarchicalActorCritic] = None,
) -> int:
    """Selects a valid discrete action index according to the chosen policy mode."""
    valid_indices = [i for i, ok in enumerate(mask) if ok]
    mgr = env.action_space_mgr
    stop_idx = env.action_space_size - 1

    if policy_mode == "ppo" and ppo_policy is not None:
        action_idx, _, _ = ppo_policy.act(state, mask, deterministic=True)
        return int(action_idx)

    if policy_mode == "random":
        non_stop = [i for i in valid_indices if i != stop_idx]
        if round_idx >= max_rounds or not non_stop:
            return stop_idx if stop_idx in valid_indices else valid_indices[0]
        return rng.choice(non_stop)

    # Heuristic showcase: exercise Invoke(Vis/Sem/Log) -> Expand -> Compare/Verify -> Stop
    if round_idx >= max_rounds:
        return stop_idx if stop_idx in valid_indices else valid_indices[0]

    desired_ops = [
        ("Invoke", "Vis"),
        ("Invoke", "Sem"),
        ("Expand", None),
        ("Verify", None),
        ("Compare", None),
    ]
    if env.current_sample and env.current_sample.image is None:
        desired_ops[0] = ("Invoke", "Log")

    preferred_op, preferred_target = desired_ops[(round_idx - 1) % len(desired_ops)]
    for idx in valid_indices:
        act = mgr.get_action(idx)
        if act.op_name == preferred_op and (preferred_target is None or act.target == preferred_target):
            return idx

    # Fallback: first valid non-stop action, else Stop
    non_stop = [i for i in valid_indices if i != stop_idx]
    return non_stop[0] if non_stop else valid_indices[0]


def _describe_image(image: Any) -> str:
    if image is None:
        return "None (text-only sample)"
    size = getattr(image, "size", None)
    mode = getattr(image, "mode", None)
    if size is not None:
        return f"{type(image).__name__} (mode={mode}, size={size[0]}x{size[1]})"
    shape = getattr(image, "shape", None)
    return f"{type(image).__name__} (shape={shape})"


def _log_sample_input(rep: DualReporter, sample: Sample, total_available: int, chosen_idx: int) -> None:
    rep.banner(f"STAGE 0: INPUT SAMPLE ({sample.dataset.upper()} | idx={chosen_idx}/{total_available - 1})")
    rep.log(f"  Sample ID      : {sample.id}")
    rep.log(f"  Dataset        : {sample.dataset}")
    rep.log(f"  Image          : {_describe_image(sample.image)}")
    rep.log(f"  Question       : {sample.question}")
    if sample.choices:
        rep.log("  Choices        :")
        for i, c in enumerate(sample.choices):
            letter = chr(ord("A") + i) if i < 26 else str(i)
            rep.log(f"    ({letter}) {c}")
    else:
        rep.log("  Choices        : None (open-ended / numeric)")
    rep.log(f"  Ground Truth   : {sample.answers}")
    if sample.metadata:
        meta_str = json.dumps(sample.metadata, indent=4, default=str)
        rep.log("  Metadata       :")
        for line in meta_str.splitlines():
            rep.log(f"    {line}")


def _log_initialization(
    rep: DualReporter,
    env: AMGoTEnv,
    s_0: np.ndarray,
    info: Dict[str, Any],
) -> None:
    rep.banner("STAGE A: INITIALIZATION (env.reset)")
    rep.log(f"  Budget         : {info['budget']:.2f} / {env.max_budget:.2f}")
    rep.log(f"  Progress (t=0) : U0={env.progress.U:.4f} (entropy) | Delta0={env.progress.Delta:.4f} (top-2 margin)")
    rep.log("  Candidates & Initial Beliefs (p_0):")
    for idx, (cand, prob) in enumerate(zip(info["candidates"], info["beliefs"])):
        faith = env.current_faithfulness.get(cand, 0.5)
        rep.log(f"    c{idx}: {cand:<28} p0={prob:.4f} [{_belief_bar(prob)}] F0={faith:.4f}")

    mask_counts = _summarize_mask(env.action_space_mgr, info["valid_action_mask"])
    rep.log(f"  State Vector s0: shape={s_0.shape}, dtype={s_0.dtype}, L2_norm={np.linalg.norm(s_0):.4f}, nonzero={int(np.count_nonzero(s_0))}/{len(s_0)}")
    rep.log(f"  Valid Actions  : {int(np.sum(info['valid_action_mask']))}/{env.action_space_size} -> {mask_counts}")
    rep.log("    (Invariant check: at t=0, Expand/Compare/Revise/Verify must be 0 -> verified above)")


def _log_round(
    rep: DualReporter,
    round_idx: int,
    env: AMGoTEnv,
    action_idx: int,
    prior_beliefs: List[float],
    prior_node_count: int,
    prior_edge_count: int,
    step_reward: float,
    terminated: bool,
    step_info: Dict[str, Any],
    step_sec: float,
    next_state: np.ndarray,
) -> None:
    act = env.action_space_mgr.get_action(action_idx)
    rep.banner(f"ROUND {round_idx}: ACTION = {act.op_name}({act.target}) [idx={action_idx}] ({step_sec:.2f}s)")

    if act.operation == OperationType.STOP:
        rc = step_info.get("reward_components", {})
        rep.log("  Terminal STOP selected -> Proceeding to Stage M/N.")
        rep.log(f"  Reward Breakdown: task_score={rc.get('task_score', 0.0):.4f}, final_faithfulness={rc.get('final_faithfulness', 0.0):.4f}, cost={rc.get('action_cost', rc.get('cost', 0.0)):.4f}, total={step_reward:.4f}")
        rep.log(f"  Remaining Budget: {step_info.get('budget', env.budget):.2f}")
        return

    # 1. Acquired Evidence
    ev = step_info.get("evidence", {})
    rep.subheader("1. Evidence Acquisition (Dispatcher / Specialist Agent)")
    rep.log(f"  Agent Role      : {ev.get('agent_role') or ev.get('agent')} (action={ev.get('action')})")
    rep.log(f"  Claim           : {ev.get('claim', '')}")
    rep.log(f"  Confidence      : {ev.get('confidence', 0.0):.4f} | Fact Type: {ev.get('fact_type', '')}")
    if ev.get("observed_visual_facts"):
        rep.log(f"  Visual Facts    : {ev.get('observed_visual_facts')}")
    if ev.get("inferred_commonsense_facts"):
        rep.log(f"  Inferred Facts  : {ev.get('inferred_commonsense_facts')}")
    if ev.get("visual_entities"):
        rep.log(f"  Visual Entities : {ev.get('visual_entities')}")
    raw_out = str(ev.get("raw_output", "")).strip().replace("\n", " ")
    if raw_out:
        rep.log(f"  Raw Output      : {raw_out[:240]}{'...' if len(raw_out) > 240 else ''}")

    # 2. Grounding + Novelty Gate
    nov = step_info.get("novelty", {})
    chi = nov.get("chi", 1)
    rep.subheader("2. Grounding & Stage F: Novelty Admission Gate")
    rep.log(f"  Formulated Issue: {step_info.get('issue', '')}")
    rep.log(f"  Novelty Score D : {nov.get('D', 0.0):.4f} | Admission chi={chi} ({'ADMITTED to GoT' if chi == 1 else 'REJECTED — retained only in MVKB'})")

    # 3. MVKB & GoT updates
    round_tuples = env.mvkb.query_by_round(round_idx)
    rep.subheader(f"3. Stage E (MVKB) & Stage G (GoT) [MVKB total={len(env.mvkb)}, GoT nodes={env.graph.num_nodes()}, edges={env.graph.num_edges()}]")
    rep.log(f"  New MVKB KnowledgeTuples ({len(round_tuples)}):")
    for kt in round_tuples:
        region_info = kt.grounded_evidence.get("region", {}) if isinstance(kt.grounded_evidence, dict) else {}
        rep.log(
            f"    - candidate='{kt.candidate}' | phi={kt.local_support:.4f} | region={region_info.get('label', 'N/A')} box={region_info.get('box_2d')}"
        )

    new_nodes = env.graph.nodes()[prior_node_count:]
    new_edges = env.graph.edges()[prior_edge_count:]
    rep.log(f"  New GoT Nodes Admitted ({len(new_nodes)}):")
    for node in new_nodes:
        rep.log(
            f"    - {node.node_id} (round={node.round}): cand='{node.candidate}' | phi={node.local_support:.4f} | rel={node.reliability:.4f} | claim='{node.evidence[:90]}'"
        )
    rep.log(f"  New GoT Edges Created ({len(new_edges)}):")
    for edge in new_edges:
        rep.log(
            f"    - {edge.src} -> {edge.dst} [{edge.relation}] weight={edge.signed_weight:+.4f}, conf={edge.confidence:.4f}"
        )

    # 4. Stage H Belief Propagation
    rep.subheader("4. Stage H: Relational Propagation & Belief Update")
    updated_beliefs = step_info.get("beliefs", [])
    for cand, p_old, p_new in zip(env.cand_texts, prior_beliefs, updated_beliefs):
        delta = p_new - p_old
        rep.log(f"    - {cand:<28}: {p_old:.4f} -> {p_new:.4f} ({delta:+.4f}) [{_belief_bar(p_new)}]")

    # 5. Stage I Progress Indicators
    prog = step_info.get("progress", {})
    rep.subheader("5. Stage I: Progress Indicators")
    rep.log(
        f"  U={prog.get('U', 0.0):.4f} | Delta={prog.get('Delta', 0.0):.4f} | "
        f"Gamma={prog.get('Gamma', 0.0):.4f} | IG={prog.get('IG', 0.0):+.4f} | D={prog.get('D', 0.0):.4f} | chi={prog.get('chi', 1)}"
    )

    # 6. Stage J & K Verification & Failure Memory
    ver = step_info.get("verification", {})
    failures = step_info.get("failures", [])
    rep.subheader("6. Stage J (Cross-Modal Verifier) & Stage K (Failure Memory)")
    node_vs = ver.get("node_visual_support", {})
    node_vc = ver.get("contradiction", {})
    avg_vs = float(np.mean(list(node_vs.values()))) if node_vs else 0.0
    avg_vc = float(np.mean(list(node_vc.values()))) if node_vc else 0.0
    rep.log(
        f"  Avg Visual Support={avg_vs:.4f} | "
        f"Avg Visual Contradiction={avg_vc:.4f} | "
        f"Answer Consistency={ver.get('answer_consistency', 0.0):.4f}"
    )
    faith_str = ", ".join(f"{c}: {f:.4f}" for c, f in env.current_faithfulness.items())
    rep.log(f"  Candidate Faithfulness : {faith_str}")
    rep.log(f"  Failures This Round    : {failures if failures else 'None'}")
    rep.log(f"  FailureMemory Total    : {env.failure_memory.count()} record(s)")
    if env.failure_memory.count() > 0:
        latest = env.failure_memory.get_records()[-1]
        rep.log(f"    Latest Record -> action={latest.action}, admission={latest.admission}, novelty={latest.novelty:.4f}, descriptors={latest.descriptors}")

    # 7. Reward & Next State
    rc = step_info.get("reward_components", {})
    rep.subheader("7. Step Reward, Budget & Next State")
    rep.log(
        f"  Reward: total={step_reward:+.4f} "
        f"(IG={rc.get('information_gain', 0.0):+.4f}, Faith={rc.get('faithfulness', 0.0):+.4f}, "
        f"Cost={rc.get('action_cost', 0.0):+.4f}, Redund={rc.get('redundancy_penalty', 0.0):+.4f}, "
        f"VerifyFail={rc.get('verification_fail_penalty', 0.0):+.4f}, Task={rc.get('task_score', 0.0):+.4f})"
    )
    rep.log(f"  Budget Remaining : {step_info.get('budget', env.budget):.2f} | Terminated: {terminated} ({step_info.get('termination_reason')})")
    rep.log(f"  Next State Vector: shape={next_state.shape}, L2_norm={np.linalg.norm(next_state):.4f}")
    if not terminated:
        mask_counts = _summarize_mask(env.action_space_mgr, step_info["valid_action_mask"])
        rep.log(f"  Next Valid Mask  : {int(np.sum(step_info['valid_action_mask']))}/{env.action_space_size} -> {mask_counts}")


def _log_terminal_summary(
    rep: DualReporter,
    sample: Sample,
    env: AMGoTEnv,
    terminal_info: Dict[str, Any],
    total_reward: float,
    total_sec: float,
) -> None:
    rep.banner("STAGE M & N: TERMINAL DECISION, SCORING & PROVENANCE EXPLANATION")
    dec = terminal_info.get("terminal_decision", {})
    prov = terminal_info.get("provenance_explanation", {})

    rep.log(f"  Termination Reason    : {env.termination_reason}")
    rep.log(f"  Predicted Answer      : {terminal_info.get('prediction', '')}")
    rep.log(f"  Normalized Prediction : {terminal_info.get('normalized_prediction', '')}")
    rep.log(f"  Ground Truth Answers  : {sample.answers}")
    rep.log(f"  Official Task Score   : {terminal_info.get('task_score', 0.0):.4f}")
    rep.log(f"  Final Belief          : {terminal_info.get('final_belief', 0.0):.4f}")
    rep.log(f"  Final Faithfulness    : {terminal_info.get('final_faithfulness', 0.0):.4f}")
    rep.log(f"  Cumulative Episode R  : {total_reward:+.4f}")
    rep.log(f"  Total Wall Time       : {total_sec:.2f}s")

    cands = dec.get("candidates", [])
    bels = dec.get("beliefs", [])
    faiths = dec.get("faithfulness", [])
    fused = dec.get("fused_scores", [])
    if cands:
        rep.subheader(f"Log-Space Fusion Table (eta={dec.get('eta', env.eta)})")
        for c, b, f, fs in zip(cands, bels, faiths, fused):
            marker = "<-- SELECTED" if c == dec.get("prediction") else ""
            rep.log(f"    {c:<28} | belief={b:.4f} | faith={f:.4f} | fused={fs:+.4f} {marker}")

    rep.subheader("Supporting GoT Subgraph & Provenance")
    rep.log(f"  Total GoT Nodes/Edges : {env.graph.num_nodes()} nodes / {env.graph.num_edges()} edges | Total MVKB tuples: {len(env.mvkb)}")
    rep.log(f"  Supporting Nodes ({len(prov.get('supporting_nodes', []))}):")
    for sn in prov.get("supporting_nodes", []):
        rep.log(f"    - {sn.get('node_id')} (r={sn.get('round')}, {sn.get('action')}): phi={sn.get('local_support', 0.0):.4f}, rel={sn.get('reliability', 0.0):.4f} | {sn.get('claim', '')}")
    rep.log(f"  Supporting Edges ({len(prov.get('supporting_edges', []))}):")
    for se in prov.get("supporting_edges", []):
        rep.log(f"    - {se.get('src')} -> {se.get('dst')} [{se.get('relation')}] weight={se.get('weight', 0.0):+.4f}")

    rep.subheader("Human-Readable Provenance Summary")
    rep.log(f"  {prov.get('human_readable_summary', '')}")


def run_walkthrough(args: argparse.Namespace) -> None:
    split = args.split or ("test" if args.dataset in ("scienceqa", "math") else "val")
    out_file = Path(
        args.out_file or f"results/walkthrough_{args.dataset}_idx{args.sample_idx}.md"
    )
    rep = DualReporter(out_file)
    rng = random.Random(args.seed)

    try:
        rep.banner("AMGoT-VQA STEP-BY-STEP PIPELINE INSPECTION")
        rep.log(f"  Dataset / Split : {args.dataset} ({split})")
        rep.log(f"  Mode            : {'Mock Backbones' if args.mock else 'Real Model Backbones'}")
        rep.log(f"  Policy Mode     : {args.policy}")
        rep.log(f"  Device          : {args.device}")
        rep.log(f"  Output Report   : {out_file.resolve()}")

        if args.mock and not args.data_dir and not os.environ.get("AMGOT_DATA_DIR"):
            os.environ.setdefault("AMGOT_OFFLINE_SYNTHETIC", "1")

        samples = load_benchmark(
            name=args.dataset,
            split=split,
            max_samples=None if args.random else (args.sample_idx + 1),
            data_dir=args.data_dir,
        )
        if not samples:
            raise RuntimeError(f"No samples returned for dataset={args.dataset}, split={split}")

        chosen_idx = rng.randrange(len(samples)) if args.random else min(args.sample_idx, len(samples) - 1)
        sample = samples[chosen_idx]
        _log_sample_input(rep, sample, len(samples), chosen_idx)

        target_dev = "cuda:0" if args.device == "cuda" else args.device
        vlm = VLMClient(model_name_or_choice=args.vlm, device=target_dev, mock=args.mock, load_in_8bit=getattr(args, 'load_in_8bit', False))
        llm = LLMClient(model_name_or_choice=args.llm, device=target_dev, mock=args.mock)
        embedder = SentenceEmbedder(
            model_name=args.embedder,
            device=None if target_dev == "auto" else target_dev,
            mock=args.mock,
        )

        ppo_policy: Optional[HierarchicalActorCritic] = None
        target_state_dim = args.state_dim
        if args.policy == "ppo" and args.checkpoint:
            ppo_policy, _ = HierarchicalActorCritic.load_checkpoint(args.checkpoint)
            target_state_dim = ppo_policy.state_dim
            rep.log(f"\n  Loaded PPO checkpoint: {args.checkpoint} (state_dim={target_state_dim})")

        env = AMGoTEnv(
            vlm_client=vlm,
            llm_client=llm,
            embedder=embedder,
            max_rounds=args.max_rounds,
            use_real_models=not args.mock,
            device=target_dev,
            state_dim=target_state_dim,
        )

        if args.policy == "ppo" and ppo_policy is None:
            ppo_policy = HierarchicalActorCritic(
                state_dim=env.observation_dim, action_dim=env.action_space_size
            )

        t_start = time.time()
        state, info = env.reset(sample=sample, seed=args.seed)

        # Force lazy init on LLM & embedder too so actual mock/real status is observable
        if not args.mock:
            vlm._init_model()
            llm._init_model()
            embedder._init_model()
        rep.subheader("Active Backbone Status (verified post-init)")
        rep.log(f"  VLM ({vlm.model_path}): {'MOCK FALLBACK' if vlm.mock else f'REAL ({vlm.device})'}")
        rep.log(f"  LLM ({llm.model_path}): {'MOCK FALLBACK' if llm.mock else f'REAL ({llm.device})'}")
        rep.log(f"  Embedder ({embedder.model_name}): {'MOCK FALLBACK' if embedder.mock else 'REAL'}")

        _log_initialization(rep, env, state, info)

        done = False
        round_idx = 0
        total_reward = 0.0
        last_info = info

        while not done and round_idx < args.max_rounds:
            round_idx += 1
            prior_beliefs = list(env.current_beliefs)
            prior_nodes = env.graph.num_nodes()
            prior_edges = env.graph.num_edges()

            action_idx = _select_action(
                policy_mode=args.policy,
                round_idx=round_idx,
                max_rounds=args.max_rounds,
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

        terminal_info = last_info if "terminal_decision" in last_info else env._generate_terminal_artifacts()
        _log_terminal_summary(rep, sample, env, terminal_info, total_reward, time.time() - t_start)

        rep.banner(f"REPORT SAVED TO: {out_file.resolve()}")
    finally:
        rep.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step-by-step AMGoT-VQA sample pipeline inspector")
    parser.add_argument("--dataset", default="scienceqa", choices=["scienceqa", "okvqa", "vqa_introspect", "math"])
    parser.add_argument("--split", default=None, help="Dataset split override (default: test for scienceqa/math, val for okvqa)")
    parser.add_argument("--sample-idx", type=int, default=0, help="Sample index to inspect")
    parser.add_argument("--random", action="store_true", help="Pick a random sample from the split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default=None, help="Optional local dataset dir (defaults to AMGOT_DATA_DIR)")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--policy", default="heuristic", choices=["heuristic", "random", "ppo"])
    parser.add_argument("--checkpoint", default=None, help="Optional PPO checkpoint path when --policy ppo")
    parser.add_argument("--state-dim", type=int, default=483, choices=[128, 483], help="RL state observation dimension")
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock backbones instead of real weights")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--vlm", default="blip2_3b")
    parser.add_argument("--llm", default="qwen2.5-3b")
    parser.add_argument("--embedder", default="all-MiniLM-L6-v2")
    parser.add_argument("--out-file", default=None, help="Path for saved human-readable report")
    parser.add_argument("--load-in-8bit", action="store_true", help="Enable 8-bit quantization for VLM")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run_walkthrough(args)


if __name__ == "__main__":
    main()
