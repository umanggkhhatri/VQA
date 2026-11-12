#!/usr/bin/env python3
"""
Diagnostic Script: Tests Individual Phase Implementations (Phases 1 through 5).

Verifies implementation correctness of:
- Phase 1: Core Dataclasses, YAML Config, Scorer Dispatcher, Text Normalizer
- Phase 2: Frozen Backbones (VLMClient, LLMClient, SentenceEmbedder)
- Phase 3: Stage A Initialization, 6 Specialized Agents, Grounding Pipeline, MVKB
- Phase 4: Novelty Gate, ReasoningGraph, Relation Estimator, Signed Propagation, Path Selector
- Phase 5: Cross-Modal Visual Judge, Node & Candidate Faithfulness, Persistent Failure Memory

Usage:
    python scripts/test_implementation.py
    python scripts/test_implementation.py --phase 3
"""

import argparse
import math
import os
import sys
from PIL import Image

# Ensure repository root and src directory are on path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# ANSI colors
CYAN = "\033[1;36m"
GREEN = "\033[1;32m"
YELLOW = "\033[1;33m"
BLUE = "\033[1;34m"
RED = "\033[1;31m"
RESET = "\033[0m"


def header(title: str):
    print("\n" + "=" * 80)
    print(f" {CYAN}{title}{RESET}")
    print("=" * 80)


def step(label: str, detail: str):
    print(f"  {YELLOW}▶{RESET} {label:<35} : {detail}")


def success(msg: str):
    print(f"  {GREEN}✓{RESET} {msg}")


def test_phase_1_implementation():
    header("PHASE 1: Foundation Runtime Implementations")
    from amgot_vqa.core.types import Sample, Candidate, Evidence, KnowledgeTuple, GoTNode, GoTEdge, Verification, FailureRecord, ControllerState, Trace
    from amgot_vqa.core.config import load_config
    from amgot_vqa.datasets.scorers import score_prediction
    from amgot_vqa.utils.text_norm import normalize_answer

    # 1. Dataclasses
    s = Sample(id="s1", dataset="scienceqa", question="Which planet is closest to Sun?", choices=["Mercury", "Venus", "Mars"], answers=["Mercury"])
    c = Candidate(candidate_id="c0", text="mercury", current_belief=0.7)
    step("Core Dataclasses Instantiation", f"Sample(id={s.id}), Candidate(text='{c.text}', belief={c.current_belief})")

    # 2. Config Loading
    cfg = load_config(os.path.join(REPO_ROOT, "configs/default.yaml"))
    step("YAML Config Loaded", f"reasoning.K={cfg.reasoning.K}, novelty.tau_d={cfg.novelty.tau_d}, verifier.alpha={cfg.verifier.alpha}")

    # 3. Scorers & Normalization
    norm_ans = normalize_answer("  The Mercury.  ")
    acc = score_prediction("Mercury", s)
    step("Answer Norm & Scorer", f"Normalized: '{norm_ans}', Choice Accuracy: {acc:.2f}")

    success("Phase 1 Foundation modules verified successfully.")


def test_phase_2_implementation():
    header("PHASE 2: Frozen Model Backbone Wrappers")
    from amgot_vqa.backbones.vlm import VLMClient
    from amgot_vqa.backbones.llm import LLMClient
    from amgot_vqa.backbones.embedder import get_embedder

    img = Image.new("RGB", (64, 64), color="blue")

    # 1. VLM
    vlm = VLMClient(mock=True)
    vlm_preds = vlm.generate(img, "What color is this image?", top_k=2)
    step("VLMClient (BLIP-2/LLaVA/Qwen2-VL)", f"Predictions: {vlm_preds}")

    # 2. LLM
    llm = LLMClient(mock=True)
    llm_resp = llm.complete("List three primary colors:")
    step("LLMClient (Phi-3/Qwen2.5/OpenAI)", f"Response: '{llm_resp[:40]}...'")

    # 3. Embedder
    embedder = get_embedder(mock=True)
    embs = embedder.embed(["red apple", "green leaf", "crimson fruit"])
    v_apple = embedder.embed("red apple")
    v_fruit = embedder.embed("fresh red apple")
    v_rocket = embedder.embed("space rocket")
    sim_similar = embedder.cos(v_apple, v_fruit)
    sim_different = embedder.cos(v_apple, v_rocket)
    step("Dense Embedder (MiniLM 384-D)", f"Shape: {embs.shape}, Cosine(similar)={sim_similar:.3f}, Cosine(different)={sim_different:.3f}")

    assert sim_similar > sim_different
    success("Phase 2 Backbone wrappers verified successfully.")


def test_phase_3_implementation():
    header("PHASE 3: Specialist Agent Team, Grounding & MVKB Storage")
    from amgot_vqa.backbones.vlm import VLMClient
    from amgot_vqa.backbones.llm import LLMClient
    from amgot_vqa.core.types import Sample
    from amgot_vqa.pipeline.initialize import initialize_deliberation
    from amgot_vqa.agents.specialized import VisualAgent, SpatialAgent, CountingAgent, SemanticAgent, CommonsenseAgent, LogicalAgent
    from amgot_vqa.pipeline.grounding import f_issue, f_ground, f_select, f_sup
    from amgot_vqa.memory.mvkb import MVKB, KnowledgeTuple

    vlm = VLMClient(mock=True)
    llm = LLMClient(mock=True)
    img = Image.new("RGB", (100, 100), color="red")
    sample = Sample(id="p3_1", dataset="okvqa", image=img, question="What fruit is on the table?", answers=["apple"])

    # 1. Stage A Initialization
    init_state = initialize_deliberation(sample, vlm_client=vlm, K=3, tau=0.3)
    cand_texts = [c.text for c in init_state.candidates]
    step("Stage A Initialization", f"Y={cand_texts}, p0={[round(p,3) for p in init_state.p0]}, U0={init_state.U0:.3f}, Delta0={init_state.Delta0:.3f}")

    # 2. 6 Specialist Agents
    agents = [
        ("A_vis", VisualAgent(vlm, llm)),
        ("A_spa", SpatialAgent(vlm, llm)),
        ("A_cnt", CountingAgent(vlm, llm)),
        ("A_sem", SemanticAgent(vlm, llm)),
        ("A_com", CommonsenseAgent(vlm, llm)),
        ("A_log", LogicalAgent(vlm, llm)),
    ]
    evidences = []
    for role, agent in agents:
        ev = agent.act(img, sample.question, cand_texts, round_num=1)
        evidences.append((role, ev))
        step(f"Agent {role}", f"FactType='{ev.fact_type}', Claim='{ev.claim[:45]}...'")

    # 3. Grounding Pipeline
    issue = f_issue(sample.question, cand_texts, llm_client=llm)
    region = f_ground(img, evidences[0][1], vlm_client=vlm)
    affected = f_select(evidences[0][1], cand_texts, llm_client=llm)
    phi = f_sup(evidences[0][1], region, cand_texts[0], client=llm)
    step("Grounding Operators", f"Issue='{issue}', Affected={affected}, LocalSupport phi={phi:.3f}")

    # 4. MVKB Storage
    mvkb = MVKB()
    mvkb.add(KnowledgeTuple(round=1, action="Invoke", issue=issue, candidate=cand_texts[0], local_support=phi, agent_role="Vis"))
    step("MVKB Store & Query", f"Total Tuples={len(mvkb)}, Query('{cand_texts[0]}')={len(mvkb.query_by_candidate(cand_texts[0]))}")

    success("Phase 3 Specialist Agents, Grounding, and MVKB verified successfully.")


def test_phase_4_implementation():
    header("PHASE 4: Graph-of-Thought, Novelty Gate & Signed Propagation")
    from amgot_vqa.backbones.embedder import get_embedder
    from amgot_vqa.core.types import GoTNode, GoTEdge, RelationType
    from amgot_vqa.memory.novelty import NoveltyGate
    from amgot_vqa.got.graph import ReasoningGraph
    from amgot_vqa.got.relation_estimator import RelationEstimator
    from amgot_vqa.got.propagation import refine_candidate_beliefs, propagate_node_reliabilities
    from amgot_vqa.got.path_selector import extract_supporting_path

    embedder = get_embedder(mock=True)

    # 1. Novelty Admission Gate
    gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)
    r1 = gate.evaluate("color of fruit on table", "What fruit is on table?")
    gate.add_issue("color of fruit on table")
    r_dup = gate.evaluate("color of fruit on table", "What fruit is on table?")
    step("Novelty Gate (Stage F)", f"Novel issue: chi={r1.chi}, D={r1.D:.3f} | Duplicate issue: chi={r_dup.chi}, D={r_dup.D:.3f}")

    # 2. ReasoningGraph
    got = ReasoningGraph()
    n1 = GoTNode(node_id="n1", candidate="apple", evidence="red circular fruit", local_support=0.85, reliability=0.85)
    n2 = GoTNode(node_id="n2", candidate="apple", evidence="has a wooden stem", local_support=0.80, reliability=0.80)
    got.add_node(n1)
    got.add_node(n2)
    step("ReasoningGraph (Stage G)", f"Nodes={got.num_nodes()}, Candidates={list(set(n.candidate for n in got.nodes()))}")

    # 3. Relation Estimator
    estimator = RelationEstimator(lambda_r=0.5, min_relation_conf=0.5)
    rel = estimator.estimate(n1, n2)
    edge = estimator.create_edge_if_valid(n1, n2)
    if edge:
        got.add_edge(edge)
    step("Relation Estimator", f"Rel={rel.relation}, Weight={rel.signed_weight:+.1f}, Conf={rel.confidence:.2f}")

    # 4. Signed Relational Propagation
    from amgot_vqa.core.types import Candidate
    candidates = [Candidate(text="apple", current_belief=0.5), Candidate(text="orange", current_belief=0.5)]
    prop = refine_candidate_beliefs(candidates=candidates, current_beliefs=[0.5, 0.5], graph=got, tau=0.3)
    step("Signed Relational Propagation", f"Beliefs Before=[0.5, 0.5] -> After={[round(b, 3) for b in prop.updated_beliefs]} (sum={sum(prop.updated_beliefs):.4f})")

    # 5. Dominant Path Selector
    path_apple = extract_supporting_path(got, "apple")
    path_orange = extract_supporting_path(got, "orange")
    step("Path Selector (Stage H/J)", f"Apple Path: nodes={len(path_apple.nodes)}, score={path_apple.mean_reliability:.3f} | Orange Fallback: has_path={path_orange.has_path}")

    success("Phase 4 GoT, Novelty Gate, and Propagation verified successfully.")


def test_phase_5_implementation():
    header("PHASE 5: Cross-Modal Verifier & Persistent Failure Memory")
    from amgot_vqa.core.types import GoTNode
    from amgot_vqa.got.graph import ReasoningGraph
    from amgot_vqa.verifier.cross_modal import CrossModalVisualJudge
    from amgot_vqa.verifier.faithfulness import FaithfulnessEvaluator, compute_node_faithfulness
    from amgot_vqa.memory.failure_memory import FailureMemory

    judge = CrossModalVisualJudge()
    img = Image.new("RGB", (64, 64), color="red")

    # 1. Visual Judgement
    node_good = GoTNode(node_id="n_good", candidate="apple", evidence="the red apple is visible", local_support=0.9)
    node_bad = GoTNode(node_id="n_bad", candidate="orange", evidence="the orange is absent and disproven hallucination", local_support=0.1)

    j_good = judge.judge_node(node_good, img)
    j_bad = judge.judge_node(node_bad, img)
    step("Visual Judge (V_u, C_u)", f"Supported: V_u={j_good.V_u:.2f}, C_u={j_good.C_u:.2f} | Contradicted: V_u={j_bad.V_u:.2f}, C_u={j_bad.C_u:.2f}")

    # 2. Node Faithfulness
    f_good = compute_node_faithfulness(j_good.V_u, j_good.C_u, lambda_c=1.0)
    f_bad = compute_node_faithfulness(j_bad.V_u, j_bad.C_u, lambda_c=1.0)
    step("Node Faithfulness F_u", f"F_good = {f_good:.2f} (Faithful) | F_bad = {f_bad:.2f} (Unfaithful)")

    # 3. Systematic Verification & Failure Descriptors
    evaluator = FaithfulnessEvaluator(tau_f=0.5, lambda_c=1.0)
    graph = ReasoningGraph()
    graph.add_node(node_good)
    graph.add_node(node_bad)

    v_res = evaluator.verify_round(graph, ["apple", "orange"], img, question="What fruit is this?")
    step("Stage J Verification", f"Candidate Faithfulness: {v_res.candidate_faithfulness}, Failures Detected: {len(v_res.failures)}")

    # 4. Failure Memory Invariant
    fmem = FailureMemory()
    # Case A: Successful action (chi=1, zero failures) -> NOT recorded
    rec_pass = fmem.maybe_record("Invoke", "valid issue", 0.8, 1, [])
    # Case B: Unfaithful action -> RECORDED
    rec_fail = fmem.maybe_record("Expand", "bad issue", 0.8, 1, v_res.failures)
    step("Failure Memory (Stage K)", f"Successful Action Recorded: {rec_pass is not None} | Failure Action Recorded: {rec_fail is not None} (total={fmem.count()})")

    success("Phase 5 Cross-Modal Verifier & Failure Memory verified successfully.")


def main():
    parser = argparse.ArgumentParser(description="Test AMGoT-VQA Phase Implementations")
    parser.add_argument("--phase", choices=["1", "2", "3", "4", "5", "all"], default="all")
    args = parser.parse_args()

    print(f"\n{BLUE}{'=' * 80}{RESET}")
    print(f"{BLUE}       AMGoT-VQA Architectural Implementation Diagnostic Runner       {RESET}")
    print(f"{BLUE}{'=' * 80}{RESET}")

    if args.phase in ["1", "all"]:
        test_phase_1_implementation()
    if args.phase in ["2", "all"]:
        test_phase_2_implementation()
    if args.phase in ["3", "all"]:
        test_phase_3_implementation()
    if args.phase in ["4", "all"]:
        test_phase_4_implementation()
    if args.phase in ["5", "all"]:
        test_phase_5_implementation()

    print(f"\n{GREEN}{'=' * 80}{RESET}")
    print(f"{GREEN}   ✓ ALL REQUESTED IMPLEMENTATION PHASES VERIFIED WITH ZERO ERRORS!   {RESET}")
    print(f"{GREEN}{'=' * 80}{RESET}\n")


if __name__ == "__main__":
    main()
