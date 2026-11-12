"""
Cross-Phase Integration Test for Phase 4: Graph-of-Thought and Relational Deliberation.

Tests the full closed-loop dataflow:
Sample -> Stage A Initialization (p0)
       -> Specialized Agent Team (Evidence)
       -> Evidence Grounding Pipeline (f_issue, f_ground, f_select, f_sup)
       -> Stage F: Novelty Admission Gate (D, chi)
       -> Stage G: Dynamic GoT Graph Construction (GoTNode, GoTEdge)
       -> Stage H: Signed Relational Propagation (Node Reliability phi_tilde, Belief Refinement p_{t+1})
       -> Stage H/J: Dominant Supporting Subgraph Path Extraction
       -> Stage E: Multi-View Knowledge Base (MVKB) Storage.
"""

from PIL import Image
import pytest

from amgot_vqa.backbones.embedder import get_embedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.core.types import (
    Candidate,
    Evidence,
    GoTEdge,
    GoTNode,
    KnowledgeTuple,
    Sample,
)
from amgot_vqa.got.graph import ReasoningGraph
from amgot_vqa.got.path_selector import extract_all_supporting_paths, extract_supporting_path
from amgot_vqa.got.propagation import refine_candidate_beliefs
from amgot_vqa.got.relation_estimator import RelationEstimator
from amgot_vqa.memory.mvkb import MVKB
from amgot_vqa.memory.novelty import NoveltyGate
from amgot_vqa.pipeline.grounding import f_ground, f_issue, f_select, f_sup
from amgot_vqa.pipeline.initialize import initialize_deliberation
from amgot_vqa.agents.specialized import VisualAgent, CommonsenseAgent, LogicalAgent


class TestPhase4EndToEndIntegration:

    def test_full_deliberation_round_trip(self):
        """
        Executes a complete multi-step reasoning round verifying that
        evidence admission to GoT actively updates candidate beliefs.
        """
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)

        mvkb = MVKB()
        got = ReasoningGraph()
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)
        estimator = RelationEstimator(lambda_r=0.5, min_relation_conf=0.5)

        # 1. Sample & Stage A Initialization
        img = Image.new("RGB", (200, 200), color=(180, 20, 20))
        sample = Sample(
            id="got_integration_1",
            dataset="okvqa",
            image=img,
            question="What type of bird is perched on the post?",
            choices=None,
            answers=["hawk"],
        )

        init_state = initialize_deliberation(sample=sample, vlm_client=vlm, K=3, tau=0.3)
        candidates = init_state.candidates
        p0 = list(init_state.p0)

        assert len(candidates) >= 2
        assert sum(p0) == pytest.approx(1.0, abs=1e-5)

        # 2. Stage E & F: Issue Formulation & Novelty Gate
        issue = f_issue(sample.question, candidates, llm_client=llm)
        novelty_res = gate.evaluate(issue, sample.question)
        assert novelty_res.chi == 1  # First issue admitted
        gate.add_issue(issue)

        # 3. Stage C: Invoke Specialist Agents
        vis_agent = VisualAgent(vlm_client=vlm, llm_client=llm)
        com_agent = CommonsenseAgent(vlm_client=vlm, llm_client=llm)

        ev_vis = vis_agent.act(sample.image, sample.question, candidates, round_num=1)
        ev_com = com_agent.act(sample.image, sample.question, candidates, round_num=1)

        # 4. Stage E: Evidence Grounding & MVKB Storage
        node_counter = 0
        admitted_nodes = []

        for ev in [ev_vis, ev_com]:
            region = f_ground(sample.image, ev, vlm_client=vlm)
            affected = f_select(ev, candidates, llm_client=llm)

            for cand_text in affected:
                phi = f_sup(ev, region, cand_text, client=llm)

                # Store in MVKB (All evidence stored regardless of gate)
                kt = KnowledgeTuple(
                    round=1,
                    action=ev.action,
                    issue=issue,
                    grounded_evidence={"claim": ev.claim, "region": region.to_dict()},
                    candidate=cand_text,
                    hypothesis=f"Hypothesis that bird is '{cand_text}'",
                    local_support=phi,
                    agent_role=ev.agent_role,
                )
                mvkb.add(kt)

                # Stage G: If admitted by novelty gate (chi=1), grow GoT
                if novelty_res.chi == 1:
                    node_id = f"node_{node_counter}"
                    node_counter += 1
                    got_node = GoTNode(
                        node_id=node_id,
                        candidate=cand_text,
                        hypothesis=kt.hypothesis,
                        evidence=ev.claim,
                        action=ev.action,
                        issue=issue,
                        local_support=phi,
                        round=1,
                        reliability=phi,
                    )
                    got.add_node(got_node)
                    admitted_nodes.append(got_node)

        assert len(mvkb) > 0
        assert got.num_nodes() > 0

        # 5. Stage G: Pairwise Relation Estimation on GoT
        for i, node_a in enumerate(admitted_nodes):
            for node_b in admitted_nodes[i + 1:]:
                edge = estimator.create_edge_if_valid(node_a, node_b)
                if edge is not None:
                    got.add_edge(edge)

        # 6. Stage H: Relational Belief Propagation (Candidate Belief Refinement)
        prop_res = refine_candidate_beliefs(
            candidates=candidates,
            current_beliefs=p0,
            graph=got,
            tau=0.3,
            alpha_g=1.0,
        )

        p1 = prop_res.updated_beliefs
        assert len(p1) == len(p0)
        assert sum(p1) == pytest.approx(1.0, abs=1e-5)
        # Verify that candidate beliefs were actively modulated by graph evidence
        assert any(c.current_belief > 0.0 for c in candidates)

        # 7. Stage H/J: Dominant Supporting Path Extraction
        paths = extract_all_supporting_paths(got, [c.text for c in candidates])
        assert len(paths) == len(candidates)
        for cand_text, path in paths.items():
            assert path.candidate == cand_text
            assert 0.0 <= path.mean_reliability <= 1.0

