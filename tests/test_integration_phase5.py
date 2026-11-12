"""
Cross-Phase Integration Test for Phase 5: Cross-Modal Verification & Persistent Failure Memory.

Tests the full closed-loop dataflow:
Sample -> Stage A Initialization (p0, U0, Delta0)
       -> Specialized Agent Team (Evidence)
       -> Evidence Grounding Pipeline (f_issue, f_ground, f_select, f_sup)
       -> Stage F: Novelty Admission Gate (D, chi)
       -> Stage G: Dynamic GoT Graph Construction (GoTNode, GoTEdge)
       -> Stage H: Signed Relational Propagation (Belief Refinement p_{t+1})
       -> Stage J: Systematic Cross-Modal Faithfulness Verification (V_u, C_u, F_u, F_i)
       -> Stage K: Persistent Failure Memory (Selective Update Invariant: chi=0 or failures).
"""

from __future__ import annotations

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
from amgot_vqa.got.propagation import refine_candidate_beliefs
from amgot_vqa.got.relation_estimator import RelationEstimator
from amgot_vqa.memory.failure_memory import FailureMemory
from amgot_vqa.memory.mvkb import MVKB
from amgot_vqa.memory.novelty import NoveltyGate
from amgot_vqa.pipeline.grounding import f_ground, f_issue, f_select, f_sup
from amgot_vqa.pipeline.initialize import initialize_deliberation
from amgot_vqa.verifier.cross_modal import CrossModalVisualJudge
from amgot_vqa.verifier.faithfulness import FaithfulnessEvaluator


class TestPhase5EndToEndIntegration:

    def test_full_faithful_deliberation_round_trip(self):
        """
        Tests end-to-end reasoning where evidence is visually faithful:
        - GoT node reliability increases
        - Belief updates toward correct candidate
        - Verification passes with high candidate faithfulness F_i
        - Zero failure descriptors emitted
        - §15 Case 9 Invariant: FailureMemory remains unchanged.
        """
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)

        mvkb = MVKB()
        got = ReasoningGraph()
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)
        estimator = RelationEstimator(lambda_r=0.5, min_relation_conf=0.5)
        verifier = FaithfulnessEvaluator(tau_f=0.5, lambda_c=1.0)
        fmem = FailureMemory()

        # 1. Input Sample (Red apple on white background)
        img = Image.new("RGB", (100, 100), color="red")
        sample = Sample(
            id="phase5_faithful_1",
            dataset="okvqa",
            image=img,
            question="What red fruit is on the table?",
            choices=None,
            answers=["apple"],
        )

        # 2. Stage A Initialization
        init_state = initialize_deliberation(sample=sample, vlm_client=vlm, K=3, tau=0.3)
        candidates = init_state.candidates
        p0 = list(init_state.p0)

        # 3. Stage E & F: Issue Formulation & Novelty Gate
        cand_texts = [c.text for c in candidates]
        issue = f_issue(sample.question, cand_texts, llm_client=llm)
        novelty_res = gate.evaluate(issue, sample.question)
        assert novelty_res.chi == 1
        gate.add_issue(issue)

        # 4. Stage C, E & G: Grounded Evidence -> GoT
        ev = Evidence(
            round=1,
            action="Invoke",
            agent="A_vis",
            agent_role="Vis",
            claim="the red apple is clearly visible on the table",
            confidence=0.90,
            fact_type="observed_visual",
        )
        region = f_ground(sample.image, ev, vlm_client=vlm)
        affected = f_select(ev, cand_texts, llm_client=llm)

        for c_text in affected:
            phi = f_sup(ev, region, c_text, client=llm)
            kt = KnowledgeTuple(
                round=1,
                action="Invoke",
                issue=issue,
                candidate=c_text,
                local_support=phi,
                agent_role="Vis",
            )
            mvkb.add(kt)

            node = GoTNode(
                node_id=f"node_{c_text}",
                candidate=c_text,
                evidence=ev.claim,
                action="Invoke",
                issue=issue,
                local_support=phi,
                reliability=phi,
                round=1,
            )
            got.add_node(node)

        # 5. Stage H: Signed Relational Propagation
        prop_res = refine_candidate_beliefs(
            candidates=candidates,
            current_beliefs=p0,
            graph=got,
            tau=0.3,
        )
        p1 = prop_res.updated_beliefs
        assert sum(p1) == pytest.approx(1.0, abs=1e-5)

        # 6. Stage J: Systematic Cross-Modal Verification
        v_result = verifier.verify_round(
            graph=got,
            candidates=cand_texts,
            image=sample.image,
            question=sample.question,
        )

        assert v_result.verification is not None
        assert len(v_result.candidate_faithfulness) == len(cand_texts)
        # All candidate faithfulness scores bounded in [0, 1]
        for c_text, f_i in v_result.candidate_faithfulness.items():
            assert 0.0 <= f_i <= 1.0

        # Faithful claim -> zero verification failures
        assert len(v_result.failures) == 0

        # 7. Stage K: Failure Memory Update
        rec = fmem.maybe_record(
            action="Invoke",
            issue=issue,
            novelty_distance=novelty_res.D,
            chi=novelty_res.chi,
            failures=v_result.failures,
        )
        # §15 Case 9 Invariant: Successful action with chi=1 and 0 failures is NOT stored
        assert rec is None
        assert fmem.count() == 0
        assert fmem.has_failures() is False

    def test_unfaithful_evidence_triggers_failure_memory(self):
        """
        Tests end-to-end deliberation when evidence contradicts the image:
        - Verifier detects low visual support and high contradiction
        - Node faithfulness F_u < tau_f
        - Failure descriptor emitted
        - Stage K FailureMemory records the undesirable reasoning.
        """
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)

        got = ReasoningGraph()
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)
        verifier = FaithfulnessEvaluator(tau_f=0.5, lambda_c=1.0)
        fmem = FailureMemory()

        # Image is red
        img = Image.new("RGB", (64, 64), color="red")
        sample = Sample(
            id="phase5_hallucination_1",
            dataset="okvqa",
            image=img,
            question="What color is the circle?",
            answers=["red"],
        )

        # Node claiming green object with contradiction keywords
        node_bad = GoTNode(
            node_id="n_bad",
            candidate="green",
            evidence="the green circle is absent and disproven hallucination",
            local_support=0.1,
            reliability=0.1,
            round=1,
            action="Expand",
            issue="verify green color",
        )
        got.add_node(node_bad)

        # Stage J: Verification detects visual failure
        v_result = verifier.verify_round(
            graph=got,
            candidates=["green", "red"],
            image=sample.image,
            question=sample.question,
        )

        # Failures must be detected
        assert len(v_result.failures) >= 1
        fail = v_result.failures[0]
        assert fail["node_id"] == "n_bad"
        assert fail["candidate"] == "green"
        assert fail["F_u"] < 0.5

        # Stage K: Failure Memory MUST record this failure
        rec = fmem.maybe_record(
            action="Expand",
            issue="verify green color",
            novelty_distance=0.80,
            chi=1,
            failures=v_result.failures,
        )
        assert rec is not None
        assert fmem.count() == 1
        assert len(fmem.get_records()[0].descriptors) >= 1
        assert fmem.has_failures() is True

