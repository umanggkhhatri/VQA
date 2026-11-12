"""
Integration tests for Phase 3: Specialist Agent Team, Evidence Grounding, and MVKB.

Verifies the complete dataflow across all Phase 3 modules:
Stage A Initialization -> 6 Specialized Agents -> Evidence Grounding -> MVKB storage.
"""

from typing import List
from PIL import Image
import pytest

from amgot_vqa.core.types import (
    Candidate,
    Evidence,
    GroundedRegion,
    InitialState,
    KnowledgeTuple,
    Sample,
)
from amgot_vqa.pipeline.initialize import initialize_deliberation
from amgot_vqa.agents.specialized import (
    VisualAgent,
    SpatialAgent,
    CountingAgent,
    SemanticAgent,
    CommonsenseAgent,
    LogicalAgent,
)
from amgot_vqa.pipeline.grounding import (
    f_issue,
    f_ground,
    f_select,
    f_sup,
)
from amgot_vqa.memory.mvkb import MVKB
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.backbones.llm import LLMClient


class TestPhase3EndToEndIntegration:

    def test_mock_backbone_full_dataflow_open_ended(self):
        """
        Pass an open-ended sample through:
        Stage A Initialization -> 6 Agents -> Grounding Pipeline -> MVKB Storage.
        """
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        mvkb = MVKB()

        # 1. Create Sample
        img = Image.new("RGB", (224, 224), color=(200, 30, 30))
        sample = Sample(
            id="integration_open_1",
            dataset="okvqa",
            image=img,
            question="What is the color and category of the fruit on the plate?",
            choices=None,
            answers=["red apple"],
        )

        # 2. Stage A: Multimodal Initialization
        init_state = initialize_deliberation(sample=sample, vlm_client=vlm, K=5, tau=0.3)
        assert isinstance(init_state, InitialState)
        assert len(init_state.candidates) >= 2
        assert sum(init_state.p0) == pytest.approx(1.0, abs=1e-5)
        assert 0.0 <= init_state.U0 <= 1.0
        assert 0.0 <= init_state.Delta0 <= 1.0

        candidates = init_state.candidates

        # 3. Formulate Investigation Issue
        issue = f_issue(
            question=sample.question,
            candidates=candidates,
            llm_client=llm,
        )
        assert len(issue) > 0

        # 4. Invoke all 6 Specialized Agents
        agents = [
            VisualAgent(vlm_client=vlm, llm_client=llm),
            SpatialAgent(vlm_client=vlm, llm_client=llm),
            CountingAgent(vlm_client=vlm, llm_client=llm),
            SemanticAgent(vlm_client=vlm, llm_client=llm),
            CommonsenseAgent(vlm_client=vlm, llm_client=llm),
            LogicalAgent(vlm_client=vlm, llm_client=llm),
        ]

        evidence_list: List[Evidence] = []
        for ag in agents:
            ev = ag.act(
                image=sample.image,
                question=sample.question,
                candidates=candidates,
                round_num=1,
            )
            assert isinstance(ev, Evidence)
            assert len(ev.claim) > 0
            assert 0.0 <= ev.confidence <= 1.0
            evidence_list.append(ev)

        assert len(evidence_list) == 6

        # 5. Grounding & MVKB Storage for each evidence item
        total_tuples_created = 0
        for ev in evidence_list:
            # Ground region in image
            region = f_ground(sample.image, ev, vlm_client=vlm)
            assert isinstance(region, GroundedRegion)

            # Select affected candidate answers
            affected_cands = f_select(ev, candidates, llm_client=llm)
            assert len(affected_cands) > 0

            # Compute local support phi and store KnowledgeTuple in MVKB
            for cand_text in affected_cands:
                phi = f_sup(ev, region, cand_text, client=llm)
                assert 0.0 <= phi <= 1.0

                kt = KnowledgeTuple(
                    round=1,
                    action=ev.action,
                    issue=issue,
                    grounded_evidence={
                        "claim": ev.claim,
                        "region": region.to_dict(),
                        "fact_type": ev.fact_type,
                    },
                    candidate=cand_text,
                    hypothesis=f"If the answer is '{cand_text}', the evidence '{ev.claim}' applies.",
                    local_support=phi,
                    agent_role=ev.agent_role,
                )
                mvkb.add(kt)
                total_tuples_created += 1

        # Assert MVKB holds all records
        assert len(mvkb) == total_tuples_created
        assert len(mvkb) >= 6

        # Verify candidate queries work
        for cand in candidates:
            cand_records = mvkb.query_by_candidate(cand.text)
            if cand_records:
                summary = mvkb.summary_for_candidate(cand.text)
                assert summary["count"] == len(cand_records)
                assert 0.0 <= summary["mean_support"] <= 1.0

        # Verify round query
        r1_records = mvkb.query_by_round(1)
        assert len(r1_records) == len(mvkb)

    def test_mock_backbone_full_dataflow_multiple_choice(self):
        """
        Pass a Multiple-Choice ScienceQA sample through the complete pipeline.
        """
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        mvkb = MVKB()

        choices = ["Solid", "Liquid", "Gas", "Plasma"]
        sample = Sample(
            id="sqa_mc_integration",
            dataset="scienceqa",
            question="What state of matter is water at 150 degrees Celsius?",
            choices=choices,
            answers=["Gas"],
        )

        # 1. Initialize State
        init_state = initialize_deliberation(sample=sample, vlm_client=vlm, tau=0.3)
        assert [c.text for c in init_state.candidates] == choices
        assert sum(init_state.p0) == pytest.approx(1.0, abs=1e-5)

        # 2. Specialized Agent (Logical reasoning)
        log_agent = LogicalAgent(vlm_client=vlm, llm_client=llm)
        ev = log_agent.act(
            image=None,
            question=sample.question,
            candidates=init_state.candidates,
            round_num=1,
        )
        assert ev.fact_type == "inferred_commonsense"

        # 3. Grounding (text-only sample)
        region = f_ground(None, ev)
        assert region.label == "text_only"

        # 4. Support scoring for choices
        for choice in choices:
            phi = f_sup(ev, region, choice, client=llm)
            kt = KnowledgeTuple(
                round=1,
                action="Invoke",
                issue="state of matter at 150C",
                grounded_evidence={"claim": ev.claim},
                candidate=choice,
                hypothesis=f"Water is in {choice} state at 150C",
                local_support=phi,
                agent_role=ev.agent_role,
            )
            mvkb.add(kt)

        assert len(mvkb) == 4
        assert len(mvkb.query_by_candidate("Gas")) == 1

    def test_diagnostic_pipeline_printout(self, capsys):
        """
        Executes a diagnostic run and displays a structured output table.
        """
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        mvkb = MVKB()

        img = Image.new("RGB", (100, 100), color=(0, 0, 255))
        sample = Sample(
            id="diag_1",
            dataset="okvqa",
            image=img,
            question="What color is the sky in this photo?",
            choices=None,
            answers=["blue"],
        )

        init_state = initialize_deliberation(sample=sample, vlm_client=vlm, K=3, tau=0.3)
        issue = f_issue(sample.question, init_state.candidates, llm_client=llm)

        vis_agent = VisualAgent(vlm_client=vlm, llm_client=llm)
        ev = vis_agent.act(sample.image, sample.question, init_state.candidates, round_num=1)
        region = f_ground(sample.image, ev, vlm_client=vlm)

        for cand in init_state.candidates:
            phi = f_sup(ev, region, cand.text, client=llm)
            mvkb.add(
                KnowledgeTuple(
                    round=1,
                    action=ev.action,
                    issue=issue,
                    grounded_evidence={"claim": ev.claim, "region": region.to_dict()},
                    candidate=cand.text,
                    hypothesis=f"Hypothesis for {cand.text}",
                    local_support=phi,
                    agent_role=ev.agent_role,
                )
            )

        print("\n" + "=" * 65)
        print("          PHASE 3 END-TO-END DIAGNOSTIC REPORT          ")
        print("=" * 65)
        print(f"Sample Question : {sample.question}")
        print(f"Sub-Issue       : {issue}")
        print(f"Initial Entropy : {init_state.U0:.4f} | Margin: {init_state.Delta0:.4f}")
        print("-" * 65)
        print(f"{'Candidate':<20} | {'p0 Belief':<12} | {'Local Support (phi)':<18}")
        print("-" * 65)
        for cand in init_state.candidates:
            summary = mvkb.summary_for_candidate(cand.text)
            print(f"{cand.text:<20} | {cand.current_belief:<12.4f} | {summary['mean_support']:<18.4f}")
        print("=" * 65)

        captured = capsys.readouterr()
        assert "PHASE 3 END-TO-END DIAGNOSTIC REPORT" in captured.out

