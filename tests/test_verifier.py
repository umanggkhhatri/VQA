"""
Unit Tests for Phase 5: Cross-Modal Verifier & Persistent Failure Memory.

Verifies:
1. CrossModalVisualJudge bounds and text-only invariants (§15 Case 11)
2. Visual contradiction and support detection
3. Node faithfulness F_u = clip(V_u - lambda_c * C_u, 0, 1)
4. Structured failure descriptor emission below tau_f
5. Empty supporting path safe fallback (§15 Case 8)
6. Candidate faithfulness fusion F_i in [0, 1]
7. Persistent FailureMemory selective update invariants (§15 Case 9)
8. FailureMemory serialization and summary metrics
"""

from __future__ import annotations

import pytest
from PIL import Image

from amgot_vqa.core.types import GoTEdge, GoTNode, RelationType, Verification, FailureRecord
from amgot_vqa.got.graph import ReasoningGraph
from amgot_vqa.memory.failure_memory import FailureMemory
from amgot_vqa.verifier.cross_modal import CrossModalVisualJudge, VisualJudgement
from amgot_vqa.verifier.faithfulness import (
    FaithfulnessEvaluator,
    compute_node_faithfulness,
)


class TestCrossModalVisualJudge:
    """Unit tests for Stage J Cross-Modal Visual Grounding Judge."""

    def test_numerical_bounds(self):
        judge = CrossModalVisualJudge()
        node = GoTNode(node_id="n1", candidate="cat", evidence="a small cat", local_support=0.8)
        img = Image.new("RGB", (64, 64), color="blue")

        res = judge.judge_node(node, image=img)
        assert 0.0 <= res.V_u <= 1.0
        assert 0.0 <= res.C_u <= 1.0
        assert not isinstance(res.V_u, complex)
        assert not isinstance(res.C_u, complex)
        assert res.is_visual is True

    def test_text_only_sample_skips_visual_fabrication(self):
        """Rule 11 & §15 Case 11: Text-only sample (MATH) must not fabricate visual scores."""
        judge = CrossModalVisualJudge()
        node = GoTNode(node_id="n1", candidate="x=5", evidence="solve for x: 2x=10", local_support=1.0)

        # Image is None
        res = judge.judge_node(node, image=None)
        assert res.is_visual is False
        assert res.V_u == 0.5
        assert res.C_u == 0.0
        assert "Text-only" in res.reasoning

    def test_visual_contradiction_detected(self):
        judge = CrossModalVisualJudge()
        node = GoTNode(
            node_id="n_contra",
            candidate="dog",
            evidence="the dog is absent and disproven hallucination",
            local_support=0.1,
        )
        img = Image.new("RGB", (64, 64), color="red")

        res = judge.judge_node(node, image=img)
        assert res.C_u >= 0.8
        assert res.V_u <= 0.2

    def test_visual_support_pixel_match(self):
        judge = CrossModalVisualJudge()
        # Red image matches red claim
        red_img = Image.new("RGB", (64, 64), color="red")
        node_red = GoTNode(node_id="n_red", candidate="apple", evidence="the red apple is visible")

        res = judge.judge_node(node_red, image=red_img)
        assert res.V_u >= 0.85
        assert res.C_u <= 0.15

        # Red image disproves blue claim
        node_blue = GoTNode(node_id="n_blue", candidate="berry", evidence="the blue berry is visible")
        res_blue = judge.judge_node(node_blue, image=red_img)
        assert res_blue.V_u <= 0.20
        assert res_blue.C_u >= 0.80

    def test_batch_judging(self):
        judge = CrossModalVisualJudge()
        img = Image.new("RGB", (64, 64), color="green")
        nodes = [
            GoTNode(node_id="n1", candidate="grass", evidence="green grass", local_support=0.9),
            GoTNode(node_id="n2", candidate="sky", evidence="blue sky", local_support=0.2),
        ]
        results = judge.judge_nodes(nodes, image=img)
        assert len(results) == 2
        assert "n1" in results
        assert "n2" in results
        assert results["n1"].V_u > results["n2"].V_u


class TestNodeAndCandidateFaithfulness:
    """Unit tests for Stage J Faithfulness Evaluator and Structured Failure Feedback."""

    def test_compute_node_faithfulness_formula_and_clipping(self):
        # Normal cases: F_u = clip(V_u - lambda_c * C_u, 0, 1)
        assert compute_node_faithfulness(0.9, 0.1, lambda_c=1.0) == pytest.approx(0.8, abs=1e-5)
        assert compute_node_faithfulness(0.5, 0.0, lambda_c=1.0) == pytest.approx(0.5, abs=1e-5)

        # Lower clipping bound: negative raw value -> 0.0
        assert compute_node_faithfulness(0.2, 0.7, lambda_c=1.0) == 0.0

        # Custom lambda_c penalty weight
        assert compute_node_faithfulness(0.9, 0.5, lambda_c=2.0) == 0.0  # 0.9 - 1.0 = -0.1 -> 0.0

        # NaN / Inf safety guards
        assert compute_node_faithfulness(float("nan"), 0.0) == 0.5
        assert compute_node_faithfulness(1.0, float("nan")) == 1.0

    def test_failure_descriptor_emission_below_tau_f(self):
        evaluator = FaithfulnessEvaluator(tau_f=0.5, lambda_c=1.0)
        graph = ReasoningGraph()
        # Node with contradictory evidence -> F_u = 0.0 < 0.5
        node_bad = GoTNode(
            node_id="n_bad",
            candidate="dog",
            evidence="the dog is absent and disproven hallucination",
            local_support=0.1,
            reliability=0.1,
        )
        graph.add_node(node_bad)

        img = Image.new("RGB", (64, 64), color="blue")
        res = evaluator.verify_round(graph=graph, candidates=["dog"], image=img)

        assert len(res.failures) == 1
        fail = res.failures[0]
        assert fail["node_id"] == "n_bad"
        assert fail["candidate"] == "dog"
        assert fail["failure_type"] == "visual_contradiction"
        assert fail["F_u"] < 0.5

    def test_no_failure_descriptor_when_faithful(self):
        evaluator = FaithfulnessEvaluator(tau_f=0.5, lambda_c=1.0)
        graph = ReasoningGraph()
        node_good = GoTNode(
            node_id="n_good",
            candidate="blueberries",
            evidence="the blue object is clearly present",
            local_support=0.9,
            reliability=0.9,
        )
        graph.add_node(node_good)

        img = Image.new("RGB", (64, 64), color="blue")
        res = evaluator.verify_round(graph=graph, candidates=["blueberries"], image=img)

        assert len(res.failures) == 0
        assert res.node_faithfulness["n_good"] >= 0.5

    def test_empty_supporting_path_safe_fallback(self):
        """§15 Case 8: Candidate with no supporting path uses safe answer-level fallback."""
        evaluator = FaithfulnessEvaluator()
        graph = ReasoningGraph()  # Empty graph, or candidate with no nodes
        img = Image.new("RGB", (64, 64), color="white")

        # Candidate "cat" has no nodes in the graph
        res = evaluator.verify_round(
            graph=graph,
            candidates=["cat", "dog"],
            image=img,
            question="What animal is this?",
            choices=["cat", "dog"],
        )

        # Verification must not raise ZeroDivisionError
        assert "cat" in res.candidate_faithfulness
        assert "dog" in res.candidate_faithfulness
        assert 0.0 <= res.candidate_faithfulness["cat"] <= 1.0
        # Equal choices without nodes fallback to 1 / len(choices) = 0.5
        assert res.candidate_faithfulness["cat"] == pytest.approx(0.5, abs=1e-4)

    def test_candidate_faithfulness_fusion(self):
        evaluator = FaithfulnessEvaluator(
            tau_f=0.5,
            lambda_c=1.0,
            alpha_ground=0.5,
            alpha_rel=0.3,
            alpha_ans=0.2,
        )
        graph = ReasoningGraph()
        # Candidate "apple" has supporting node
        node_apple = GoTNode(
            node_id="n_app",
            candidate="apple",
            evidence="the red apple is visible",
            local_support=0.9,
            reliability=0.85,
        )
        graph.add_node(node_apple)

        img = Image.new("RGB", (64, 64), color="red")
        res = evaluator.verify_round(
            graph=graph,
            candidates=["apple", "banana"],
            image=img,
            question="What fruit is this?",
            choices=["apple", "banana"],
        )

        # "apple" has strong visual evidence + supporting path
        f_apple = res.candidate_faithfulness["apple"]
        # "banana" has no nodes, falls back to answer consistency
        f_banana = res.candidate_faithfulness["banana"]

        assert f_apple > f_banana
        assert 0.0 <= f_apple <= 1.0
        assert 0.0 <= f_banana <= 1.0


class TestPersistentFailureMemory:
    """Unit tests for Stage K Persistent Failure Memory (Fmem)."""

    def test_selective_update_rule_successful_action_not_recorded(self):
        """§15 Case 9: No failure/redundancy -> Failure memory unchanged."""
        fmem = FailureMemory()
        assert fmem.count() == 0

        # Successful action: chi=1 (novel) and failures is empty
        res = fmem.maybe_record(
            action="Invoke",
            issue="color inspection",
            novelty_distance=0.85,
            chi=1,
            failures=[],
        )
        assert res is None
        assert fmem.count() == 0
        assert fmem.has_failures() is False

    def test_record_on_redundant_issue_chi_zero(self):
        fmem = FailureMemory()

        # Rejected issue: chi=0 (novelty gate rejection)
        res = fmem.maybe_record(
            action="Invoke",
            issue="repeated color check",
            novelty_distance=0.08,
            chi=0,
            failures=[],
        )
        assert res is not None
        assert fmem.count() == 1
        assert res.admission == 0
        assert res.novelty == pytest.approx(0.08, abs=1e-5)

    def test_record_on_verifier_failure(self):
        fmem = FailureMemory()

        failures = [
            {"node_id": "n1", "candidate": "dog", "failure_type": "visual_contradiction"}
        ]
        # Action admitted (chi=1), but verifier found visual contradiction
        res = fmem.maybe_record(
            action="Expand",
            issue="tail verification",
            novelty_distance=0.72,
            chi=1,
            failures=failures,
        )
        assert res is not None
        assert fmem.count() == 1
        assert len(res.descriptors) == 1
        assert res.descriptors[0]["failure_type"] == "visual_contradiction"

    def test_add_record_direct_validation(self):
        fmem = FailureMemory()

        # Successful record rejected by add_record
        rec_good = FailureRecord(action="Invoke", issue="valid", novelty=0.8, admission=1, descriptors=[])
        assert fmem.add_record(rec_good) is False
        assert fmem.count() == 0

        # Undesirable record admitted
        rec_bad = FailureRecord(action="Invoke", issue="duplicate", novelty=0.05, admission=0, descriptors=[])
        assert fmem.add_record(rec_bad) is True
        assert fmem.count() == 1

    def test_summary_and_serialization(self):
        fmem = FailureMemory()
        fmem.maybe_record("Invoke", "dup1", 0.05, 0, [])
        fmem.maybe_record("Expand", "hallucination", 0.8, 1, [{"node": "n2", "type": "hallucination"}])

        summary = fmem.summary()
        assert summary["total_records"] == 2
        assert summary["redundant_issues"] == 1
        assert summary["verifier_failure_records"] == 1
        assert summary["total_failure_descriptors"] == 1

        # Serialization round-trip
        data = fmem.to_dict()
        assert len(data) == 2
        restored = FailureMemory.from_dict(data)
        assert restored.count() == 2
        assert restored.get_records()[0].issue == "dup1"

        # Clear
        restored.clear()
        assert restored.count() == 0

