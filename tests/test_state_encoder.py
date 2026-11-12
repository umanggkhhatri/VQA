"""
Unit tests for Phase 6: State Encoder and Progress Computation.

Verifies:
1. Progress metrics: normalized entropy U, margin Delta, belief shift Gamma, information gain IG.
2. Fixed-dimensional state observation s_t in R^128 (shape, dtype).
3. NaN/Inf safety across edge conditions (t=0, empty GoT, empty FailureMemory, text-only samples).
4. Component slice correctness (beliefs, progress, graph readout, budget).
5. Strongly-typed ControllerState dataclass creation.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from amgot_vqa.backbones.embedder import get_embedder
from amgot_vqa.controller.progress import (
    ProgressState,
    compute_belief_shift,
    compute_normalized_entropy,
    compute_progress,
    compute_top2_margin,
)
from amgot_vqa.controller.state_encoder import FIXED_STATE_DIM, StateEncoder
from amgot_vqa.core.types import (
    ControllerState,
    FailureRecord,
    GoTEdge,
    GoTNode,
    RelationType,
    Sample,
)
from amgot_vqa.got.graph import ReasoningGraph
from amgot_vqa.memory.failure_memory import FailureMemory


class TestProgressIndicators:
    """Tests Stage D progress metrics."""

    def test_normalized_entropy_uniform_and_peaked(self):
        # Uniform distribution across 4 candidates -> U = 1.0
        p_uniform = [0.25, 0.25, 0.25, 0.25]
        u_uniform = compute_normalized_entropy(p_uniform)
        assert pytest.approx(u_uniform, abs=1e-4) == 1.0

        # Deterministic / peaked distribution -> U = 0.0
        p_peaked = [1.0, 0.0, 0.0, 0.0]
        u_peaked = compute_normalized_entropy(p_peaked)
        assert pytest.approx(u_peaked, abs=1e-4) == 0.0

        # Single candidate -> U = 0.0
        assert compute_normalized_entropy([1.0]) == 0.0

    def test_top2_margin(self):
        # Tied candidates -> Delta = 0.0
        assert compute_top2_margin([0.5, 0.5]) == 0.0

        # Confident candidate -> Delta = 0.6
        p = [0.7, 0.1, 0.1, 0.1]
        assert pytest.approx(compute_top2_margin(p), abs=1e-4) == 0.6

        # Single candidate -> Delta = 1.0
        assert compute_top2_margin([1.0]) == 1.0

    def test_belief_shift(self):
        p_prev = [0.5, 0.5]
        p_curr = [0.5, 0.5]
        # No change -> Gamma = 0.0
        assert compute_belief_shift(p_curr, p_prev) == 0.0

        # Complete shift [1, 0] -> [0, 1] -> Gamma = 0.5 * (|0 - 1| + |1 - 0|) = 1.0
        assert pytest.approx(compute_belief_shift([0.0, 1.0], [1.0, 0.0]), abs=1e-4) == 1.0

    def test_compute_progress_state(self):
        p_prev = [0.5, 0.3, 0.2]
        p_curr = [0.7, 0.2, 0.1]
        prog = compute_progress(
            current_beliefs=p_curr,
            prior_beliefs=p_prev,
            novelty_D=0.8,
            novelty_chi=1,
        )

        assert isinstance(prog, ProgressState)
        assert 0.0 <= prog.U <= 1.0
        assert 0.0 <= prog.Delta <= 1.0
        assert 0.0 <= prog.Gamma <= 1.0
        assert prog.D == 0.8
        assert prog.chi == 1
        assert len(prog.to_vector()) == 6


class TestStateEncoder:
    """Tests Stage L fixed-dimensional observation vector generation."""

    @pytest.fixture
    def encoder(self):
        return StateEncoder(embedder=get_embedder(mock=True), fixed_dim=FIXED_STATE_DIM)

    def test_fixed_dimension_and_type(self, encoder):
        sample = Sample(
            id="s1",
            dataset="okvqa",
            image=Image.new("RGB", (32, 32), color="red"),
            question="What is this?",
            answers=["apple"],
        )
        graph = ReasoningGraph()
        prog = ProgressState(U=0.8, Delta=0.2, Gamma=0.1, IG=0.1, D=0.5, chi=1)

        s_t, cs = encoder.encode(
            sample=sample,
            current_beliefs=[0.6, 0.3, 0.1],
            progress=prog,
            graph=graph,
            remaining_budget=10.0,
        )

        assert isinstance(s_t, np.ndarray)
        assert s_t.shape == (FIXED_STATE_DIM,)
        assert s_t.dtype == np.float32
        assert not np.isnan(s_t).any()
        assert not np.isinf(s_t).any()

        assert isinstance(cs, ControllerState)
        assert len(cs.multimodal_summary) == 64
        assert len(cs.beliefs) == 5
        assert len(cs.graph_summary) == 16
        assert len(cs.faithfulness) == 8
        assert len(cs.failures) == 8
        assert cs.budget == 1.0

    def test_empty_graph_and_memory_safety(self, encoder):
        """At t=0, graph is empty and failure memory is empty: must produce clean zeros."""
        sample = Sample(
            id="s2",
            dataset="textvqa",
            image=None,  # Text-only
            question="Solve 2+2",
            answers=["4"],
        )
        graph = ReasoningGraph()
        prog = ProgressState()
        fmem = FailureMemory()

        s_t, cs = encoder.encode(
            sample=sample,
            current_beliefs=[1.0],
            progress=prog,
            graph=graph,
            failure_memory=fmem,
            remaining_budget=5.0,
        )

        assert s_t.shape == (FIXED_STATE_DIM,)
        assert not np.isnan(s_t).any()
        assert not np.isinf(s_t).any()

        # Graph summary slice should be all zeros
        assert all(v == 0.0 for v in cs.graph_summary)

        # Failure memory slice should be all zeros
        assert all(v == 0.0 for v in cs.failures)

    def test_populated_graph_and_failures(self, encoder):
        """Tests encoding when graph, edges, and failure records exist."""
        sample = Sample(
            id="s3",
            dataset="gqa",
            image=Image.new("RGB", (32, 32), color="green"),
            question="Is it grass?",
            answers=["yes"],
        )
        graph = ReasoningGraph()
        graph.add_node(GoTNode(node_id="n1", candidate="grass", evidence="green grass", local_support=0.9, reliability=0.85))
        graph.add_node(GoTNode(node_id="n2", candidate="sand", evidence="yellow sand", local_support=0.2, reliability=0.15))
        graph.add_edge(GoTEdge(src="n1", dst="n2", relation=RelationType.CON, signed_weight=-0.8))

        fmem = FailureMemory()
        fmem.add_record(
            FailureRecord(
                action="Verify",
                issue="is it grass",
                novelty=0.1,
                admission=0,
                descriptors=[{"node_id": "n2", "failure_type": "visual_contradiction", "score": 0.1}],
            )
        )

        prog = ProgressState(U=0.4, Delta=0.6, Gamma=0.3, IG=0.2, D=0.9, chi=1)

        s_t, cs = encoder.encode(
            sample=sample,
            current_beliefs=[0.85, 0.15],
            progress=prog,
            graph=graph,
            faithfulness_scores={"grass": 0.9, "sand": 0.1},
            failure_memory=fmem,
            remaining_budget=7.5,
            answer_consistency=0.95,
        )

        assert s_t.shape == (FIXED_STATE_DIM,)
        assert not np.isnan(s_t).any()

        # Budget fraction: 7.5 / 10.0 = 0.75
        assert pytest.approx(cs.budget, abs=1e-3) == 0.75

        # Graph summary should reflect 2 nodes, 1 edge, CONTRADICTS relation
        assert cs.graph_summary[0] == pytest.approx(0.2)  # 2 / 10
        assert cs.graph_summary[7] == pytest.approx(1.0)  # CON count fraction = 1.0

        # Failure memory should reflect records
        assert cs.failures[4] == 1.0  # has_failures flag
        assert cs.failures[5] == 1.0  # has_contra flag
