"""
Unit tests for Phase 6: Factorized Action Space and Action Masking.

Verifies:
1. OperationType enum definitions and costs.
2. ActionSpaceManager initialization and discrete catalog mapping.
3. Strict t=0 masking invariant: Node actions (Expand, Revise, Verify) and Compare masked.
4. Active node unmasking when GoT graph contains nodes.
5. Budget-dependent masking and budget exhaustion handling (only Stop allowed).
6. Guaranteed non-empty mask invariant.
"""

from __future__ import annotations

import numpy as np
import pytest

from amgot_vqa.controller.action_space import (
    ActionSpaceManager,
    OperationType,
    ReasoningAction,
    DEFAULT_ACTION_COSTS,
    SPECIALIST_AGENTS,
)
from amgot_vqa.core.types import GoTNode
from amgot_vqa.got.graph import ReasoningGraph


class TestActionSpaceBasics:
    """Tests operation definitions, costs, and discrete action mapping."""

    def test_operation_types(self):
        ops = [
            OperationType.INVOKE,
            OperationType.EXPAND,
            OperationType.COMPARE,
            OperationType.REVISE,
            OperationType.VERIFY,
            OperationType.STOP,
        ]
        assert len(ops) == 6
        for op in ops:
            assert op in DEFAULT_ACTION_COSTS

    def test_cost_table(self):
        manager = ActionSpaceManager()
        assert manager.get_cost(OperationType.INVOKE) == 0.10
        assert manager.get_cost(OperationType.EXPAND) == 0.05
        assert manager.get_cost(OperationType.COMPARE) == 0.05
        assert manager.get_cost(OperationType.REVISE) == 0.05
        assert manager.get_cost(OperationType.VERIFY) == 0.05
        assert manager.get_cost(OperationType.STOP) == 0.00

    def test_action_space_dimension(self):
        manager = ActionSpaceManager(max_nodes=10, max_candidate_pairs=10)
        # invoke: 6, expand: 10, compare: 10, revise: 10, verify: 10, stop: 1
        expected_dim = 6 + 10 + 10 + 10 + 10 + 1
        assert manager.total_actions == expected_dim
        assert manager.total_actions == 47

    def test_action_retrieval(self):
        manager = ActionSpaceManager(max_nodes=5, max_candidate_pairs=5)
        # Total: 6 + 5 + 5 + 5 + 5 + 1 = 27
        assert manager.total_actions == 27

        # 0..5 are INVOKE
        for i, agent in enumerate(SPECIALIST_AGENTS):
            act = manager.get_action(i)
            assert act.operation == OperationType.INVOKE
            assert act.target == agent

        # Last action is STOP
        stop_act = manager.get_action(manager.total_actions - 1)
        assert stop_act.operation == OperationType.STOP
        assert stop_act.target is None

        # Out of bounds raises IndexError
        with pytest.raises(IndexError):
            manager.get_action(999)


class TestActionMaskingInvariants:
    """Tests action masking rules across rounds, graphs, and budgets."""

    def test_round_zero_masking_invariant(self):
        """
        At t=0, the GoT graph is empty.
        Invariant:
        - Expand, Compare, Revise, Verify MUST be masked to 0.
        - Invoke (6 agents) and Stop MUST be 1 (if budget >= 0.10).
        """
        manager = ActionSpaceManager(max_nodes=10, max_candidate_pairs=10)
        graph = ReasoningGraph()

        mask = manager.get_valid_mask(
            round_t=0,
            graph_nodes=graph.nodes(),
            budget=1.0,
            candidates=["cat", "dog"],
        )

        assert isinstance(mask, np.ndarray)
        assert mask.shape == (manager.total_actions,)
        assert mask.dtype == bool

        # Invoke (first 6) should be True
        assert np.all(mask[:6])

        # Expand (next 10) should be False
        assert not np.any(mask[6:16])

        # Compare (next 10) should be False
        assert not np.any(mask[16:26])

        # Revise (next 10) should be False
        assert not np.any(mask[26:36])

        # Verify (next 10) should be False
        assert not np.any(mask[36:46])

        # Stop (last action) should be True
        assert mask[46]

        # Total valid actions at t=0: exactly 6 (invoke) + 1 (stop) = 7
        assert np.sum(mask) == 7

    def test_mask_with_active_nodes(self):
        """When graph has nodes, node operations for existing nodes become valid."""
        manager = ActionSpaceManager(max_nodes=10, max_candidate_pairs=10)
        graph = ReasoningGraph()
        graph.add_node(GoTNode(node_id="n0", candidate="cat", evidence="whiskers"))
        graph.add_node(GoTNode(node_id="n1", candidate="dog", evidence="bark"))

        nodes = graph.nodes()
        mask = manager.get_valid_mask(
            round_t=1,
            graph_nodes=nodes,
            budget=1.0,
            candidates=["cat", "dog"],
        )

        # Expand (indices 6..15): first 2 nodes valid, rest 8 invalid
        expand_start = 6
        assert mask[expand_start + 0]
        assert mask[expand_start + 1]
        assert not np.any(mask[expand_start + 2 : expand_start + 10])

        # Compare (indices 16..25): 2 candidates -> 1 pair -> pair 0 valid
        compare_start = 16
        assert mask[compare_start + 0]
        assert not np.any(mask[compare_start + 1 : compare_start + 10])

        # Revise (indices 26..35): first 2 nodes valid
        revise_start = 26
        assert mask[revise_start + 0]
        assert mask[revise_start + 1]
        assert not np.any(mask[revise_start + 2 : revise_start + 10])

        # Verify (indices 36..45): first 2 nodes valid
        verify_start = 36
        assert mask[verify_start + 0]
        assert mask[verify_start + 1]
        assert not np.any(mask[verify_start + 2 : verify_start + 10])

        # Stop is valid
        assert mask[46]

    def test_budget_exhaustion_allows_only_stop(self):
        """When budget is 0, only Stop (cost 0.0) is permitted."""
        manager = ActionSpaceManager(max_nodes=10, max_candidate_pairs=10)
        graph = ReasoningGraph()
        graph.add_node(GoTNode(node_id="n0", candidate="c1", evidence="e1"))

        mask = manager.get_valid_mask(
            round_t=2,
            graph_nodes=graph.nodes(),
            budget=0.0,
            candidates=["c1", "c2"],
        )

        # Only Stop valid
        assert np.sum(mask) == 1
        assert mask[-1]

    def test_budget_partial_filtering(self):
        """When budget is 0.07, node actions (0.05) and Stop (0.0) are allowed, but Invoke (0.10) is masked."""
        manager = ActionSpaceManager(max_nodes=5, max_candidate_pairs=5)
        graph = ReasoningGraph()
        graph.add_node(GoTNode(node_id="n0", candidate="c1", evidence="e1"))

        mask = manager.get_valid_mask(
            round_t=1,
            graph_nodes=graph.nodes(),
            budget=0.07,
            candidates=["c1", "c2"],
        )

        # Invoke (cost 0.10) masked out
        assert not np.any(mask[:6])

        # Expand for n0 (cost 0.05) is valid
        assert mask[6]

        # Stop is valid
        assert mask[-1]

    def test_max_rounds_reached_allows_only_stop(self):
        """When round_t >= max_rounds, only Stop is permitted."""
        manager = ActionSpaceManager(max_nodes=5, max_candidate_pairs=5)
        graph = ReasoningGraph()
        graph.add_node(GoTNode(node_id="n0", candidate="c1", evidence="e1"))

        mask = manager.get_valid_mask(
            round_t=5,
            graph_nodes=graph.nodes(),
            budget=1.0,
            max_rounds=5,
        )

        assert np.sum(mask) == 1
        assert mask[-1]

    def test_guaranteed_non_empty_mask(self):
        """Mask must NEVER be all-false under any condition."""
        manager = ActionSpaceManager(max_nodes=5, max_candidate_pairs=5)
        mask = manager.get_valid_mask(
            round_t=999,
            graph_nodes=[],
            budget=-5.0,
        )
        assert np.sum(mask) >= 1
        assert mask[-1]
