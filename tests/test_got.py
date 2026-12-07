"""
Unit tests for Stage G and H: Graph-of-Thought, Relation Estimator, Signed Propagation, and Path Selector.

Covers all Phase 4 specifications from §6 and test cases from §15:
- Case 1: Empty GoT at t=0 (is_empty, node-actions masked context).
- Case 2: Node addition, retrieval, and candidate querying.
- Case 3: Typed relation estimation (SUP, CON, REF, IND).
- Case 4: Independent relation (IND) creates no propagation edge.
- Case 5: Signed weights consistency (SUP=+1.0, CON=-1.0, REF=+lambda_r).
- Case 6: Node with no neighbors -> reliability equals local-support update (message=0.0).
- Case 7: Node with contradictory neighbor -> reliability decreases.
- Case 8: Node with supportive neighbor -> reliability increases.
- Case 9: Candidate with no nodes -> graph contribution Delta z_i = 0.0.
- Case 10: Belief update sum p_{t+1} = 1.0, no NaN/Inf.
- Case 11: Dominant supporting path extraction with safe fallback.
- Case 12: Graph serialization and deserialization.
"""

import math
import pytest

from amgot_vqa.core.types import Candidate, GoTEdge, GoTNode, RelationType
from amgot_vqa.got.graph import ReasoningGraph
from amgot_vqa.got.path_selector import extract_supporting_path, extract_all_supporting_paths
from amgot_vqa.got.propagation import (
    logit,
    propagate_node_reliabilities,
    refine_candidate_beliefs,
    sigmoid,
)
from amgot_vqa.got.relation_estimator import RelationEstimator


class TestGraphOfThought:

    def test_empty_got_at_t0(self):
        """Case 1 (§15 #1): Empty GoT at t=0 has 0 nodes, 0 edges, is_empty() is True."""
        graph = ReasoningGraph()
        assert graph.is_empty() is True
        assert len(graph) == 0
        assert graph.num_nodes() == 0
        assert graph.num_edges() == 0
        assert graph.nodes() == []
        assert graph.edges() == []
        assert graph.summary()["is_empty"] is True

    def test_node_addition_and_query_by_candidate(self):
        """Case 2: Adding GoT nodes and retrieving them by candidate hypothesis."""
        graph = ReasoningGraph()
        node1 = GoTNode(
            node_id="n1",
            candidate="hawk",
            hypothesis="The bird is a hawk",
            evidence="Curved sharp beak",
            local_support=0.85,
            round=1,
        )
        node2 = GoTNode(
            node_id="n2",
            candidate="owl",
            hypothesis="The bird is an owl",
            evidence="Large forward-facing eyes",
            local_support=0.40,
            round=1,
        )
        graph.add_node(node1)
        graph.add_node(node2)

        assert graph.is_empty() is False
        assert graph.num_nodes() == 2
        assert graph.has_node("n1") is True
        assert graph.get_node("n1").candidate == "hawk"

        hawk_nodes = graph.get_nodes_by_candidate("hawk")
        assert len(hawk_nodes) == 1
        assert hawk_nodes[0].node_id == "n1"

        owl_nodes = graph.get_nodes_by_candidate("owl")
        assert len(owl_nodes) == 1
        assert owl_nodes[0].node_id == "n2"

    def test_relation_estimation_classes(self):
        """Case 3: Relation estimator outputs typed relations, confidences, and distributions."""
        estimator = RelationEstimator(lambda_r=0.5, min_relation_conf=0.5)

        # 1. Refinement between same candidate
        node_a = GoTNode(node_id="na", candidate="hawk", evidence="Detailed feather pattern with barred wings")
        node_b = GoTNode(node_id="nb", candidate="hawk", evidence="Plumage coloration")
        res_ref = estimator.estimate_relation(node_a, node_b)
        assert res_ref.relation in (RelationType.REF.value, RelationType.SUP.value)
        assert 0.0 <= res_ref.confidence <= 1.0
        assert sum(res_ref.distribution.values()) == pytest.approx(1.0, abs=1e-4)

        # 2. Contradiction between competing candidates (requires negation or cross-reference)
        node_c = GoTNode(node_id="nc", candidate="hawk", evidence="Not an owl; this is a diurnal raptor active in daylight")
        node_d = GoTNode(node_id="nd", candidate="owl", evidence="Nocturnal hunter unlike hawk species")
        res_con = estimator.estimate_relation(node_c, node_d)
        assert res_con.relation == RelationType.CON.value
        assert res_con.signed_weight == -1.0

    def test_independent_relation_creates_no_edge(self):
        """Case 4 (§15 #4): Independent relation (IND) creates no propagation edge in GoT."""
        graph = ReasoningGraph()
        node1 = GoTNode(node_id="n1", candidate="c1", evidence="The background wall is white")
        node2 = GoTNode(node_id="n2", candidate="c2", evidence="The dog has brown fur")
        graph.add_node(node1)
        graph.add_node(node2)

        # Create IND edge
        ind_edge = GoTEdge(
            src="n1",
            dst="n2",
            relation=RelationType.IND.value,
            confidence=0.8,
            signed_weight=0.0,
        )
        graph.add_edge(ind_edge)

        # Assert no edge added to graph
        assert graph.num_edges() == 0
        assert graph.has_edge("n1", "n2") is False

    def test_signed_weights_consistency(self):
        """Case 5 (§15 #5): Signed weights consistency (SUP=+1.0, CON=-1.0, REF=+lambda_r)."""
        estimator = RelationEstimator(lambda_r=0.5)
        assert estimator.get_signed_weight("SUP") == 1.0
        assert estimator.get_signed_weight("CON") == -1.0
        assert estimator.get_signed_weight("REF") == 0.5
        assert estimator.get_signed_weight("IND") == 0.0

    def test_node_with_no_neighbors_propagation(self):
        """Case 6 (§15 #6): Node with no incoming neighbors -> reliability equals local-support update."""
        graph = ReasoningGraph()
        node = GoTNode(node_id="n1", candidate="hawk", local_support=0.75, reliability=0.5)
        graph.add_node(node)

        reliabilities = propagate_node_reliabilities(graph)
        # With message = 0, sigmoid(logit(0.75) + 0) == 0.75
        assert reliabilities["n1"] == pytest.approx(0.75, abs=1e-3)
        assert node.reliability == pytest.approx(0.75, abs=1e-3)

    def test_contradiction_decreases_reliability(self):
        """Case 7: Node with strong incoming contradiction -> reliability drops below local support."""
        graph = ReasoningGraph()
        # Node 1: Evidence with high local support (0.80)
        node1 = GoTNode(node_id="n1", candidate="owl", local_support=0.80, reliability=0.80)
        # Node 2: Contradicting node (e.g. diurnal bird sighting) with strong support (0.85)
        node2 = GoTNode(node_id="n2", candidate="hawk", local_support=0.85, reliability=0.85)
        graph.add_node(node1)
        graph.add_node(node2)

        # Directed contradiction: node2 -> node1 (CON, weight=-1.0)
        con_edge = GoTEdge(src="n2", dst="n1", relation="CON", confidence=0.9, signed_weight=-1.0)
        graph.add_edge(con_edge)

        propagate_node_reliabilities(graph)
        # Node 1 reliability must decrease significantly below 0.80
        assert node1.reliability < 0.80
        assert node1.reliability < 0.50

    def test_support_increases_reliability(self):
        """Case 8: Node with strong incoming support -> reliability increases above local support."""
        graph = ReasoningGraph()
        # Node 1: Modest initial support (0.60)
        node1 = GoTNode(node_id="n1", candidate="hawk", local_support=0.60, reliability=0.60)
        # Node 2: Strong corroborating evidence (0.90)
        node2 = GoTNode(node_id="n2", candidate="hawk", local_support=0.90, reliability=0.90)
        graph.add_node(node1)
        graph.add_node(node2)

        # Directed support: node2 -> node1 (SUP, weight=+1.0)
        sup_edge = GoTEdge(src="n2", dst="n1", relation="SUP", confidence=0.95, signed_weight=1.0)
        graph.add_edge(sup_edge)

        propagate_node_reliabilities(graph)
        # Node 1 reliability must increase above 0.60
        assert node1.reliability > 0.60

    def test_candidate_with_no_nodes_graph_contribution(self):
        """Case 9 (§15 #7): Candidate with no graph nodes -> graph contribution Delta z_i = 0.0."""
        graph = ReasoningGraph()
        # Only add nodes for candidate "dog"
        node = GoTNode(node_id="n1", candidate="dog", local_support=0.8)
        graph.add_node(node)

        candidates = [Candidate(candidate_id="c0", text="dog"), Candidate(candidate_id="c1", text="cat")]
        current_beliefs = [0.5, 0.5]

        res = refine_candidate_beliefs(candidates, current_beliefs, graph, tau=0.3)
        assert res.candidate_graph_evidence["cat"] == 0.0
        assert res.candidate_graph_evidence["dog"] > 0.0

    def test_belief_update_distribution_validity(self):
        """Case 10: Beliefs sum to 1.0 after propagation, no NaN/Inf under extreme values."""
        graph = ReasoningGraph()
        node_a = GoTNode(node_id="na", candidate="c0", local_support=0.95)
        node_b = GoTNode(node_id="nb", candidate="c1", local_support=0.05)
        graph.add_node(node_a)
        graph.add_node(node_b)

        candidates = [Candidate(text="c0"), Candidate(text="c1"), Candidate(text="c2")]
        current_beliefs = [0.333, 0.333, 0.334]

        res = refine_candidate_beliefs(candidates, current_beliefs, graph, tau=0.3)
        assert sum(res.updated_beliefs) == pytest.approx(1.0, abs=1e-5)
        assert not any(math.isnan(p) or math.isinf(p) for p in res.updated_beliefs)
        # c0 (supported by 0.95) should have higher belief than c1 (supported by 0.05)
        assert res.updated_beliefs[0] > res.updated_beliefs[1]

    def test_path_selector_extraction_and_fallback(self):
        """Case 11 (§15 #8): Dominant path extraction; empty candidate path safe fallback."""
        graph = ReasoningGraph()
        n1 = GoTNode(node_id="n1", candidate="hawk", local_support=0.85, reliability=0.85)
        n2 = GoTNode(node_id="n2", candidate="hawk", local_support=0.80, reliability=0.80)
        graph.add_node(n1)
        graph.add_node(n2)
        graph.add_edge(GoTEdge(src="n2", dst="n1", relation="REF", signed_weight=0.5))

        # 1. Candidate with supporting path
        path_hawk = extract_supporting_path(graph, "hawk")
        assert path_hawk.has_path is True
        assert len(path_hawk.nodes) >= 1
        assert len(path_hawk.edges) == 1
        assert path_hawk.mean_reliability >= 0.80

        # 2. Candidate with NO nodes in graph (safe fallback, no div by zero)
        path_falcon = extract_supporting_path(graph, "falcon")
        assert path_falcon.has_path is False
        assert path_falcon.nodes == []
        assert path_falcon.edges == []
        assert path_falcon.mean_reliability == 0.5
        assert path_falcon.total_grounded_support == 0.0

    def test_graph_serialization_round_trip(self):
        """Case 12: Graph to_dict and from_dict preserve all nodes, edges, and types."""
        graph = ReasoningGraph()
        graph.add_node(GoTNode(node_id="n1", candidate="c1", local_support=0.7))
        graph.add_node(GoTNode(node_id="n2", candidate="c1", local_support=0.8))
        graph.add_edge(GoTEdge(src="n1", dst="n2", relation="SUP", signed_weight=1.0))

        data = graph.to_dict()
        assert len(data["nodes"]) == 2
        assert len(data["edges"]) == 1

        restored = ReasoningGraph.from_dict(data)
        assert restored.num_nodes() == 2
        assert restored.num_edges() == 1
        assert restored.get_edge("n1", "n2").relation == "SUP"

