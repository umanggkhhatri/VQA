"""
Stage G: Dynamic Evidence-Aware Graph-of-Thought (GoT) Data Structure.

Implements the NetworkX-backed reasoning graph G_t = (V_t, E_t) specified in §6 (Stage G):
- Vertices V_t: GoTNode instances (hypothesis, grounded evidence, candidate, support, reliability, round).
- Edges E_t: GoTEdge instances with typed relations (SUP, CON, REF) and signed numerical weights.
Provides candidate-level query methods, neighborhood extraction, graph summary statistics,
and lossless serialization/deserialization.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from ..core.types import GoTEdge, GoTNode, RelationType

logger = logging.getLogger("AMGoT-VQA.GoTGraph")


class ReasoningGraph:
    """
    Dynamic Graph-of-Thought (GoT) reasoning data structure.
    Backs graph topology with NetworkX DiGraph for structural algorithms while
    maintaining strongly typed GoTNode and GoTEdge runtime entities.
    """

    def __init__(self):
        self._graph = nx.DiGraph()
        self._nodes: Dict[str, GoTNode] = {}
        self._edges: Dict[Tuple[str, str], GoTEdge] = {}

    def add_node(self, node: GoTNode) -> None:
        """Adds a GoTNode to the graph."""
        if not isinstance(node, GoTNode):
            raise TypeError(f"Expected GoTNode, got {type(node).__name__}")

        self._nodes[node.node_id] = node
        self._graph.add_node(
            node.node_id,
            candidate=node.candidate,
            local_support=node.local_support,
            reliability=node.reliability,
            round=node.round,
        )

    def get_node(self, node_id: str) -> Optional[GoTNode]:
        """Retrieves a GoTNode by its unique node_id."""
        return self._nodes.get(node_id)

    def has_node(self, node_id: str) -> bool:
        """Checks if a node exists in the graph."""
        return node_id in self._nodes

    def remove_node(self, node_id: str) -> None:
        """Removes a node and its adjacent edges from the graph."""
        if node_id in self._nodes:
            del self._nodes[node_id]
            if self._graph.has_node(node_id):
                self._graph.remove_node(node_id)
            # Remove from _edges
            to_del = [k for k in self._edges if k[0] == node_id or k[1] == node_id]
            for k in to_del:
                del self._edges[k]

    def add_edge(self, edge: GoTEdge) -> None:
        """
        Adds a signed, typed relational edge between two existing nodes.
        If relation is IND, no propagation edge is added per architecture specification.
        """
        if not isinstance(edge, GoTEdge):
            raise TypeError(f"Expected GoTEdge, got {type(edge).__name__}")

        # Ensure both endpoints exist
        if edge.src not in self._nodes or edge.dst not in self._nodes:
            logger.warning(
                f"Cannot add edge ({edge.src} -> {edge.dst}): endpoints not in graph."
            )
            return

        # Independent relations must not create propagation edges
        if edge.relation == RelationType.IND.value or edge.signed_weight == 0.0:
            logger.debug(f"Ignoring IND relation between {edge.src} and {edge.dst} (no edge).")
            return

        key = (edge.src, edge.dst)
        self._edges[key] = edge
        self._graph.add_edge(
            edge.src,
            edge.dst,
            relation=edge.relation,
            confidence=edge.confidence,
            signed_weight=edge.signed_weight,
        )

    def get_edge(self, src: str, dst: str) -> Optional[GoTEdge]:
        """Retrieves an edge connecting src to dst."""
        return self._edges.get((src, dst))

    def has_edge(self, src: str, dst: str) -> bool:
        """Checks if a directed edge exists between src and dst."""
        return (src, dst) in self._edges

    def remove_edge(self, src: str, dst: str) -> None:
        """Removes a directed edge from the graph."""
        key = (src, dst)
        if key in self._edges:
            del self._edges[key]
            if self._graph.has_edge(src, dst):
                self._graph.remove_edge(src, dst)

    def nodes(self) -> List[GoTNode]:
        """Returns all GoT nodes."""
        return list(self._nodes.values())

    def get_all_nodes(self) -> List[GoTNode]:
        """Alias for nodes(). Returns all GoT nodes in the graph."""
        return self.nodes()

    def edges(self) -> List[GoTEdge]:
        """Returns all GoT edges."""
        return list(self._edges.values())

    def get_nodes_by_candidate(self, candidate: str) -> List[GoTNode]:
        """Returns all reasoning nodes associated with a specific candidate answer.
        Uses exact normalized match only to prevent cross-candidate evidence leakage
        (e.g., candidate 'A' must NOT match nodes for candidate 'AB').
        """
        cand_norm = candidate.strip().lower()
        return [
            node for node in self._nodes.values()
            if node.candidate.strip().lower() == cand_norm
        ]

    def get_incoming_edges(self, dst: str) -> List[GoTEdge]:
        """Returns all incoming directed edges to node dst."""
        return [edge for edge in self._edges.values() if edge.dst == dst]

    def get_outgoing_edges(self, src: str) -> List[GoTEdge]:
        """Returns all outgoing directed edges from node src."""
        return [edge for edge in self._edges.values() if edge.src == src]

    def get_neighbors(self, node_id: str) -> List[str]:
        """Returns all connected neighbors (in and out) of a node."""
        if not self._graph.has_node(node_id):
            return []
        in_nbrs = list(self._graph.predecessors(node_id))
        out_nbrs = list(self._graph.successors(node_id))
        return list(set(in_nbrs + out_nbrs))

    def is_empty(self) -> bool:
        """Returns True if the graph contains 0 nodes."""
        return len(self._nodes) == 0

    def num_nodes(self) -> int:
        return len(self._nodes)

    def num_edges(self) -> int:
        return len(self._edges)

    def __len__(self) -> int:
        return len(self._nodes)

    def clear(self) -> None:
        """Clears all nodes and edges from the graph."""
        self._graph.clear()
        self._nodes.clear()
        self._edges.clear()

    def summary(self) -> Dict[str, Any]:
        """Generates comprehensive topological summary metrics of the GoT."""
        rel_dist: Dict[str, int] = {"SUP": 0, "CON": 0, "REF": 0}
        for edge in self._edges.values():
            r = edge.relation
            rel_dist[r] = rel_dist.get(r, 0) + 1

        cand_counts: Dict[str, int] = {}
        reliabilities: List[float] = []
        for node in self._nodes.values():
            c = node.candidate
            cand_counts[c] = cand_counts.get(c, 0) + 1
            reliabilities.append(node.reliability)

        mean_rel = float(sum(reliabilities) / len(reliabilities)) if reliabilities else 0.5

        return {
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "relation_distribution": rel_dist,
            "mean_reliability": mean_rel,
            "candidate_node_counts": cand_counts,
            "is_empty": self.is_empty(),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the graph into a plain dictionary."""
        return {
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": [e.to_dict() for e in self._edges.values()],
            "summary": self.summary(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ReasoningGraph:
        """Deserializes a dictionary into a ReasoningGraph."""
        graph = cls()
        for nd in data.get("nodes", []):
            graph.add_node(GoTNode(**nd))
        for ed in data.get("edges", []):
            graph.add_edge(GoTEdge(**ed))
        return graph


# Convenience alias
GoTGraph = ReasoningGraph

