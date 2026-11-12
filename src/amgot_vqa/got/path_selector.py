"""
Stage H/J: Dominant Supporting Subgraph & Path Extraction for GoT.

Extracts the dominant supporting subgraph / path P_i for each candidate hypothesis:
- Filters nodes supporting candidate y_i with reliability >= tau_path.
- Traverses incoming supportive edges (SUP, REF) to reconstruct reasoning provenance.
- Provides safe answer-level fallback when candidate has no supporting path (avoids div-by-zero).
Used by both the Cross-Modal Verifier (Stage J) and Provenance Explanation (Stage N).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional

from ..core.types import GoTEdge, GoTNode, RelationType
from .graph import ReasoningGraph

logger = logging.getLogger("AMGoT-VQA.PathSelector")


@dataclass
class SupportingPath:
    """Represents the extracted dominant supporting subgraph for a candidate."""
    candidate: str
    nodes: List[GoTNode] = field(default_factory=list)
    edges: List[GoTEdge] = field(default_factory=list)
    mean_reliability: float = 0.5
    total_grounded_support: float = 0.0
    has_path: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate": self.candidate,
            "has_path": bool(self.has_path),
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges),
            "mean_reliability": float(self.mean_reliability),
            "total_grounded_support": float(self.total_grounded_support),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


def extract_supporting_path(
    graph: ReasoningGraph,
    candidate: str,
    tau_path: float = 0.5,
    top_k_nodes: int = 5,
) -> SupportingPath:
    """
    Extracts the dominant supporting subgraph P_i for candidate hypothesis.
    Guarantees safe fallback without division by zero when no path exists.
    """
    cand_norm = candidate.strip().lower()
    cand_nodes = graph.get_nodes_by_candidate(cand_norm)

    if not cand_nodes:
        # Rule: If candidate has no supporting path, return safe answer-level fallback
        return SupportingPath(
            candidate=candidate,
            nodes=[],
            edges=[],
            mean_reliability=0.5,
            total_grounded_support=0.0,
            has_path=False,
        )

    # 1. Filter nodes meeting support threshold, sorted by reliability descending
    supporting_nodes = [
        n for n in cand_nodes
        if n.reliability >= tau_path or n.local_support >= tau_path
    ]
    if not supporting_nodes:
        # If none strictly exceed threshold, take the highest reliability node
        supporting_nodes = sorted(cand_nodes, key=lambda x: x.reliability, reverse=True)[:1]

    # Limit to top-k supporting nodes
    supporting_nodes = sorted(supporting_nodes, key=lambda x: x.reliability, reverse=True)[:top_k_nodes]
    node_ids = {n.node_id for n in supporting_nodes}

    # 2. Extract incoming supportive and refinement edges
    path_edges: List[GoTEdge] = []
    for node in supporting_nodes:
        in_edges = graph.get_incoming_edges(node.node_id)
        for e in in_edges:
            # Include supportive or refinement relations
            if e.relation in (RelationType.SUP.value, RelationType.REF.value):
                path_edges.append(e)
                # If source node is not yet in node_ids, include it in path context
                src_node = graph.get_node(e.src)
                if src_node is not None and src_node.node_id not in node_ids:
                    supporting_nodes.append(src_node)
                    node_ids.add(src_node.node_id)

    # 3. Calculate path metrics
    reliabilities = [n.reliability for n in supporting_nodes]
    mean_rel = float(sum(reliabilities) / len(reliabilities)) if reliabilities else 0.5
    supports = [n.local_support for n in supporting_nodes]
    total_supp = float(sum(supports))

    return SupportingPath(
        candidate=candidate,
        nodes=supporting_nodes,
        edges=path_edges,
        mean_reliability=mean_rel,
        total_grounded_support=total_supp,
        has_path=True,
    )


def extract_all_supporting_paths(
    graph: ReasoningGraph,
    candidates: List[str],
    tau_path: float = 0.5,
) -> Dict[str, SupportingPath]:
    """Extracts dominant supporting paths for all active candidate hypotheses."""
    return {
        c: extract_supporting_path(graph, c, tau_path=tau_path)
        for c in candidates
    }

