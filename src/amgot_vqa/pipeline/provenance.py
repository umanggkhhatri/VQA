"""
Stage N: Provenance-Grounded Explanation Generator.

Extracts the final candidate's supporting GoT subgraph and generates a structured
provenance explanation adhering to §17 trace specifications:
- Executed actions contributing to the path
- Investigated issues and grounded visual evidence
- Supporting nodes and relational edges
- Node faithfulness scores and detected failures
- Final belief and final faithfulness
- Structured JSON and human-readable explanation
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from typing import Any, Dict, List, Optional

from ..core.types import Sample
from ..got.graph import ReasoningGraph
from ..got.path_selector import SupportingPath, extract_supporting_path

logger = logging.getLogger("AMGoT-VQA.Pipeline.Provenance")


@dataclass
class ProvenanceExplanation:
    """Structured explanation grounded in reasoning graph provenance."""
    sample_id: str
    prediction: str
    final_belief: float
    final_faithfulness: float
    executed_actions: List[Dict[str, Any]] = field(default_factory=list)
    investigated_issues: List[str] = field(default_factory=list)
    supporting_nodes: List[Dict[str, Any]] = field(default_factory=list)
    supporting_edges: List[Dict[str, Any]] = field(default_factory=list)
    node_faithfulness: Dict[str, float] = field(default_factory=dict)
    failures_encountered: List[Dict[str, Any]] = field(default_factory=list)
    human_readable_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "prediction": self.prediction,
            "final_belief": float(self.final_belief),
            "final_faithfulness": float(self.final_faithfulness),
            "executed_actions": list(self.executed_actions),
            "investigated_issues": list(self.investigated_issues),
            "supporting_nodes": list(self.supporting_nodes),
            "supporting_edges": list(self.supporting_edges),
            "node_faithfulness": {k: float(v) for k, v in self.node_faithfulness.items()},
            "failures_encountered": list(self.failures_encountered),
            "human_readable_summary": self.human_readable_summary,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class ProvenanceGenerator:
    """Constructs structured explanations from GoT graph and deliberation history."""

    def generate(
        self,
        sample: Sample,
        prediction: str,
        final_belief: float,
        final_faithfulness: float,
        graph: ReasoningGraph,
        action_history: List[Dict[str, Any]],
        issue_history: List[str],
        node_faithfulness: Optional[Dict[str, float]] = None,
        failures: Optional[List[Dict[str, Any]]] = None,
    ) -> ProvenanceExplanation:
        """Extracts candidate supporting path and generates complete explanation."""
        # Extract dominant supporting path
        path: SupportingPath = extract_supporting_path(graph, prediction)

        nodes_data = [
            {
                "node_id": n.node_id,
                "claim": n.evidence or n.hypothesis,
                "local_support": float(n.local_support),
                "reliability": float(n.reliability),
                "round": int(n.round),
                "action": str(n.action),
            }
            for n in path.nodes
        ]

        edges_data = [
            {
                "src": e.src,
                "dst": e.dst,
                "relation": e.relation,
                "weight": float(e.signed_weight),
            }
            for e in path.edges
        ]

        # Synthesize human-readable summary
        summary_lines = [
            f"Prediction: '{prediction}' (Belief: {final_belief:.3f}, Faithfulness: {final_faithfulness:.3f})."
        ]
        if path.nodes:
            claims = [f"'{n.evidence or n.hypothesis}' (support={n.local_support:.2f})" for n in path.nodes[:3]]
            summary_lines.append(f"Supporting visual evidence: {', '.join(claims)}.")
        else:
            summary_lines.append("Supported via direct visual consistency fallback.")

        if path.edges:
            summary_lines.append(f"Relational consensus: {len(path.edges)} supporting/refining graph edges.")

        failures_list = [
            r.to_dict() if hasattr(r, "to_dict") else r
            for r in (failures or [])
        ]

        return ProvenanceExplanation(
            sample_id=sample.id,
            prediction=prediction,
            final_belief=final_belief,
            final_faithfulness=final_faithfulness,
            executed_actions=list(action_history),
            investigated_issues=list(issue_history),
            supporting_nodes=nodes_data,
            supporting_edges=edges_data,
            node_faithfulness=dict(node_faithfulness or {}),
            failures_encountered=failures_list,
            human_readable_summary=" ".join(summary_lines),
        )
