"""
Stage H: Signed Relational Propagation & Candidate Belief Refinement.

Propagates signed relational evidence through the Graph-of-Thought (GoT) in logit space:
1. Node Reliability Update:
   - φ_u is clipped to [eps, 1-eps] before logit conversion.
   - Incoming messages m_v = logit(φ_v) are scaled by signed weights w_vu and normalized by sum(|w_vu|).
   - Nodes with no incoming neighbors have incoming message = 0.0.
   - Updated node reliability: φ̃_u = sigmoid(logit(φ_u) + M_u) in [0.0, 1.0].
2. Candidate Belief Refinement:
   - Centered graph evidence: g_u = 2 * φ̃_u - 1 in [-1, 1].
   - If a candidate has no nodes in the graph, graph contribution Δz_i = 0.0.
   - Aggregated graph evidence Δz_i shifts candidate prior logits.
   - Softmax normalization produces p_{t+1} summing to 1.0 with no NaNs/Infs.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..core.types import Candidate
from ..utils.math_utils import softmax_stable
from .graph import ReasoningGraph

logger = logging.getLogger("AMGoT-VQA.Propagation")

EPS_CLIP = 1e-4


def logit(p: float, eps: float = EPS_CLIP) -> float:
    """Computes logit(p) with strictly bounded clamping to avoid +/- inf."""
    p_clamped = max(eps, min(1.0 - eps, float(p)))
    return math.log(p_clamped / (1.0 - p_clamped))


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid function."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


@dataclass
class PropagationResult:
    """Output of relational propagation and candidate belief update."""
    updated_beliefs: List[float]               # p_{t+1} distribution over candidates
    node_reliabilities: Dict[str, float]       # node_id -> updated reliability φ̃_u
    candidate_graph_evidence: Dict[str, float] # candidate -> aggregated graph contribution Δz_i
    candidate_beliefs_dict: Dict[str, float]   # candidate_text -> p_{t+1}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "updated_beliefs": [float(p) for p in self.updated_beliefs],
            "node_reliabilities": {k: float(v) for k, v in self.node_reliabilities.items()},
            "candidate_graph_evidence": {k: float(v) for k, v in self.candidate_graph_evidence.items()},
            "candidate_beliefs_dict": {k: float(v) for k, v in self.candidate_beliefs_dict.items()},
        }


def propagate_node_reliabilities(graph: ReasoningGraph) -> Dict[str, float]:
    """
    Propagates signed relational evidence across GoT edges in logit space.
    φ̃_u = sigmoid(logit(φ_u) + Σ w_vu · m_v / Σ |w_vu|)
    Updates node.reliability in place and returns mapping node_id -> φ̃_u.
    """
    reliabilities: Dict[str, float] = {}

    if graph.is_empty():
        return reliabilities

    for node in graph.nodes():
        u_id = node.node_id
        incoming_edges = graph.get_incoming_edges(u_id)

        # 1. Base logit of local support
        base_logit = logit(node.local_support)

        # 2. Relational message aggregation
        if not incoming_edges:
            # Rule: Nodes with no incoming neighbors -> message = 0.0
            M_u = 0.0
        else:
            weighted_msg_sum = 0.0
            abs_weight_sum = 0.0
            for edge in incoming_edges:
                src_node = graph.get_node(edge.src)
                if src_node is not None:
                    # Message from predecessor in logit space
                    m_v = logit(src_node.local_support)
                    w_vu = edge.signed_weight
                    weighted_msg_sum += w_vu * m_v
                    abs_weight_sum += abs(w_vu)

            if abs_weight_sum > 0.0:
                M_u = weighted_msg_sum / (abs_weight_sum + 1e-9)
            else:
                M_u = 0.0

        # 3. Propagated reliability in logit space
        updated_logit = base_logit + M_u
        phi_tilde = sigmoid(updated_logit)
        phi_tilde = max(0.0, min(1.0, float(phi_tilde)))

        # Update node attribute in place
        node.reliability = phi_tilde
        reliabilities[u_id] = phi_tilde

    return reliabilities


def refine_candidate_beliefs(
    candidates: List[Union[Candidate, str]],
    current_beliefs: List[float],
    graph: ReasoningGraph,
    tau: float = 0.3,
    alpha_g: float = 1.0,
    relevance_weights: Optional[Dict[str, float]] = None,
) -> PropagationResult:
    """
    Refines candidate beliefs using aggregated Graph-of-Thought evidence:
    1. Propagates node reliabilities in logit space.
    2. Centers graph evidence g_u = 2 * φ̃_u - 1 in [-1, 1].
    3. Shifts candidate logits: z_{t+1, i} = logit(p_{t, i}) + alpha_g * Δz_i.
    4. Applies stable Softmax to yield p_{t+1}.
    """
    if not candidates:
        return PropagationResult([], {}, {}, {})

    # 1. Propagate node reliabilities
    node_reliabilities = propagate_node_reliabilities(graph)

    cand_texts = [c.text if isinstance(c, Candidate) else str(c) for c in candidates]
    cand_evidence_dict: Dict[str, float] = {}
    updated_logits: List[float] = []

    # 2. Compute graph evidence shift for each candidate
    for i, c_text in enumerate(cand_texts):
        # Initial belief for candidate
        p_curr = current_beliefs[i] if i < len(current_beliefs) else (1.0 / len(cand_texts))
        prior_logit = logit(p_curr)

        # Retrieve nodes associated with this candidate
        cand_nodes = graph.get_nodes_by_candidate(c_text)

        if not cand_nodes:
            # Rule: If a candidate has no graph nodes -> graph contribution = 0.0
            delta_z = 0.0
        else:
            weighted_g_sum = 0.0
            total_omega = 0.0
            for node in cand_nodes:
                phi_tilde = node_reliabilities.get(node.node_id, node.local_support)
                # Center evidence to [-1, 1] so evidence can strengthen or weaken
                g_u = 2.0 * phi_tilde - 1.0
                omega_u = relevance_weights.get(node.node_id, 1.0) if relevance_weights else 1.0
                omega_u = max(0.01, min(1.0, float(omega_u)))

                weighted_g_sum += omega_u * g_u
                total_omega += omega_u

            delta_z = weighted_g_sum / (total_omega + 1e-9)

        cand_evidence_dict[c_text] = float(delta_z)
        updated_logit = prior_logit + (alpha_g * delta_z)
        updated_logits.append(updated_logit)

    # 3. Softmax normalization -> p_{t+1}
    # CRITICAL: Use tau=1.0 here because updated_logits are already in logit space
    # (prior_logit = logit(p_curr) + alpha_g * delta_z). Applying tau=0.3 would
    # multiply these logits by 3.33×, collapsing beliefs to one-hot [1,0,...,0]
    # after a single round, destroying entropy/IG signals and neutralizing
    # Stage M faithfulness fusion. The config tau=0.3 is appropriate only for
    # Stage A initial scoring where inputs are raw similarity scores in [0,1].
    p_next = softmax_stable(updated_logits, tau=1.0)

    # 4. Update Candidate dataclass current_belief attributes if objects passed
    for c, prob in zip(candidates, p_next):
        if isinstance(c, Candidate):
            c.current_belief = prob

    cand_beliefs_dict = {text: prob for text, prob in zip(cand_texts, p_next)}

    return PropagationResult(
        updated_beliefs=p_next,
        node_reliabilities=node_reliabilities,
        candidate_graph_evidence=cand_evidence_dict,
        candidate_beliefs_dict=cand_beliefs_dict,
    )

