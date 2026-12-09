"""
Stage J: Node and Candidate Faithfulness Verification.

Evaluates faithfulness feedback for Graph-of-Thought deliberation:
1. Node Faithfulness:
     F_u = clip(V_u - lambda_c * C_u, 0.0, 1.0)
2. Failure Detection:
     If F_u < tau_f, emits a structured failure descriptor.
3. Candidate Faithfulness:
     Extracts dominant supporting path P_i.
     - If P_i is empty: uses safe answer-level fallback (F_i = c_i) without div-by-zero.
     - If P_i exists: fuses answer consistency, path grounding, and relational reliability:
         F_i = clip(alpha_ans * c_i + alpha_ground * F_bar_Pi + alpha_rel * phi_bar_Pi, 0.0, 1.0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image

from ..core.types import GoTNode, Verification
from ..got.graph import ReasoningGraph
from ..got.path_selector import SupportingPath, extract_supporting_path
from .cross_modal import CrossModalVisualJudge, VisualJudgement

logger = logging.getLogger("AMGoT-VQA.Verifier.Faithfulness")


def compute_node_faithfulness(
    V_u: float,
    C_u: float,
    lambda_c: float = 1.0,
) -> float:
    """
    Computes bounded node faithfulness:
    F_u = clip(V_u - lambda_c * C_u, 0.0, 1.0)
    Guarantees no NaNs or unbounded values.
    """
    if math.isnan(V_u) or math.isinf(V_u):
        V_u = 0.5
    if math.isnan(C_u) or math.isinf(C_u):
        C_u = 0.0

    raw = float(V_u) - float(lambda_c) * float(C_u)
    return max(0.0, min(1.0, raw))


@dataclass
class FaithfulnessResult:
    """Detailed summary of systematic verification for the current round."""
    verification: Verification
    node_faithfulness: Dict[str, float]
    candidate_faithfulness: Dict[str, float]
    supporting_paths: Dict[str, SupportingPath]
    failures: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verification": self.verification.to_dict(),
            "node_faithfulness": {k: float(v) for k, v in self.node_faithfulness.items()},
            "candidate_faithfulness": {k: float(v) for k, v in self.candidate_faithfulness.items()},
            "failures": list(self.failures),
            "num_failures": len(self.failures),
        }


class FaithfulnessEvaluator:
    """
    Stage J systematic cross-modal verifier.
    Runs after every reasoning update to evaluate intermediate nodes and candidate hypotheses.
    """

    def __init__(
        self,
        tau_f: float = 0.5,
        lambda_c: float = 1.0,
        alpha_ground: float = 0.5,
        alpha_rel: float = 0.3,
        alpha_ans: float = 0.2,
        visual_judge: Optional[CrossModalVisualJudge] = None,
    ):
        self.tau_f = float(tau_f)
        self.lambda_c = float(lambda_c)
        self.alpha_ground = float(alpha_ground)
        self.alpha_rel = float(alpha_rel)
        self.alpha_ans = float(alpha_ans)

        # Normalize alpha fusion weights so they sum to 1.0
        total_alpha = self.alpha_ground + self.alpha_rel + self.alpha_ans
        if total_alpha > 0:
            self.alpha_ground /= total_alpha
            self.alpha_rel /= total_alpha
            self.alpha_ans /= total_alpha

        self.judge = visual_judge or CrossModalVisualJudge()

        # Cache for node visual judgements: node_id -> VisualJudgement.
        # Nodes are immutable after creation (only added to GoT, never edited),
        # so their V_u/C_u scores are deterministic and can be cached across rounds.
        # This avoids re-running the VLM on ALL prior nodes every round
        # (which caused O(1+2+...+N) = O(N^2/2) VLM calls per episode).
        self._node_judgement_cache: Dict[str, VisualJudgement] = {}

    def verify_round(
        self,
        graph: ReasoningGraph,
        candidates: List[str],
        image: Optional[Image.Image],
        question: str = "",
        choices: Optional[List[str]] = None,
    ) -> FaithfulnessResult:
        """
        Executes complete Stage J verification across the current GoT graph and candidates:
        1. Evaluates all graph nodes for visual support V_u, contradiction C_u, and faithfulness F_u.
        2. Detects verification failures (F_u < tau_f).
        3. Extracts dominant supporting paths P_i per candidate.
        4. Fuses path metrics into candidate faithfulness F_i with safe empty-path fallback.
        5. Returns structured FaithfulnessResult and Verification object.
        """
        all_nodes = graph.get_all_nodes()
        node_v_map: Dict[str, float] = {}
        node_c_map: Dict[str, float] = {}
        node_f_map: Dict[str, float] = {}
        failures: List[Dict[str, Any]] = []

        # 1. Evaluate each node in the Graph-of-Thought (with caching)
        for node in all_nodes:
            if node.node_id in self._node_judgement_cache:
                judgement = self._node_judgement_cache[node.node_id]
            else:
                judgement = self.judge.judge_node(node, image=image, question=question)
                self._node_judgement_cache[node.node_id] = judgement

            v_u = judgement.V_u
            c_u = judgement.C_u
            f_u = compute_node_faithfulness(v_u, c_u, lambda_c=self.lambda_c)

            node_v_map[node.node_id] = v_u
            node_c_map[node.node_id] = c_u
            node_f_map[node.node_id] = f_u

            # Check for faithfulness failure
            if f_u < self.tau_f:
                failure_type = "visual_contradiction" if c_u >= 0.5 else "unsupported_visual"
                failure_desc = {
                    "node_id": node.node_id,
                    "candidate": node.candidate,
                    "failure_type": failure_type,
                    "claim": node.evidence or node.hypothesis,
                    "V_u": float(v_u),
                    "C_u": float(c_u),
                    "F_u": float(f_u),
                    "threshold": float(self.tau_f),
                    "round": node.round,
                    "action": node.action,
                }
                failures.append(failure_desc)

        # 2. Compute answer consistency (batched once per round) and candidate-level faithfulness
        cand_faith_map: Dict[str, float] = {}
        supporting_paths: Dict[str, SupportingPath] = {}
        batch_cons_fn = getattr(self.judge, "compute_batch_answer_consistency", None)
        if callable(batch_cons_fn):
            cons_map = batch_cons_fn(
                candidates=candidates,
                question=question,
                image=image,
                choices=choices,
            )
        else:
            cons_map = {
                c: self.judge.compute_answer_consistency(
                    candidate=c, question=question, image=image, choices=choices
                )
                for c in candidates
            }
        cand_consistencies: List[float] = []

        for cand in candidates:
            c_i = float(cons_map.get(cand, 0.5))
            cand_consistencies.append(c_i)

            # Extract dominant supporting subgraph P_i
            path_i = extract_supporting_path(graph=graph, candidate=cand)
            supporting_paths[cand] = path_i

            # Section 15 Test 8: Empty verification path -> Safe answer-level fallback
            if not path_i.has_path or len(path_i.nodes) == 0:
                f_i = float(c_i)
            else:
                # Path Grounding: average node faithfulness along P_i
                path_node_faith = [
                    node_f_map.get(n.node_id, compute_node_faithfulness(n.local_support, 0.05))
                    for n in path_i.nodes
                ]
                f_bar_pi = float(sum(path_node_faith) / len(path_node_faith)) if path_node_faith else c_i

                # Relational Reliability: mean reliability along P_i
                phi_bar_pi = float(path_i.mean_reliability)

                # Fuse answer consistency + grounding + relational reliability
                f_i = (
                    self.alpha_ans * c_i
                    + self.alpha_ground * f_bar_pi
                    + self.alpha_rel * phi_bar_pi
                )
                f_i = max(0.0, min(1.0, float(f_i)))

            cand_faith_map[cand] = f_i

        # 3. Construct unified faithfulness mapping (both candidates and node_ids)
        unified_faithfulness: Dict[str, float] = {}
        unified_faithfulness.update(cand_faith_map)
        unified_faithfulness.update(node_f_map)

        mean_ans_cons = float(sum(cand_consistencies) / len(cand_consistencies)) if cand_consistencies else 0.5

        verification = Verification(
            answer_consistency=mean_ans_cons,
            node_visual_support=node_v_map,
            contradiction=node_c_map,
            faithfulness=unified_faithfulness,
            failures=failures,
        )

        return FaithfulnessResult(
            verification=verification,
            node_faithfulness=node_f_map,
            candidate_faithfulness=cand_faith_map,
            supporting_paths=supporting_paths,
            failures=failures,
        )

