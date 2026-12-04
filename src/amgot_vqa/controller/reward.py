"""
Stage O: Mathematical RL Training Framework - Reliability-Aware Reward Engine.

Implements the complete reward specification from RL_T.pdf (§5, Eq. 21-38):
  r_t = I[done_{t+1}] R_T + lambda_s [gamma Phi(S_{t+1}) - Phi(S_t)]
        + lambda_f m Delta F_bar_t + lambda_g Delta R_bar_t
        + lambda_u IG_t - lambda_c c_t - lambda_d d_red_t - lambda_v v_t

INVARIANTS:
1. Every individual reward component is tracked and returned separately for diagnosis.
2. Correctness potential Phi(S_t) = sum p_i q_i uses ground truth only during training.
   Ground-truth answers never enter controller observation or reasoning prompts.
3. Absorbing next-state potential for terminal transitions is strictly zero: Phi(S_terminal) = 0.
4. For text-only samples (e.g. MATH), visual faithfulness reward is disabled (m = 0).
5. Terminal reward R_T = A_T + lambda_TF * m * A_T * F_{y*} is added exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .action_space import DEFAULT_ACTION_COSTS, OperationType, ReasoningAction
from ..core.types import GoTNode, Sample
from ..datasets.scorers import score_prediction
from ..got.graph import ReasoningGraph

logger = logging.getLogger("AMGoT-VQA.Controller.Reward")

# Table 2: Initial Reward Coefficients from RL_T.pdf
DEFAULT_LAMBDA_S: float = 0.50   # Potential-based shaping coefficient
DEFAULT_LAMBDA_F: float = 0.05   # Faithfulness improvement coefficient
DEFAULT_LAMBDA_G: float = 0.01   # Graph reliability improvement coefficient
DEFAULT_LAMBDA_U: float = 0.01   # Information gain coefficient
DEFAULT_LAMBDA_C: float = 0.03   # Computational cost penalty coefficient
DEFAULT_LAMBDA_D: float = 0.02   # Redundancy penalty coefficient
DEFAULT_LAMBDA_V: float = 0.05   # Verification failure penalty coefficient
DEFAULT_LAMBDA_TF: float = 0.15  # Terminal faithfulness bonus coefficient
DEFAULT_GAMMA: float = 0.99      # RL discount factor


@dataclass
class RewardBreakdown:
    """Detailed breakdown of individual mathematical reward terms at step t."""
    terminal_reward: float = 0.0
    potential_shaping: float = 0.0
    faithfulness_improvement: float = 0.0
    graph_reliability_gain: float = 0.0
    information_gain: float = 0.0
    computation_penalty: float = 0.0
    redundancy_penalty: float = 0.0
    verification_penalty: float = 0.0
    total_reward: float = 0.0

    @property
    def action_cost(self) -> float:
        """Alias for computation_penalty to maintain backwards compatibility."""
        return self.computation_penalty

    @property
    def faithfulness_gain(self) -> float:
        """Alias for faithfulness_improvement."""
        return self.faithfulness_improvement

    def to_dict(self) -> Dict[str, float]:
        return {
            "terminal_reward": float(self.terminal_reward),
            "potential_shaping": float(self.potential_shaping),
            "faithfulness_improvement": float(self.faithfulness_improvement),
            "graph_reliability_gain": float(self.graph_reliability_gain),
            "information_gain": float(self.information_gain),
            "computation_penalty": float(self.computation_penalty),
            "action_cost": float(self.computation_penalty),
            "redundancy_penalty": float(self.redundancy_penalty),
            "verification_penalty": float(self.verification_penalty),
            "total_reward": float(self.total_reward),
        }


class RewardEngine:
    """
    Mathematical Reward Engine implementing Eq. (21)-(38) of RL_T.pdf.
    """

    def __init__(
        self,
        lambda_s: float = DEFAULT_LAMBDA_S,
        lambda_f: float = DEFAULT_LAMBDA_F,
        lambda_g: float = DEFAULT_LAMBDA_G,
        lambda_u: float = DEFAULT_LAMBDA_U,
        lambda_c: float = DEFAULT_LAMBDA_C,
        lambda_d: float = DEFAULT_LAMBDA_D,
        lambda_v: float = DEFAULT_LAMBDA_V,
        lambda_tf: float = DEFAULT_LAMBDA_TF,
        lambda_TF: Optional[float] = None,
        gamma: float = DEFAULT_GAMMA,
        action_costs: Optional[Dict[OperationType, float]] = None,
    ):
        self.lambda_s = float(lambda_s)
        self.lambda_f = float(lambda_f)
        self.lambda_g = float(lambda_g)
        self.lambda_u = float(lambda_u)
        self.lambda_c = float(lambda_c)
        self.lambda_d = float(lambda_d)
        self.lambda_v = float(lambda_v)
        self.lambda_tf = float(lambda_TF if lambda_TF is not None else lambda_tf)
        self.gamma = float(gamma)
        self.action_costs = dict(action_costs or DEFAULT_ACTION_COSTS)

    @classmethod
    def from_config(cls, config: Union[Dict[str, Any], Any]) -> RewardEngine:
        """Constructs RewardEngine from configuration dictionary or AppConfig object."""
        if hasattr(config, "to_dict"):
            cfg = config.to_dict()
        elif isinstance(config, dict):
            cfg = config
        else:
            cfg = {}
        r_cfg = cfg.get("reward", {})

        return cls(
            lambda_s=float(r_cfg.get("lambda_s", DEFAULT_LAMBDA_S)),
            lambda_f=float(r_cfg.get("lambda_f", DEFAULT_LAMBDA_F)),
            lambda_g=float(r_cfg.get("lambda_g", DEFAULT_LAMBDA_G)),
            lambda_u=float(r_cfg.get("lambda_u", DEFAULT_LAMBDA_U)),
            lambda_c=float(r_cfg.get("lambda_c", DEFAULT_LAMBDA_C)),
            lambda_d=float(r_cfg.get("lambda_d", DEFAULT_LAMBDA_D)),
            lambda_v=float(r_cfg.get("lambda_v", DEFAULT_LAMBDA_V)),
            lambda_tf=float(r_cfg.get("lambda_tf", DEFAULT_LAMBDA_TF)),
            gamma=float(r_cfg.get("gamma", DEFAULT_GAMMA)),
        )

    def compute_candidate_scores(
        self,
        candidates: List[str],
        sample: Optional[Sample],
    ) -> List[float]:
        """Computes official dataset score q_i = Score_D(y_i, y_gt) in [0, 1] (Eq. 21)."""
        if sample is None or not candidates:
            return [0.0] * len(candidates)
        return [float(score_prediction(c, sample)) for c in candidates]

    def compute_correctness_potential(
        self,
        beliefs: List[float],
        candidate_scores: List[float],
    ) -> float:
        """
        Computes correctness potential Phi(S_t) = sum_{i=1}^K p_i q_i (Eq. 22).
        """
        k = min(len(beliefs), len(candidate_scores))
        if k == 0:
            return 0.0
        return float(np.sum(np.array(beliefs[:k], dtype=np.float64) * np.array(candidate_scores[:k], dtype=np.float64)))

    def compute_belief_weighted_faithfulness(
        self,
        candidates: List[str],
        beliefs: List[float],
        faithfulness_scores: Dict[str, float],
    ) -> float:
        """
        Computes belief-weighted faithfulness F_bar_t = sum_{i=1}^K p_i F_i (Eq. 26).
        """
        if not candidates or not beliefs:
            return 0.5
        total = 0.0
        for i, c in enumerate(candidates):
            p_i = beliefs[i] if i < len(beliefs) else 0.0
            f_i = faithfulness_scores.get(c, 0.5)
            total += p_i * f_i
        return float(total)

    def compute_graph_reliability(
        self,
        graph: ReasoningGraph,
        eps: float = 1e-6,
    ) -> float:
        """
        Computes aggregated graph reliability R_bar_t = (sum omega_u phi_tilde_u) / (sum omega_u + eps) (Eq. 28).
        """
        if graph.is_empty():
            return 0.0
        nodes = graph.nodes()
        if not nodes:
            return 0.0
        reliabilities = [float(n.reliability) for n in nodes]
        weights = [float(getattr(n, "local_support", 1.0)) for n in nodes]
        sum_weights = sum(weights)
        if sum_weights <= 0:
            return float(np.mean(reliabilities))
        return float(sum(w * r for w, r in zip(weights, reliabilities)) / (sum_weights + eps))

    def compute_computational_cost(
        self,
        action: Optional[Union[ReasoningAction, OperationType, str]] = None,
        num_calls: int = 1,
        num_tokens: int = 100,
    ) -> float:
        """
        Computes normalized computational cost c_t = 0.5 * min(1, n_call/3) + 0.5 * min(1, n_tok/1500) (Eq. 32).
        For Stop, c_t = 0.
        """
        if action is not None:
            op = action.operation if isinstance(action, ReasoningAction) else action
            if op == OperationType.STOP or str(op).lower() == "stop":
                return 0.0
        return float(0.5 * min(1.0, float(num_calls) / 3.0) + 0.5 * min(1.0, float(num_tokens) / 1500.0))

    def compute_step_reward(
        self,
        beliefs_curr: List[float],
        beliefs_prev: List[float],
        candidates: List[str],
        sample: Optional[Sample],
        faithfulness_curr: Dict[str, float],
        faithfulness_prev: Optional[Dict[str, float]] = None,
        graph_curr: Optional[ReasoningGraph] = None,
        graph_prev: Optional[ReasoningGraph] = None,
        ig: float = 0.0,
        chi: int = 1,
        action: Union[ReasoningAction, OperationType, str] = OperationType.INVOKE,
        num_calls: int = 1,
        num_tokens: int = 100,
        new_nodes: Optional[List[GoTNode]] = None,
        failing_nodes: Optional[List[str]] = None,
        is_terminal: bool = False,
        prediction: Optional[str] = None,
        final_faithfulness: float = 0.5,
    ) -> Tuple[float, RewardBreakdown]:
        """
        Computes the complete Stage O reward (Eq. 38) for step t.
        """
        is_visual = (sample is not None and sample.image is not None)
        m = 1.0 if is_visual else 0.0

        cand_scores = self.compute_candidate_scores(candidates, sample)

        # 1. Potential-Based Reward Shaping (Eq. 23-24)
        phi_t = self.compute_correctness_potential(beliefs_prev, cand_scores)
        if is_terminal:
            # Absorbing next-state potential is strictly zero (Eq. 24)
            phi_next = 0.0
        else:
            phi_next = self.compute_correctness_potential(beliefs_curr, cand_scores)

        r_shape = self.lambda_s * (self.gamma * phi_next - phi_t)

        # 2. Faithfulness Improvement (Eq. 26-27)
        if is_visual and faithfulness_prev:
            f_bar_prev = self.compute_belief_weighted_faithfulness(candidates, beliefs_prev, faithfulness_prev)
            f_bar_curr = self.compute_belief_weighted_faithfulness(candidates, beliefs_curr, faithfulness_curr)
            delta_f = f_bar_curr - f_bar_prev
        else:
            delta_f = 0.0
        r_f = self.lambda_f * m * delta_f

        # 3. Graph Reliability Improvement (Eq. 28-29)
        if graph_curr is not None and graph_prev is not None:
            r_bar_prev = self.compute_graph_reliability(graph_prev)
            r_bar_curr = self.compute_graph_reliability(graph_curr)
            delta_r = r_bar_curr - r_bar_prev
        else:
            delta_r = 0.0
        r_g = self.lambda_g * delta_r

        # 4. Information Gain (Eq. 30-31)
        r_u = self.lambda_u * float(ig)

        # 5. Computational Cost Penalty (Eq. 32)
        c_t = self.compute_computational_cost(action, num_calls, num_tokens)
        r_c = -self.lambda_c * c_t

        # 6. Redundancy Penalty (Eq. 33)
        # d_red = 1 - chi for any non-terminal reasoning action rejected by the novelty gate
        if isinstance(action, ReasoningAction):
            is_reasoning_action = action.operation != OperationType.STOP
        elif isinstance(action, OperationType):
            is_reasoning_action = action != OperationType.STOP
        else:
            is_reasoning_action = str(action).strip().lower() != "stop"
        d_red = float(1 - chi) if (is_reasoning_action and chi == 0) else 0.0
        r_d = -self.lambda_d * d_red

        # 7. Verification Failure Penalty (Eq. 34)
        if new_nodes and len(new_nodes) > 0 and failing_nodes:
            bad_set = set(failing_nodes)
            num_bad = sum(1 for n in new_nodes if n.node_id in bad_set)
            v_t = float(num_bad) / float(max(1, len(new_nodes)))
        else:
            v_t = 0.0
        r_v = -self.lambda_v * v_t

        # 8. Terminal Reward (Eq. 35-37)
        r_term = 0.0
        if is_terminal and sample is not None:
            pred = prediction or (candidates[int(np.argmax(beliefs_curr))] if candidates else "")
            a_t = float(score_prediction(pred, sample))
            # R_T = A_T + lambda_TF * m * A_T * F_{y*} (Eq. 37)
            r_term = a_t + self.lambda_tf * m * a_t * float(np.clip(final_faithfulness, 0.0, 1.0))

        # Complete Reward (Eq. 38)
        total_r = r_term + r_shape + r_f + r_g + r_u + r_c + r_d + r_v

        breakdown = RewardBreakdown(
            terminal_reward=float(r_term),
            potential_shaping=float(r_shape),
            faithfulness_improvement=float(r_f),
            graph_reliability_gain=float(r_g),
            information_gain=float(r_u),
            computation_penalty=float(r_c),
            redundancy_penalty=float(r_d),
            verification_penalty=float(r_v),
            total_reward=float(total_r),
        )

        return float(total_r), breakdown
