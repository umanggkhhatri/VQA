"""
Stage I: Reasoning Progress and Uncertainty Indicator Computation.

Calculates key deliberation progress metrics:
- Normalized Shannon Entropy: U_t = -sum(p_i * log(p_i + eps)) / log(max(K, 2))
- Top-2 Margin: Delta_t = p_{(1)} - p_{(2)} in [0, 1]
- Inter-Round Belief Shift: Gamma_t = 0.5 * sum(|p_t - p_{t-1}|) in [0, 1]
- Information Gain: IG_t = U_{t-1} - U_t (positive means uncertainty reduced)
- Novelty metrics: D (distance), chi (admission flag)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class ProgressState:
    """Represents deliberation progress and uncertainty indicators."""
    U: float = 1.0       # Normalized entropy in [0, 1]
    Delta: float = 0.0   # Top-2 probability margin in [0, 1]
    Gamma: float = 0.0   # Inter-round belief variation in [0, 1]
    IG: float = 0.0      # Information gain (U_{t-1} - U_t)
    D: float = 0.0       # Novelty distance to prior issues
    chi: int = 1         # Novelty gate admission flag (1 = admitted, 0 = rejected)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "U": float(self.U),
            "Delta": float(self.Delta),
            "Gamma": float(self.Gamma),
            "IG": float(self.IG),
            "D": float(self.D),
            "chi": int(self.chi),
        }

    def to_vector(self) -> np.ndarray:
        return np.array([self.U, self.Delta, self.Gamma, self.IG, self.D, float(self.chi)], dtype=np.float32)


def compute_normalized_entropy(probs: List[float], eps: float = 1e-12) -> float:
    """
    Computes normalized Shannon entropy U in [0, 1].
    U = -sum(p_i * log(p_i + eps)) / log(max(K, 2))
    """
    if not probs:
        return 1.0
    p = np.array(probs, dtype=np.float64)
    p = np.clip(p, eps, 1.0)
    total = np.sum(p)
    if total > 0:
        p = p / total

    k = len(probs)
    denom = math.log(max(k, 2))
    raw_entropy = -np.sum(p * np.log(p))
    norm_entropy = float(raw_entropy / denom)
    return max(0.0, min(1.0, norm_entropy))


def compute_top2_margin(probs: List[float]) -> float:
    """
    Computes top-2 probability margin Delta = p_{(1)} - p_{(2)} in [0, 1].
    """
    if not probs:
        return 0.0
    if len(probs) == 1:
        return float(probs[0])

    sorted_p = sorted(probs, reverse=True)
    margin = float(sorted_p[0] - sorted_p[1])
    return max(0.0, min(1.0, margin))


def compute_belief_shift(p_curr: List[float], p_prev: Optional[List[float]]) -> float:
    """
    Computes total variation belief shift Gamma in [0, 1].
    Gamma = 0.5 * sum(|p_t - p_{t-1}|)
    """
    if p_prev is None or not p_curr or not p_prev or len(p_curr) != len(p_prev):
        return 0.0

    shift = 0.5 * float(np.sum(np.abs(np.array(p_curr) - np.array(p_prev))))
    return max(0.0, min(1.0, shift))


def compute_progress(
    current_beliefs: List[float],
    prior_beliefs: Optional[List[float]] = None,
    prior_entropy: Optional[float] = None,
    novelty_D: float = 0.0,
    novelty_chi: int = 1,
) -> ProgressState:
    """
    Full progress computation after belief update.
    Information Gain IG = U_{t-1} - U_t.
    """
    u_curr = compute_normalized_entropy(current_beliefs)
    delta_curr = compute_top2_margin(current_beliefs)
    gamma_curr = compute_belief_shift(current_beliefs, prior_beliefs)

    if prior_entropy is not None:
        ig_curr = float(prior_entropy - u_curr)
    elif prior_beliefs is not None:
        u_prev = compute_normalized_entropy(prior_beliefs)
        ig_curr = float(u_prev - u_curr)
    else:
        ig_curr = 0.0

    return ProgressState(
        U=u_curr,
        Delta=delta_curr,
        Gamma=gamma_curr,
        IG=ig_curr,
        D=float(novelty_D),
        chi=int(novelty_chi),
    )

