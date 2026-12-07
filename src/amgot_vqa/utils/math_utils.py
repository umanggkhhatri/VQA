"""
Shared mathematical utility functions for AMGoT-VQA.

Contains pure mathematical functions used across multiple modules to avoid
cross-package dependency inversions (e.g., got/ depending on pipeline/).
"""

from __future__ import annotations

from typing import List

import numpy as np


def softmax_stable(scores: List[float], tau: float = 0.3) -> List[float]:
    """
    Numerically stable softmax with temperature scaling: p = Softmax(s / tau).
    Guards against tau <= 0, overflows, and NaNs.
    """
    if not scores:
        return []

    # Guard temperature
    tau_safe = max(float(tau), 1e-4)

    # Convert to numpy array
    arr = np.array(scores, dtype=np.float64)

    # Check for NaN/Inf in inputs
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=-100.0)

    # Scale by temperature and subtract max for stability
    scaled = arr / tau_safe
    max_val = np.max(scaled)
    shifted = scaled - max_val

    # Exponentiate
    exp_arr = np.exp(shifted)
    sum_exp = np.sum(exp_arr)

    if sum_exp <= 0.0 or not np.isfinite(sum_exp):
        # Fallback to uniform distribution
        return [1.0 / len(scores)] * len(scores)

    probs = (exp_arr / sum_exp).tolist()
    # Normalize to strictly sum to 1.0
    total = sum(probs)
    return [p / total for p in probs]
