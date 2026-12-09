"""
Stage M: Faithfulness-Aware Terminal Decision.

Selects the final answer at episode termination using log-space belief-faithfulness fusion
per RL_T.pdf Eq. (35):
  y* = argmax_i [ eta * log(p_{T,i} + eps) + (1 - eta) * m * log(F_i + eps) ]

where m = 1 for visual questions and m = 0 for text-only questions.

INVARIANTS:
- Jointly considers accumulated candidate belief p_T and cross-modal faithfulness F_i.
- Uses the final systematic faithfulness score already computed from Stage J.
- Applies deterministic answer normalization to the selected candidate text.
- For text-only samples (m=0), faithfulness is excluded from the fusion.
- Never crashes on zero beliefs or zero faithfulness (eps protection).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from typing import Any, Dict, List, Optional, Union
import numpy as np

from ..core.types import Candidate
from ..utils.text_norm import normalize_answer, normalize_math

logger = logging.getLogger("AMGoT-VQA.Pipeline.Terminal")


@dataclass
class TerminalDecision:
    """Represents the final answer decision and its component score breakdowns."""
    prediction: str
    normalized_prediction: str
    candidate_idx: int
    fused_score: float
    candidates: List[str]
    beliefs: List[float]
    faithfulness: List[float]
    fused_scores: List[float]
    eta: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction": self.prediction,
            "normalized_prediction": self.normalized_prediction,
            "candidate_idx": int(self.candidate_idx),
            "fused_score": float(self.fused_score),
            "eta": float(self.eta),
            "candidates": list(self.candidates),
            "beliefs": [float(b) for b in self.beliefs],
            "faithfulness": [float(f) for f in self.faithfulness],
            "fused_scores": [float(s) for s in self.fused_scores],
        }


def make_terminal_decision(
    candidates: List[Union[Candidate, str]],
    beliefs: List[float],
    faithfulness_scores: Dict[str, float],
    eta: float = 0.5,
    m: float = 1.0,
    eps: float = 1e-8,
) -> TerminalDecision:
    """
    Selects y* via log-space belief-faithfulness fusion per RL_T.pdf Eq. (35):
      score_i = eta * log(p_i + eps) + (1 - eta) * m * log(F_i + eps)
      y* = argmax_i score_i

    Args:
        candidates: List of candidate answers.
        beliefs: Candidate belief probabilities p_T.
        faithfulness_scores: Per-candidate faithfulness scores F_i.
        eta: Belief vs. faithfulness trade-off weight.
        m: Modality indicator (1.0 for visual questions, 0.0 for text-only).
        eps: Numerical stability constant.
    """
    if not candidates:
        return TerminalDecision(
            prediction="",
            normalized_prediction="",
            candidate_idx=-1,
            fused_score=0.0,
            candidates=[],
            beliefs=[],
            faithfulness=[],
            fused_scores=[],
            eta=eta,
        )

    cand_texts = [c.text if isinstance(c, Candidate) else str(c) for c in candidates]
    num_cands = len(cand_texts)

    p_arr = np.array(beliefs[:num_cands], dtype=np.float64) if beliefs else np.ones(num_cands) / num_cands
    if len(p_arr) < num_cands:
        pad = np.ones(num_cands - len(p_arr)) / num_cands
        p_arr = np.concatenate([p_arr, pad])

    f_arr = np.array([float(faithfulness_scores.get(c, 0.5)) for c in cand_texts], dtype=np.float64)

    # Log-space fusion per RL_T.pdf Eq. (35):
    # score_i = eta * log(p_i + eps) + (1 - eta) * m * log(F_i + eps)
    log_p = np.log(np.clip(p_arr, eps, 1.0))
    log_f = np.log(np.clip(f_arr, eps, 1.0))
    fused_scores = float(eta) * log_p + (1.0 - float(eta)) * float(m) * log_f

    best_idx = int(np.argmax(fused_scores))
    raw_pred = cand_texts[best_idx]

    # For text-only samples (m=0, e.g. MATH), use normalize_math() which preserves
    # math operators (+, -, ^, (), [], \, {, }). normalize_answer() strips all
    # punctuation and would mangle expressions like "\(x^3 + 2x^2\)" into "x3 2x2".
    if float(m) == 0.0:
        norm_pred = normalize_math(raw_pred)
    else:
        norm_pred = normalize_answer(raw_pred)

    return TerminalDecision(
        prediction=raw_pred,
        normalized_prediction=norm_pred,
        candidate_idx=best_idx,
        fused_score=float(fused_scores[best_idx]),
        candidates=cand_texts,
        beliefs=p_arr.tolist(),
        faithfulness=f_arr.tolist(),
        fused_scores=fused_scores.tolist(),
        eta=float(eta),
    )

