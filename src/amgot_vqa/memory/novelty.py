"""
Stage F: Novelty-Aware Knowledge Admission Gate for AMGoT-VQA.

Compares incoming investigated issues against the explicit issue history R_t using
dense sentence embeddings and cosine similarity:
- D = max_{r in R_t} cos(e_issue, e_r): Novelty / redundancy score (D = 0 if R_t is empty).
- relevance = cos(e_issue, e_question): Task relevance against the primary question.
- chi = I(D < tau_d and relevance >= tau_r): Admission indicator.
- chi = 1 -> Admit to Graph-of-Thought (expand reasoning graph).
- chi = 0 -> Reject from Graph-of-Thought (do not grow graph; evidence remains in MVKB).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..backbones.embedder import SentenceEmbedder, cos, get_embedder

logger = logging.getLogger("AMGoT-VQA.Novelty")


@dataclass
class NoveltyResult:
    """Output metrics of the Novelty Admission Gate (Stage F)."""
    D: float           # Max cosine similarity against prior issue history R_t
    chi: int           # 1 if admitted to GoT, 0 if rejected as redundant/irrelevant
    relevance: float   # Cosine similarity between issue and question
    is_admitted: bool  # Convenience boolean (chi == 1)
    matched_prior_issue: Optional[str] = None  # Most similar historical issue if R_t non-empty

    def to_dict(self) -> Dict[str, Any]:
        return {
            "D": float(self.D),
            "chi": int(self.chi),
            "relevance": float(self.relevance),
            "is_admitted": bool(self.is_admitted),
            "matched_prior_issue": self.matched_prior_issue,
        }


class NoveltyGate:
    """
    Novelty-Aware Knowledge Admission Gate.
    Maintains an explicit issue history R_t and filters incoming issues before graph expansion.
    """

    def __init__(
        self,
        tau_d: float = 0.75,
        tau_r: float = 0.30,
        embedder: Optional[SentenceEmbedder] = None,
    ):
        self.tau_d = tau_d
        self.tau_r = tau_r
        self.embedder = embedder or get_embedder(mock=False)
        self.issue_history: List[str] = []
        self._history_embeddings: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clears issue history for a new question / episode."""
        self.issue_history.clear()
        self._history_embeddings = None

    def evaluate(self, issue: str, question: str) -> NoveltyResult:
        """
        Evaluates an issue against prior issue history R_t and question relevance.
        Computes D, relevance, and chi indicator.
        Does NOT automatically add the issue to history (call add_issue if admitted).
        """
        issue_clean = issue.strip()
        question_clean = question.strip()

        if not issue_clean:
            return NoveltyResult(D=0.0, chi=0, relevance=0.0, is_admitted=False)

        # 1. Compute issue and question embeddings
        texts = [issue_clean, question_clean] if question_clean else [issue_clean]
        emb_matrix = self.embedder.embed(texts)
        issue_emb = emb_matrix[0:1]  # shape (1, d)

        # Task relevance against question
        if question_clean:
            q_emb = emb_matrix[1:2]
            relevance = float(cos(issue_emb, q_emb))
            relevance = max(0.0, min(1.0, relevance))
        else:
            relevance = 1.0

        # 2. Compare against issue history R_t only
        if not self.issue_history or self._history_embeddings is None or len(self._history_embeddings) == 0:
            # Rule: If no previous issues, set redundancy contribution D = 0.0
            D = 0.0
            matched_issue = None
        else:
            # Vectorized cosine similarity: issue_emb (1, d) vs history (N, d)
            # cos() is a scalar utility — use matrix dot product for batch comparison
            ie = issue_emb.flatten().astype(np.float32)          # (d,)
            he = self._history_embeddings.astype(np.float32)     # (N, d)
            norm_ie = np.linalg.norm(ie)
            norms_he = np.linalg.norm(he, axis=1)                # (N,)
            if norm_ie < 1e-12:
                sims = np.zeros(len(he), dtype=np.float32)
            else:
                dots = he @ ie                                   # (N,)
                denoms = norm_ie * norms_he
                denoms = np.where(denoms < 1e-12, 1.0, denoms)
                sims = np.clip(dots / denoms, -1.0, 1.0)
            max_idx = int(np.argmax(sims))
            D = float(sims[max_idx])
            matched_issue = self.issue_history[max_idx]
            D = max(0.0, min(1.0, D))

        # 3. Admission decision: chi = I(D < tau_d and relevance > tau_r)
        is_admitted = (D < self.tau_d) and (relevance > self.tau_r)
        chi = 1 if is_admitted else 0

        logger.debug(
            f"NoveltyGate: issue='{issue_clean[:40]}...' | D={D:.4f} (tau={self.tau_d}) | "
            f"rel={relevance:.4f} (tau={self.tau_r}) -> chi={chi}"
        )

        return NoveltyResult(
            D=D,
            chi=chi,
            relevance=relevance,
            is_admitted=is_admitted,
            matched_prior_issue=matched_issue,
        )

    def add_issue(self, issue: str) -> None:
        """Appends an explored issue to the issue history R_t."""
        issue_clean = issue.strip()
        if not issue_clean:
            return

        self.issue_history.append(issue_clean)
        new_emb = self.embedder.embed(issue_clean)  # shape (1, d)

        if self._history_embeddings is None or len(self._history_embeddings) == 0:
            self._history_embeddings = new_emb
        else:
            self._history_embeddings = np.vstack([self._history_embeddings, new_emb])

    def __len__(self) -> int:
        return len(self.issue_history)

