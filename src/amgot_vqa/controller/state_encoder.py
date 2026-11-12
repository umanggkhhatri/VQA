"""
Stage L: Fixed-Dimensional Neural State Observation Encoder.

Assembles the comprehensive fixed-dimensional observation vector s_t in R^d:
  s_t = [v_multimodal, p_t, progress_t, g_got, f_faith, f_fail, B_t / B_0]

INVARIANTS:
- Strictly fixed output dimensionality d (default 128) regardless of sample or round.
- Gracefully handles empty GoT (t=0) and empty FailureMemory with zero-padded representations.
- Guarantees bounded values with no NaNs or Infs.
- Returns both a float32 numpy array for RL policy and a typed ControllerState dataclass.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from ..backbones.embedder import SentenceEmbedder, get_embedder
from ..core.types import ControllerState, GoTNode, Sample
from ..got.graph import ReasoningGraph
from ..memory.failure_memory import FailureMemory
from .progress import ProgressState

logger = logging.getLogger("AMGoT-VQA.Controller.StateEncoder")

FIXED_STATE_DIM: int = 128
FIXED_K: int = 5
MULTIMODAL_DIM: int = 64
GRAPH_SUMMARY_DIM: int = 16
FAITHFULNESS_DIM: int = 8
FAILURE_DIM: int = 8


class StateEncoder:
    """Encodes variable-size deliberation state into fixed-dim vector s_t in R^d."""

    def __init__(
        self,
        embedder: Optional[SentenceEmbedder] = None,
        fixed_dim: int = FIXED_STATE_DIM,
        max_budget: float = 10.0,
        fixed_k: int = FIXED_K,
    ):
        self.embedder = embedder or get_embedder(mock=True)
        self.fixed_dim = fixed_dim
        self.max_budget = float(max_budget)
        self.fixed_k = fixed_k

    def encode(
        self,
        sample: Sample,
        current_beliefs: List[float],
        progress: ProgressState,
        graph: ReasoningGraph,
        faithfulness_scores: Optional[Dict[str, float]] = None,
        failure_memory: Optional[FailureMemory] = None,
        remaining_budget: float = 10.0,
        answer_consistency: float = 0.5,
    ) -> Tuple[np.ndarray, ControllerState]:
        """
        Builds the complete fixed-dimensional observation vector s_t.
        Returns (s_t_array, controller_state_dataclass).
        """
        # 1. Multimodal / Question Summary (64-D)
        v_multi = self._encode_multimodal(sample)

        # 2. Candidate Beliefs (fixed_k = 5)
        beliefs = self._encode_beliefs(current_beliefs)

        # 3. Progress Indicators (6-D)
        progress_vec = progress.to_vector()  # [U, Delta, Gamma, IG, D, chi]

        # 4. Graph-of-Thought Readout (16-D)
        g_got = self._encode_got(graph)

        # 5. Faithfulness Readout (8-D)
        f_faith = self._encode_faithfulness(faithfulness_scores, answer_consistency)

        # 6. Failure Memory Readout (8-D)
        f_fail = self._encode_failures(failure_memory)

        # 7. Budget Fraction (1-D)
        budget_frac = np.array([max(0.0, min(1.0, float(remaining_budget / max(self.max_budget, 1e-4))))], dtype=np.float32)

        # Concatenate components
        parts = [v_multi, beliefs, progress_vec, g_got, f_faith, f_fail, budget_frac]
        raw_concat = np.concatenate(parts).astype(np.float32)

        # Ensure exact fixed dimensionality
        if len(raw_concat) < self.fixed_dim:
            pad = np.zeros(self.fixed_dim - len(raw_concat), dtype=np.float32)
            s_t = np.concatenate([raw_concat, pad])
        else:
            s_t = raw_concat[:self.fixed_dim]

        # Clean NaN/Inf safety
        s_t = np.nan_to_num(s_t, nan=0.0, posinf=1.0, neginf=-1.0)

        # Construct strongly-typed ControllerState
        cs = ControllerState(
            multimodal_summary=v_multi.tolist(),
            beliefs=beliefs.tolist(),
            progress=progress.to_dict(),
            graph_summary=g_got.tolist(),
            faithfulness=f_faith.tolist(),
            failures=f_fail.tolist(),
            budget=float(budget_frac[0]),
        )

        return s_t, cs

    def _encode_multimodal(self, sample: Sample) -> np.ndarray:
        """Projects sample question text to MULTIMODAL_DIM (64-D)."""
        text = sample.question or ""
        try:
            emb = self.embedder.embed(text)
            flat = np.asarray(emb, dtype=np.float32).flatten()
            if len(flat) >= MULTIMODAL_DIM:
                return flat[:MULTIMODAL_DIM]
            pad = np.zeros(MULTIMODAL_DIM - len(flat), dtype=np.float32)
            return np.concatenate([flat, pad])
        except Exception as e:
            logger.debug(f"StateEncoder embedder error: {e}")
            return np.zeros(MULTIMODAL_DIM, dtype=np.float32)

    def _encode_beliefs(self, beliefs: List[float]) -> np.ndarray:
        """Encodes candidate beliefs into fixed_k dimensional array."""
        b = np.zeros(self.fixed_k, dtype=np.float32)
        if beliefs:
            n = min(len(beliefs), self.fixed_k)
            b[:n] = np.array(beliefs[:n], dtype=np.float32)
        return b

    def _encode_got(self, graph: ReasoningGraph) -> np.ndarray:
        """Encodes graph topology, relation distribution, and reliabilities into 16-D."""
        vec = np.zeros(GRAPH_SUMMARY_DIM, dtype=np.float32)
        if graph.is_empty():
            return vec

        nodes = graph.nodes()
        num_nodes = len(nodes)
        edges = graph.edges()
        num_edges = len(edges)

        reliabilities = [n.reliability for n in nodes]
        local_supports = [n.local_support for n in nodes]

        vec[0] = min(1.0, float(num_nodes) / 10.0)
        vec[1] = min(1.0, float(num_edges) / 20.0)
        vec[2] = float(np.mean(reliabilities)) if reliabilities else 0.5
        vec[3] = float(np.min(reliabilities)) if reliabilities else 0.0
        vec[4] = float(np.max(reliabilities)) if reliabilities else 1.0
        vec[5] = float(np.mean(local_supports)) if local_supports else 0.5

        # Relation distribution (SUP, CON, REF, IND)
        if num_edges > 0:
            rel_counts = {"SUP": 0, "CON": 0, "REF": 0}
            for e in edges:
                if e.relation in rel_counts:
                    rel_counts[e.relation] += 1
            vec[6] = float(rel_counts["SUP"]) / float(num_edges)
            vec[7] = float(rel_counts["CON"]) / float(num_edges)
            vec[8] = float(rel_counts["REF"]) / float(num_edges)

        # Average degree
        vec[9] = float(2 * num_edges) / float(max(num_nodes, 1))

        return vec

    def _encode_faithfulness(
        self,
        faithfulness_scores: Optional[Dict[str, float]],
        answer_consistency: float,
    ) -> np.ndarray:
        """Encodes candidate faithfulness and answer consistency into 8-D."""
        vec = np.zeros(FAITHFULNESS_DIM, dtype=np.float32)
        vec[0] = float(np.clip(answer_consistency, 0.0, 1.0))

        if faithfulness_scores:
            # First fixed_k scores for candidates
            scores = list(faithfulness_scores.values())
            for i in range(min(len(scores), 5)):
                vec[1 + i] = float(np.clip(scores[i], 0.0, 1.0))
            vec[6] = float(np.mean(scores))
            vec[7] = float(np.min(scores))

        return vec

    def _encode_failures(self, failure_memory: Optional[FailureMemory]) -> np.ndarray:
        """Encodes failure memory diagnostics into 8-D."""
        vec = np.zeros(FAILURE_DIM, dtype=np.float32)
        if failure_memory is None or not failure_memory.has_failures():
            return vec

        summary = failure_memory.summary()
        vec[0] = min(1.0, float(summary["total_records"]) / 10.0)
        vec[1] = min(1.0, float(summary["redundant_issues"]) / 5.0)
        vec[2] = min(1.0, float(summary["verifier_failure_records"]) / 5.0)
        vec[3] = min(1.0, float(summary["total_failure_descriptors"]) / 10.0)
        vec[4] = 1.0  # Has failures flag

        # Recent failure descriptors check
        recent = failure_memory.get_recent_failures(k=3)
        has_contra = any(
            d.get("failure_type") == "visual_contradiction"
            for r in recent for d in r.descriptors
        )
        vec[5] = 1.0 if has_contra else 0.0

        return vec

