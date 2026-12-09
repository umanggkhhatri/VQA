"""
Stage L: Fixed-Dimensional Neural State Observation Encoder.

Assembles the comprehensive fixed-dimensional observation vector s_t in R^d:
- Standard 128-D representation:
    s_t = [v_multimodal, p_t, progress_t, g_got, f_faith, f_fail, B_t / B_0]
- RL_T.pdf Specification (483-D):
    s_t = [x_0 (256); p_t (8); g_t (128); F_t (8); h_t (64); u_t (10); m_t (9)] in R^483

INVARIANTS:
1. Guaranteed bounded values with no NaNs or Infs (sanitized via np.nan_to_num).
2. Gracefully handles empty GoT (t=0) and empty FailureMemory with zero-padded representations.
3. Explicit candidate-validity and modality indicators (m=1 for visual, m=0 for text-only).
4. Returns both a float32 numpy array and a strongly-typed ControllerState dataclass.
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
STATE_DIM_128: int = 128
STATE_DIM_483: int = 483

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
        self.embedder = embedder or get_embedder(mock=False)
        self.fixed_dim = fixed_dim
        self.max_budget = float(max_budget)
        self.fixed_k = fixed_k

        # Cache for static multimodal embedding x_0 (question + choices + image stats).
        # These are invariant within an episode and expensive to recompute (embedder
        # forward pass + image resize) on every step. Keyed on sample.id.
        self._x0_cache: Dict[str, np.ndarray] = {}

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
        round_t: int = 0,
        max_rounds: int = 5,
        candidates: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, ControllerState]:
        """
        Builds the complete fixed-dimensional observation vector s_t.
        Returns (s_t_array, controller_state_dataclass).
        """
        if self.fixed_dim == STATE_DIM_483:
            return self.encode_483(
                sample=sample,
                current_beliefs=current_beliefs,
                progress=progress,
                graph=graph,
                faithfulness_scores=faithfulness_scores,
                failure_memory=failure_memory,
                remaining_budget=remaining_budget,
                answer_consistency=answer_consistency,
                round_t=round_t,
                max_rounds=max_rounds,
                candidates=candidates,
            )

        # Standard 128-D layout (Phase 6 backward compatibility)
        v_multi = self._encode_multimodal(sample, dim=MULTIMODAL_DIM)
        beliefs = self._encode_beliefs(current_beliefs, k=self.fixed_k)
        progress_vec = progress.to_vector()
        g_got = self._encode_got(graph, dim=GRAPH_SUMMARY_DIM)
        f_faith = self._encode_faithfulness(faithfulness_scores, answer_consistency, dim=FAITHFULNESS_DIM)
        f_fail = self._encode_failures(failure_memory, dim=FAILURE_DIM)
        budget_frac = np.array(
            [max(0.0, min(1.0, float(remaining_budget / max(self.max_budget, 1e-4))))],
            dtype=np.float32,
        )

        parts = [v_multi, beliefs, progress_vec, g_got, f_faith, f_fail, budget_frac]
        raw_concat = np.concatenate(parts).astype(np.float32)

        if len(raw_concat) < self.fixed_dim:
            pad = np.zeros(self.fixed_dim - len(raw_concat), dtype=np.float32)
            s_t = np.concatenate([raw_concat, pad])
        else:
            s_t = raw_concat[: self.fixed_dim]

        s_t = np.nan_to_num(s_t, nan=0.0, posinf=1.0, neginf=-1.0)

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

    def encode_483(
        self,
        sample: Sample,
        current_beliefs: List[float],
        progress: ProgressState,
        graph: ReasoningGraph,
        faithfulness_scores: Optional[Dict[str, float]] = None,
        failure_memory: Optional[FailureMemory] = None,
        remaining_budget: float = 10.0,
        answer_consistency: float = 0.5,
        round_t: int = 0,
        max_rounds: int = 5,
        candidates: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, ControllerState]:
        """
        Builds the 483-dimensional state observation vector s_t conforming to RL_T.pdf Eq. (2)-(3):
          s_t = [x_0 (256); p_t (8); g_t (128); F_t (8); h_t (64); u_t (10); m_t (9)] in R^483
        """
        # 1. x_0 in R^256: Multimodal Question/Context Embedding (cached per episode)
        cache_key = sample.id if sample.id else str(id(sample))
        if cache_key in self._x0_cache:
            x_0 = self._x0_cache[cache_key]
        else:
            x_0 = self._encode_multimodal(sample, dim=256)
            self._x0_cache[cache_key] = x_0

        # 2. p_t in R^8: Candidate Beliefs (padded to 8)
        p_t = self._encode_beliefs(current_beliefs, k=8)

        # 3. g_t in R^128: Graph-of-Thought Representation
        g_t = self._encode_got(graph, dim=128)

        # 4. F_t in R^8: Faithfulness Scores (padded to 8) + answer_consistency
        F_t = np.zeros(8, dtype=np.float32)
        F_t[0] = float(np.clip(answer_consistency, 0.0, 1.0))
        if faithfulness_scores:
            cand_list = candidates or list(faithfulness_scores.keys())
            for i, c in enumerate(cand_list[:7]):
                F_t[i + 1] = float(np.clip(faithfulness_scores.get(c, 0.5), 0.0, 1.0))

        # 5. h_t in R^64: Failure Memory Representation
        h_t = self._encode_failures(failure_memory, dim=64)

        # 6. u_t in R^10: Uncertainty, Progress, and Budget Indicators
        u_t = np.zeros(10, dtype=np.float32)
        u_t[0] = float(progress.U)
        u_t[1] = float(progress.Delta)
        u_t[2] = float(progress.Gamma)
        u_t[3] = float(np.clip(progress.IG, -1.0, 1.0))
        u_t[4] = float(progress.D)
        u_t[5] = float(progress.chi)
        u_t[6] = max(0.0, min(1.0, float(remaining_budget / max(self.max_budget, 1e-4))))
        u_t[7] = min(1.0, float(round_t) / float(max(1, max_rounds)))
        u_t[8] = min(1.0, float(len(graph.nodes())) / 10.0)
        u_t[9] = min(1.0, float(len(graph.edges())) / 20.0)

        # 7. m_t in R^9: Candidate Validity (8 bits) + Modality Indicator (1 bit)
        m_t = np.zeros(9, dtype=np.float32)
        num_cands = len(candidates) if candidates else len(current_beliefs)
        for i in range(min(num_cands, 8)):
            m_t[i] = 1.0
        # Modality indicator: 1 if visual image present, 0 for text-only
        m_t[8] = 1.0 if (sample.image is not None) else 0.0

        parts = [x_0, p_t, g_t, F_t, h_t, u_t, m_t]
        s_t = np.concatenate(parts).astype(np.float32)
        s_t = np.nan_to_num(s_t, nan=0.0, posinf=1.0, neginf=-1.0)

        cs = ControllerState(
            multimodal_summary=x_0[:64].tolist(),
            beliefs=p_t[:5].tolist(),
            progress=progress.to_dict(),
            graph_summary=g_t[:16].tolist(),
            faithfulness=F_t.tolist(),
            failures=h_t[:8].tolist(),
            budget=float(u_t[6]),
        )

        return s_t, cs

    def _encode_multimodal(self, sample: Sample, dim: int = 64) -> np.ndarray:
        """Encodes question, optional choices, and lightweight visual image statistics into dim."""
        vec = np.zeros(dim, dtype=np.float32)
        q_text = sample.question or ""
        q_emb = np.asarray(self.embedder.embed(q_text), dtype=np.float32).flatten()

        has_image = sample.image is not None
        vis_reserve = 8 if dim >= 32 else 0
        text_budget = dim - vis_reserve

        if dim >= 128 and sample.choices:
            q_slots = max(32, int(text_budget * 0.75))
            c_slots = text_budget - q_slots
            vec[: min(q_slots, len(q_emb))] = q_emb[: min(q_slots, len(q_emb))]
            choices_str = " | ".join(str(c) for c in sample.choices[:6])
            c_emb = np.asarray(self.embedder.embed(choices_str), dtype=np.float32).flatten()
            vec[q_slots : q_slots + min(c_slots, len(c_emb))] = c_emb[: min(c_slots, len(c_emb))]
        else:
            vec[: min(text_budget, len(q_emb))] = q_emb[: min(text_budget, len(q_emb))]

        if has_image and vis_reserve == 8:
            try:
                from PIL import Image

                img = sample.image
                if not isinstance(img, Image.Image) and hasattr(img, "convert"):
                    img = img.convert("RGB")
                if isinstance(img, Image.Image):
                    rgb = img.convert("RGB")
                    w, h = rgb.size
                    thumb = np.asarray(rgb.resize((32, 32)), dtype=np.float32) / 255.0
                    means = thumb.mean(axis=(0, 1))
                    stds = thumb.std(axis=(0, 1))
                    vis_feats = np.array(
                        [
                            means[0],
                            means[1],
                            means[2],
                            stds[0],
                            stds[1],
                            stds[2],
                            min(1.0, float(w) / 1024.0),
                            min(1.0, float(h) / 1024.0),
                        ],
                        dtype=np.float32,
                    )
                    vec[dim - 8 : dim] = vis_feats
            except Exception:
                pass

        return vec

    def _encode_beliefs(self, beliefs: List[float], k: int = 5) -> np.ndarray:
        """Encodes candidate beliefs into k-dimensional array."""
        b = np.zeros(k, dtype=np.float32)
        if beliefs:
            n = min(len(beliefs), k)
            b[:n] = np.array(beliefs[:n], dtype=np.float32)
        return b

    def _encode_got(self, graph: ReasoningGraph, dim: int = 16) -> np.ndarray:
        """Encodes graph topology, relation distribution, reliabilities, and pooled node semantics."""
        vec = np.zeros(dim, dtype=np.float32)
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

        if num_edges > 0:
            rel_counts = {"SUP": 0, "CON": 0, "REF": 0}
            for e in edges:
                if e.relation in rel_counts:
                    rel_counts[e.relation] += 1
            vec[6] = float(rel_counts["SUP"]) / float(num_edges)
            vec[7] = float(rel_counts["CON"]) / float(num_edges)
            vec[8] = float(rel_counts["REF"]) / float(num_edges)

        vec[9] = float(2 * num_edges) / float(max(num_nodes, 1))

        # For rich 483-D graph slice (dim > 16), pool reliability-weighted node claim embeddings
        if dim > 16 and nodes:
            rem = dim - 16
            node_texts = [str(n.evidence or n.hypothesis or "") for n in nodes[:10] if (n.evidence or n.hypothesis)]
            if node_texts:
                embs = np.asarray(self.embedder.embed(node_texts), dtype=np.float32)
                if embs.ndim == 1:
                    embs = embs.reshape(1, -1)
                weights = np.array(
                    [max(0.05, float(n.reliability)) for n in nodes[: len(node_texts)]],
                    dtype=np.float32,
                )
                weights = weights / np.sum(weights)
                pooled = np.sum(embs * weights[:, None], axis=0)
                take = min(rem, pooled.shape[0])
                vec[16 : 16 + take] = pooled[:take]
            # Distinct candidates covered by GoT in vec[10]
            unique_cands = len({str(n.candidate) for n in nodes if n.candidate})
            vec[10] = min(1.0, float(unique_cands) / 5.0)

        return vec

    def _encode_faithfulness(
        self,
        faithfulness_scores: Optional[Dict[str, float]],
        answer_consistency: float,
        dim: int = 8,
    ) -> np.ndarray:
        """Encodes candidate faithfulness and answer consistency into dim."""
        vec = np.zeros(dim, dtype=np.float32)
        vec[0] = float(np.clip(answer_consistency, 0.0, 1.0))

        if faithfulness_scores:
            scores = list(faithfulness_scores.values())
            for i in range(min(len(scores), dim - 3)):
                vec[1 + i] = float(np.clip(scores[i], 0.0, 1.0))
            if len(vec) > 6:
                vec[6] = float(np.mean(scores))
            if len(vec) > 7:
                vec[7] = float(np.min(scores))

        return vec

    def _encode_failures(self, failure_memory: Optional[FailureMemory], dim: int = 8) -> np.ndarray:
        """Encodes failure memory diagnostics and semantic failure embeddings into dim."""
        vec = np.zeros(dim, dtype=np.float32)
        if failure_memory is None or not failure_memory.has_failures():
            return vec

        summary = failure_memory.summary()
        vec[0] = min(1.0, float(summary["total_records"]) / 10.0)
        vec[1] = min(1.0, float(summary["redundant_issues"]) / 5.0)
        vec[2] = min(1.0, float(summary["verifier_failure_records"]) / 5.0)
        vec[3] = min(1.0, float(summary["total_failure_descriptors"]) / 10.0)
        vec[4] = 1.0

        recent = failure_memory.get_recent_failures(k=3)
        has_contra = any(
            d.get("failure_type") == "visual_contradiction"
            for r in recent for d in r.descriptors
        )
        vec[5] = 1.0 if has_contra else 0.0

        if dim > 8 and recent:
            fail_texts = []
            for r in recent:
                if r.issue:
                    fail_texts.append(f"{r.action}: {r.issue}")
                for d in r.descriptors[:2]:
                    if isinstance(d, dict) and d.get("claim"):
                        fail_texts.append(str(d["claim"]))
            if fail_texts:
                embs = np.asarray(self.embedder.embed(fail_texts[:4]), dtype=np.float32)
                if embs.ndim == 1:
                    embs = embs.reshape(1, -1)
                pooled = np.mean(embs, axis=0)
                take = min(dim - 8, pooled.shape[0])
                vec[8 : 8 + take] = pooled[:take]

        return vec
