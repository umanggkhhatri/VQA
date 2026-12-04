"""
Stage J: Cross-Modal Visual Grounding Judge.

Evaluates intermediate reasoning nodes against visual pixel evidence:
- Visual Support V_u: Degree to which image pixels confirm the node's visual claim.
- Visual Contradiction C_u: Degree to which image pixels contradict or refute the claim.
- Answer Consistency c_i: Direct consistency between candidate answer and image/question context.
- Respects Rule 11: For text-only samples (e.g. MATH, image=None), visual scores are never fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image

from ..backbones.vlm import VLMClient, get_vlm_client, responder_verify
from ..backbones.llm import LLMClient
from ..core.types import GoTNode
from ..utils.text_norm import soft_match

logger = logging.getLogger("AMGoT-VQA.Verifier.CrossModal")


@dataclass
class VisualJudgement:
    """Represents cross-modal visual evaluation for a reasoning node."""
    node_id: str
    claim: str
    visual_support: float       # V_u \in [0.0, 1.0]
    visual_contradiction: float # C_u \in [0.0, 1.0]
    is_visual: bool = True
    reasoning: str = ""

    @property
    def V_u(self) -> float:
        return self.visual_support

    @property
    def C_u(self) -> float:
        return self.visual_contradiction

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "claim": self.claim,
            "visual_support": float(self.visual_support),
            "visual_contradiction": float(self.visual_contradiction),
            "is_visual": bool(self.is_visual),
            "reasoning": self.reasoning,
        }


class CrossModalVisualJudge:
    """
    Evaluates visual support V_u and contradiction C_u for reasoning nodes using VLM backbones.
    Includes robust fallbacks for offline testing and strictly honors text-only invariants.
    """

    def __init__(
        self,
        vlm_client: Optional[VLMClient] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self.vlm = vlm_client
        self.llm = llm_client

    def judge_node(
        self,
        node: GoTNode,
        image: Optional[Image.Image],
        question: str = "",
    ) -> VisualJudgement:
        """
        Evaluates visual support V_u and visual contradiction C_u for a node.
        Strictly enforces [0.0, 1.0] bounds without NaNs.
        """
        claim = node.evidence.strip() if node.evidence else node.hypothesis.strip()
        node_id = node.node_id

        # Rule 11 & Test 11: Text-only sample (e.g. MATH, image is None)
        # No visual evidence or visual score may be fabricated.
        if image is None:
            return VisualJudgement(
                node_id=node_id,
                claim=claim,
                visual_support=0.5,
                visual_contradiction=0.0,
                is_visual=False,
                reasoning="Text-only sample: visual verification skipped without fabrication.",
            )

        # Visual evaluation using VLM when real VLM client is provided
        if self.vlm is not None and not getattr(self.vlm, "mock", False):
            return self._vlm_judge(node_id, claim, image, question)

        # Heuristic visual evaluation for mock / unit testing without real VLM
        return self._heuristic_judge(node_id, claim, image, question, node)

    def judge_nodes(
        self,
        nodes: List[GoTNode],
        image: Optional[Image.Image],
        question: str = "",
    ) -> Dict[str, VisualJudgement]:
        """Judges a batch of nodes, returning a mapping node_id -> VisualJudgement."""
        return {n.node_id: self.judge_node(n, image, question) for n in nodes}

    def compute_answer_consistency(
        self,
        candidate: str,
        question: str,
        image: Optional[Image.Image],
        choices: Optional[List[str]] = None,
        precomputed_preds: Optional[List[Tuple[str, float]]] = None,
    ) -> float:
        """
        Computes direct answer-level visual/context consistency c_i in [0.0, 1.0].
        Reuses precomputed_preds when provided to avoid duplicate VLM beam searches.
        """
        cand_norm = candidate.strip().lower()
        if not cand_norm:
            return 0.0

        if image is None:
            # Text-only consistency via LLM when real LLM is attached, else safe choice prior
            if self.llm is not None and not getattr(self.llm, "mock", False) and question:
                scores = self._score_text_consistency([candidate], question)
                return float(scores.get(candidate, 0.5))
            if choices and cand_norm in [c.strip().lower() for c in choices]:
                return 1.0 / len(choices)
            return 0.5

        if self.vlm is not None:
            preds = (
                precomputed_preds
                if precomputed_preds is not None
                else self.vlm.generate(image, f"Question: {question}\nAnswer:", top_k=5)
            )
            score = responder_verify(candidate, preds)
            return max(0.0, min(1.0, float(score)))

        # Heuristic fallback only when no VLM client is attached (unit tests)
        if choices:
            norm_choices = [c.strip().lower() for c in choices]
            if cand_norm in norm_choices:
                return 1.0 / len(choices)

        return 0.5

    def _score_text_consistency(self, candidates: List[str], question: str) -> Dict[str, float]:
        """Scores text-only answer consistency using LLM in a single call (Rule 11 safe)."""
        import json

        opts = "\n".join(f"{i}: {c}" for i, c in enumerate(candidates))
        prompt = (
            f"Question: {question}\nCandidates:\n{opts}\n"
            "Rate how consistent and plausible each candidate index is as a solution (0.0 to 1.0).\n"
            'Output ONLY JSON mapping index to float score, e.g. {"0": 0.8, "1": 0.2}:'
        )
        raw = str(self.llm.complete(prompt, max_tokens=100, temperature=0.0) or "").strip()
        out = {c: 0.5 for c in candidates}
        m = re.search(r"\{.*?\}", raw, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    for i, c in enumerate(candidates):
                        val = obj.get(str(i), obj.get(i, obj.get(c)))
                        if val is not None:
                            try:
                                out[c] = max(0.0, min(1.0, float(val)))
                            except (TypeError, ValueError):
                                pass
            except Exception:
                pass
        return out

    def compute_batch_answer_consistency(
        self,
        candidates: List[str],
        question: str,
        image: Optional[Image.Image],
        choices: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Computes c_i for all candidates while calling VLM/LLM at most once per round."""
        if not candidates:
            return {}

        if image is None and self.llm is not None and not getattr(self.llm, "mock", False) and question:
            return self._score_text_consistency(candidates, question)

        cached_preds: Optional[List[Tuple[str, float]]] = None
        if image is not None and self.vlm is not None:
            cached_preds = self.vlm.generate(image, f"Question: {question}\nAnswer:", top_k=5)

        return {
            c: self.compute_answer_consistency(
                candidate=c,
                question=question,
                image=image,
                choices=choices,
                precomputed_preds=cached_preds,
            )
            for c in candidates
        }

    def _vlm_judge(
        self,
        node_id: str,
        claim: str,
        image: Image.Image,
        question: str,
    ) -> VisualJudgement:
        """Evaluates node claim against image pixels using real VLM."""
        # 1. Probe Visual Support V_u (single-line BLIP-2 compatible VQA prompt)
        support_prompt = f"Question: Does the image show or confirm that {claim}? Answer yes or no:"
        sup_preds = self.vlm.generate(image, support_prompt, top_k=2)
        v_u = 0.5
        for ans, prob in sup_preds:
            a_low = ans.lower().strip()
            if a_low.startswith("yes") or " yes" in a_low:
                v_u = max(v_u, float(prob))
            elif a_low.startswith("no") or " no" in a_low:
                v_u = min(v_u, 1.0 - float(prob))

        # 2. Probe Visual Contradiction C_u
        contra_prompt = f"Question: Does the image contradict or show the opposite of {claim}? Answer yes or no:"
        con_preds = self.vlm.generate(image, contra_prompt, top_k=2)
        c_u = 0.0
        for ans, prob in con_preds:
            a_low = ans.lower().strip()
            if a_low.startswith("yes") or " yes" in a_low:
                c_u = max(c_u, float(prob))
            elif a_low.startswith("no") or " no" in a_low:
                c_u = min(c_u, 1.0 - float(prob))

        v_u = max(0.0, min(1.0, float(v_u)))
        c_u = max(0.0, min(1.0, float(c_u)))

        return VisualJudgement(
            node_id=node_id,
            claim=claim,
            visual_support=v_u,
            visual_contradiction=c_u,
            is_visual=True,
            reasoning=f"VLM verification: V_u={v_u:.3f}, C_u={c_u:.3f}",
        )

    def _heuristic_judge(
        self,
        node_id: str,
        claim: str,
        image: Image.Image,
        question: str,
        node: GoTNode,
    ) -> VisualJudgement:
        """Deterministic heuristic judge for mock/offline testing."""
        claim_lower = claim.lower()

        # Check for explicit contradiction or hallucination keywords in claim
        contradiction_keywords = [
            "contradict", "not visible", "hallucination", "absent",
            "incorrectly", "unsupported", "disproven", "does not exist",
            "no such", "nowhere in image"
        ]
        if any(kw in claim_lower for kw in contradiction_keywords):
            return VisualJudgement(
                node_id=node_id,
                claim=claim,
                visual_support=0.05,
                visual_contradiction=0.95,
                is_visual=True,
                reasoning="Heuristic detected contradiction keywords in claim.",
            )

        # Image pixel color checking for color claims if image is a PIL Image
        if isinstance(image, Image.Image):
            try:
                w, h = image.size
                pixel = image.getpixel((w // 2, h // 2))
                if isinstance(pixel, (tuple, list)) and len(pixel) >= 3:
                    r, g, b = pixel[0], pixel[1], pixel[2]
                    # Check if claim mentions color
                    colors = {"red": r > g and r > b, "blue": b > r and b > g, "green": g > r and g > b}
                    for color, is_present in colors.items():
                        if color in claim_lower:
                            if is_present:
                                return VisualJudgement(
                                    node_id=node_id,
                                    claim=claim,
                                    visual_support=0.90,
                                    visual_contradiction=0.05,
                                    is_visual=True,
                                    reasoning=f"Visual pixel inspection confirmed color '{color}'.",
                                )
                            else:
                                return VisualJudgement(
                                    node_id=node_id,
                                    claim=claim,
                                    visual_support=0.10,
                                    visual_contradiction=0.85,
                                    is_visual=True,
                                    reasoning=f"Visual pixel inspection disproved color '{color}'.",
                                )
            except Exception:
                pass

        # Use node local support and reliability if available
        v_u = float(node.local_support) if hasattr(node, "local_support") else 0.70
        c_u = max(0.0, min(1.0, 1.0 - v_u if v_u < 0.4 else 0.05))

        return VisualJudgement(
            node_id=node_id,
            claim=claim,
            visual_support=max(0.0, min(1.0, v_u)),
            visual_contradiction=max(0.0, min(1.0, c_u)),
            is_visual=True,
            reasoning=f"Heuristic grounding: V_u={v_u:.3f}, C_u={c_u:.3f}",
        )

