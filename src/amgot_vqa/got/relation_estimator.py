"""
Stage G: Semantic Relation Estimator for Graph-of-Thought (GoT).

Estimates semantic and evidential relationships between GoT reasoning nodes:
- Relation Classes:
  1. SUP: Support (signed weight = +1.0)
  2. CON: Contradiction (signed weight = -1.0)
  3. REF: Refinement (signed weight = +lambda_r, default +0.5)
  4. IND: Independent (signed weight = 0.0, no edge created)
Enforces minimum confidence thresholding and caps pairwise comparisons to prevent
quadratic graph explosion (O(N^2)).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from ..core.types import GoTEdge, GoTNode, RelationType

logger = logging.getLogger("AMGoT-VQA.RelationEstimator")


@dataclass
class RelationResult:
    """Output of the semantic relation classifier."""
    relation: str                   # "SUP", "CON", "REF", "IND"
    confidence: float               # Confidence in [0.0, 1.0]
    signed_weight: float            # +1.0, -1.0, +lambda_r, 0.0
    distribution: Dict[str, float]  # Normalized probabilities over {SUP, CON, REF, IND}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relation": self.relation,
            "confidence": float(self.confidence),
            "signed_weight": float(self.signed_weight),
            "distribution": self.distribution,
        }


class RelationEstimator:
    """
    Semantic Relation Classifier.
    Predicts typed relations and signed weights between pairs of GoT nodes.
    """

    def __init__(
        self,
        lambda_r: float = 0.5,
        min_relation_conf: float = 0.5,
        max_comparison_pairs: int = 10,
        llm_client: Optional[Any] = None,
    ):
        self.lambda_r = lambda_r
        self.min_relation_conf = min_relation_conf
        self.max_comparison_pairs = max_comparison_pairs
        self.llm_client = llm_client

    def get_signed_weight(self, relation: str) -> float:
        """Returns the signed numerical weight for a relation type."""
        rel_norm = relation.upper().strip()
        if rel_norm == RelationType.SUP.value:
            return 1.0
        elif rel_norm == RelationType.CON.value:
            return -1.0
        elif rel_norm == RelationType.REF.value:
            return float(self.lambda_r)
        return 0.0

    def estimate_relation(self, node_a: GoTNode, node_b: GoTNode) -> RelationResult:
        """
        Estimates the directed relationship: node_a (src) -> node_b (dst).
        Returns RelationResult containing relation type, confidence, signed weight, and distribution.
        """
        # 1. LLM-based estimation if client provided
        if self.llm_client is not None:
            res = self._estimate_with_llm(node_a, node_b)
            if res is not None:
                return res
            if not getattr(self.llm_client, "mock", False):
                raise RuntimeError(
                    f"LLM relation estimation returned unparseable output for nodes "
                    f"'{node_a.node_id}' -> '{node_b.node_id}'."
                )

        # 2. Deterministic rule-based estimator (used when llm_client is None or mock)
        return self._estimate_heuristic(node_a, node_b)

    def _estimate_with_llm(self, node_a: GoTNode, node_b: GoTNode) -> Optional[RelationResult]:
        """Queries LLM for structured relation classification."""
        prompt = (
            "Analyze the relationship from Claim A to Claim B in a reasoning graph:\n"
            f"Claim A: \"{node_a.evidence or node_a.hypothesis}\" (Candidate: {node_a.candidate})\n"
            f"Claim B: \"{node_b.evidence or node_b.hypothesis}\" (Candidate: {node_b.candidate})\n\n"
            "Classify the relationship into one of 4 types:\n"
            "- SUP: Claim A supports / reinforces Claim B\n"
            "- CON: Claim A directly contradicts / weakens Claim B\n"
            "- REF: Claim A refines / provides more specific detail for Claim B\n"
            "- IND: Claim A and Claim B are independent or unrelated\n\n"
            "Return ONLY a single-line valid JSON object with double quotes, "
            "e.g. {\"relation\": \"SUP\", \"confidence\": 0.85}:"
        )
        resp = self.llm_client.complete(prompt, max_tokens=80, temperature=0.0)
        if not resp:
            return None

        data: Optional[Dict[str, Any]] = None
        # 1. Inspect candidate {...} blocks containing "relation", avoiding LaTeX braces like {2}
        for candidate_blob in re.findall(r"\{[^{}]+\}", resp, re.DOTALL):
            if "relation" not in candidate_blob.lower():
                continue
            try:
                parsed = json.loads(candidate_blob)
                if isinstance(parsed, dict):
                    data = parsed
                    break
            except Exception:
                try:
                    parsed = ast.literal_eval(candidate_blob)
                    if isinstance(parsed, dict):
                        data = parsed
                        break
                except Exception:
                    continue

        # 2. Fallback regex extraction for truncated JSON or bare relation tags
        if data is None:
            m_rel = re.search(
                r'["\']?relation["\']?\s*:\s*["\']?(SUP|CON|REF|IND)\b',
                resp,
                re.IGNORECASE,
            )
            if m_rel is None:
                m_rel = re.search(r"\b(SUP|CON|REF|IND)\b", resp)
            if m_rel is None:
                return None

            m_conf = re.search(
                r'["\']?confidence["\']?\s*:\s*(1(?:\.0+)?|0(?:\.\d+)?)',
                resp,
                re.IGNORECASE,
            )
            data = {
                "relation": m_rel.group(1).upper(),
                "confidence": float(m_conf.group(1)) if m_conf else 0.8,
            }

        rel_str = str(data.get("relation", "IND")).upper().strip()
        if rel_str not in ("SUP", "CON", "REF", "IND"):
            rel_str = "IND"

        try:
            conf = float(data.get("confidence", 0.8))
        except (TypeError, ValueError):
            conf = 0.8
        conf = max(0.0, min(1.0, conf))

        # Check minimum confidence threshold
        if conf < self.min_relation_conf:
            rel_str = "IND"

        weight = self.get_signed_weight(rel_str)
        dist = {k: (conf if k == rel_str else (1.0 - conf) / 3.0) for k in ("SUP", "CON", "REF", "IND")}

        return RelationResult(
            relation=rel_str,
            confidence=conf,
            signed_weight=weight,
            distribution=dist,
        )

    def _estimate_heuristic(self, node_a: GoTNode, node_b: GoTNode) -> RelationResult:
        """Deterministic heuristic classifier based on candidate alignment and evidence semantics."""
        cand_a = node_a.candidate.strip().lower()
        cand_b = node_b.candidate.strip().lower()
        text_a = (node_a.evidence or node_a.hypothesis).strip().lower()
        text_b = (node_b.evidence or node_b.hypothesis).strip().lower()

        # Check for contradiction words between claims
        negation_terms = ["not", "never", "opposite", "unlike", "instead", "contradicts", "false"]
        has_negation = any(neg in text_a for neg in negation_terms) or any(neg in text_b for neg in negation_terms)

        # Case 1: Competing candidates
        if cand_a and cand_b and cand_a != cand_b:
            # Only classify as CON when there is explicit contradictory evidence
            # (negation keywords found AND evidence references the other candidate).
            # Otherwise, cross-candidate evidence is Independent by default.
            has_cross_ref = cand_b in text_a or cand_a in text_b
            if has_negation and has_cross_ref:
                rel = RelationType.CON.value
                conf = 0.85
            elif has_negation or has_cross_ref:
                # Mild contradiction: negation present OR cross-reference, but not both
                rel = RelationType.CON.value
                conf = 0.65
            else:
                # No explicit contradiction signal -> independent evidence
                rel = RelationType.IND.value
                conf = 0.55
        # Case 2: Same candidate
        elif cand_a and cand_b and cand_a == cand_b:
            # Check for refinement
            refine_terms = ["detailed", "specifically", "refine", "attribute", "sub", "pattern"]
            if any(term in text_a for term in refine_terms) or len(text_a) > len(text_b) * 1.5:
                rel = RelationType.REF.value
                conf = 0.80
            else:
                rel = RelationType.SUP.value
                conf = 0.85
        else:
            rel = RelationType.IND.value
            conf = 0.60

        # Enforce confidence threshold
        if conf < self.min_relation_conf:
            rel = RelationType.IND.value

        weight = self.get_signed_weight(rel)
        dist = {k: (conf if k == rel else (1.0 - conf) / 3.0) for k in ("SUP", "CON", "REF", "IND")}

        return RelationResult(
            relation=rel,
            confidence=conf,
            signed_weight=weight,
            distribution=dist,
        )

    def select_comparison_pairs(
        self,
        new_node: GoTNode,
        existing_nodes: List[GoTNode],
    ) -> List[Tuple[GoTNode, GoTNode]]:
        """
        Limits pair comparisons to avoid quadratic graph explosion (O(N^2)).
        Selects up to max_comparison_pairs using candidate alignment and recency.
        """
        if not existing_nodes:
            return []

        pairs: List[Tuple[GoTNode, GoTNode]] = []
        
        # 1. First priority: Nodes belonging to the same candidate (Refinement / Support)
        same_cand_nodes = [n for n in existing_nodes if n.candidate.lower() == new_node.candidate.lower()]
        for target in same_cand_nodes[-self.max_comparison_pairs // 2:]:
            pairs.append((new_node, target))

        # 2. Second priority: Nodes belonging to competing candidates (Contradiction)
        diff_cand_nodes = [n for n in existing_nodes if n.candidate.lower() != new_node.candidate.lower()]
        remaining_slots = self.max_comparison_pairs - len(pairs)
        for target in diff_cand_nodes[-remaining_slots:]:
            pairs.append((new_node, target))

        return pairs[:self.max_comparison_pairs]

    def create_edge_if_valid(
        self,
        node_a: GoTNode,
        node_b: GoTNode,
    ) -> Optional[GoTEdge]:
        """
        Estimates relation and returns a GoTEdge if relation is non-independent and confident.
        Returns None if relation is IND or below confidence threshold.
        """
        res = self.estimate_relation(node_a, node_b)
        if res.relation == RelationType.IND.value or res.signed_weight == 0.0:
            return None
        if res.confidence < self.min_relation_conf:
            return None

        return GoTEdge(
            src=node_a.node_id,
            dst=node_b.node_id,
            relation=res.relation,
            confidence=res.confidence,
            signed_weight=res.signed_weight,
        )

