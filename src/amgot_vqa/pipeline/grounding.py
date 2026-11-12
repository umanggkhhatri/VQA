"""
Stage E: Evidence Grounding Pipeline for AMGoT-VQA.

Implements the 4 core evidence grounding functions specified in §6 (Stage E):
1. f_issue: Formulates the sub-issue currently under investigation.
2. f_ground: Pinpoints where in the image the evidence originates (GroundedRegion).
3. f_select: Identifies the active candidate subset Y_affected affected by the clue.
4. f_sup: Computes local support score phi in [0.0, 1.0] (support > 0.5, neutral = 0.5, contradict < 0.5).
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Union

from ..core.types import Candidate, Evidence, GroundedRegion
from ..utils.text_norm import soft_match

logger = logging.getLogger("AMGoT-VQA.Grounding")


def f_issue(
    question: str,
    candidates: Optional[List[Union[Candidate, str]]] = None,
    state: Optional[Any] = None,
    llm_client: Optional[Any] = None,
) -> str:
    """
    Formulates the specific sub-issue under investigation to distinguish candidate answers.
    f_issue identifies what is being investigated, not the final answer.
    """
    cand_texts: List[str] = []
    if candidates:
        for c in candidates:
            cand_texts.append(c.text if isinstance(c, Candidate) else str(c))

    cands_str = ", ".join(cand_texts[:5]) if cand_texts else ""

    if llm_client is not None and question:
        try:
            prompt = (
                f"Question: {question}\n"
                f"Candidate hypotheses: {cands_str}\n"
                "Formulate a concise 1-sentence sub-issue or visual attribute to investigate "
                "that directly helps differentiate between these candidate answers. "
                "Output ONLY the single sentence sub-issue."
            )
            resp = llm_client.complete(prompt, max_tokens=60, temperature=0.0)
            if resp and len(resp.strip()) > 5:
                # Clean up response
                issue = resp.strip().split("\n")[0].strip('"').strip("'")
                return issue
        except Exception as e:
            logger.warning(f"f_issue LLM generation failed ({e}). Using deterministic fallback.")

    # Deterministic fallback
    if cands_str:
        return f"Verify morphological features and visual properties distinguishing [{cands_str}] for '{question}'"
    return f"Identify key visual entities and attributes relevant to '{question}'"


def f_ground(
    image: Optional[Any],
    evidence: Evidence,
    vlm_client: Optional[Any] = None,
) -> GroundedRegion:
    """
    Pinpoints where in the image the evidence originates (bounding box coordinates or spatial description).
    Attaches the grounded region to evidence.regions.
    """
    # 1. Text-only case
    if image is None:
        region = GroundedRegion(
            box_2d=None,
            label="text_only",
            description="Text-only sample; visual grounding not applicable.",
            confidence=1.0,
            metadata={"is_visual": False},
        )
        if not evidence.regions:
            evidence.regions.append(region)
        return region

    # 2. Extract primary entity
    entity = evidence.visual_entities[0] if evidence.visual_entities else "primary_subject"

    # Default normalized center bounding box [ymin, xmin, ymax, xmax]
    box = [0.1, 0.1, 0.9, 0.9]
    description = f"Grounded region for entity '{entity}': {evidence.claim}"

    # Try heuristic or VLM-based detection if available
    if hasattr(image, "size"):
        w, h = image.size
        # Use simple positional heuristic based on evidence text if keywords present
        claim_lower = evidence.claim.lower()
        if "left" in claim_lower:
            box = [0.1, 0.05, 0.9, 0.5]
        elif "right" in claim_lower:
            box = [0.1, 0.5, 0.9, 0.95]
        elif "top" in claim_lower or "above" in claim_lower:
            box = [0.05, 0.1, 0.5, 0.9]
        elif "bottom" in claim_lower or "below" in claim_lower:
            box = [0.5, 0.1, 0.95, 0.9]
        else:
            box = [0.2, 0.2, 0.8, 0.8]

    region = GroundedRegion(
        box_2d=box,
        label=entity,
        description=description,
        confidence=evidence.confidence,
        metadata={"claim": evidence.claim, "is_visual": True},
    )

    # Attach to evidence regions list
    if region not in evidence.regions:
        evidence.regions.append(region)

    return region


def f_select(
    evidence: Evidence,
    candidates: List[Union[Candidate, str]],
    llm_client: Optional[Any] = None,
) -> List[str]:
    """
    Identifies the active candidate subset Y_affected subset of Y impacted by this clue.
    Always returns a non-empty list of candidate strings.
    """
    if not candidates:
        return []

    cand_texts = [c.text if isinstance(c, Candidate) else str(c) for c in candidates]

    # If small set, all candidates are evaluated
    if len(cand_texts) <= 2:
        return cand_texts

    # Attempt LLM selection
    if llm_client is not None and evidence.claim:
        try:
            prompt = (
                f"Evidence: \"{evidence.claim}\"\n"
                f"Candidate Answers: {cand_texts}\n"
                "Which candidate answers are directly affected (supported or contradicted) by this evidence?\n"
                "Return ONLY a comma-separated list of the affected candidate names from the list above."
            )
            resp = llm_client.complete(prompt, max_tokens=60, temperature=0.0)
            if resp:
                selected = []
                for ct in cand_texts:
                    if ct.lower() in resp.lower():
                        selected.append(ct)
                if selected:
                    return selected
        except Exception as e:
            logger.warning(f"f_select LLM filtering error ({e}). Using lexical fallback.")

    # Lexical / keyword fallback
    claim_lower = evidence.claim.lower()
    selected = [ct for ct in cand_texts if any(w in claim_lower for w in ct.lower().split() if len(w) > 2)]
    if selected:
        return selected

    # Default: return all active candidates
    return cand_texts


def f_sup(
    evidence: Evidence,
    grounded_region: Optional[GroundedRegion],
    candidate: Union[Candidate, str],
    client: Optional[Any] = None,
) -> float:
    """
    Computes local visual-semantic support score phi in [0.0, 1.0].
    phi > 0.5: supports candidate
    phi == 0.5: neutral
    phi < 0.5: weakens or contradicts candidate
    Strictly clamped to [0.0, 1.0]; never returns NaN.
    """
    cand_text = candidate.text if isinstance(candidate, Candidate) else str(candidate)
    cand_lower = cand_text.strip().lower()
    claim_lower = evidence.claim.strip().lower()

    # 1. LLM Evaluation if client available
    if client is not None and hasattr(client, "complete"):
        try:
            prompt = (
                f"Evidence: \"{evidence.claim}\"\n"
                f"Candidate hypothesis: \"The correct answer is {cand_text}.\"\n"
                "How strongly does this evidence support or contradict the candidate hypothesis?\n"
                "Output a single float between 0.0 and 1.0, where:\n"
                "0.0 = completely contradicts\n"
                "0.5 = neutral / unrelated\n"
                "1.0 = completely supports\n"
                "Score (number only):"
            )
            resp = client.complete(prompt, max_tokens=15, temperature=0.0)
            if resp:
                match = re.search(r"([0-1](?:\.\d+)?)", resp.strip())
                if match:
                    score = float(match.group(1))
                    if not math.isnan(score):
                        return max(0.0, min(1.0, score))
        except Exception as e:
            logger.debug(f"f_sup client scoring failed: {e}")

    # 2. Heuristic Lexical and Semantic Evaluation
    if not cand_lower or not claim_lower:
        return 0.5

    # Check for direct contradiction keywords near candidate mention
    negations = ["not", "never", "no", "isn't", "aren't", "contradicts", "unlike", "instead of"]
    is_negated = any(re.search(rf"\b{neg}\b.*?\b{re.escape(cand_lower)}\b", claim_lower) for neg in negations)
    if is_negated:
        return 0.15

    # Check for direct positive match or soft match
    if cand_lower in claim_lower:
        return 0.85

    if soft_match(cand_lower, claim_lower):
        return 0.75

    # Token overlap heuristic
    cand_tokens = set(w for w in cand_lower.split() if len(w) > 2)
    claim_tokens = set(w for w in claim_lower.split() if len(w) > 2)
    if cand_tokens and claim_tokens:
        overlap = len(cand_tokens.intersection(claim_tokens)) / len(cand_tokens)
        if overlap > 0.5:
            return 0.70
        elif overlap > 0.0:
            return 0.60

    # Default neutral
    return 0.5

