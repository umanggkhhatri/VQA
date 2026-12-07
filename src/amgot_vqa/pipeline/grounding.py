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
    issue_history: Optional[List[str]] = None,
    evidence: Optional[Evidence] = None,
    action: Optional[Any] = None,
) -> str:
    """
    Formulates the specific sub-issue under investigation to distinguish candidate answers.
    f_issue identifies what is being investigated, not the final answer.
    Conditions on prior issue history, active action, and latest evidence so rounds
    investigate distinct aspects rather than repeating the exact same sub-issue.
    """
    cand_texts: List[str] = []
    if candidates:
        for c in candidates:
            cand_texts.append(c.text if isinstance(c, Candidate) else str(c))

    cands_str = ", ".join(cand_texts[:5]) if cand_texts else ""

    prior_issues: List[str] = list(issue_history) if issue_history else []
    if not prior_issues and state is not None:
        if isinstance(state, dict):
            prior_issues = list(state.get("issue_history", []))
        elif hasattr(state, "issue_history"):
            prior_issues = list(getattr(state, "issue_history") or [])

    action_label = ""
    if action is not None:
        op_name = getattr(action, "op_name", None) or str(getattr(action, "operation", ""))
        target = getattr(action, "target", None)
        action_label = f"{op_name}({target})" if target else str(op_name)

    evidence_claim = evidence.claim.strip() if (evidence is not None and evidence.claim) else ""

    if llm_client is not None and question:
        history_block = ""
        if prior_issues:
            recent = "\n".join(f"- {iss}" for iss in prior_issues[-5:])
            history_block = (
                f"\nPreviously investigated sub-issues (DO NOT repeat or paraphrase these):\n{recent}\n"
            )
        focus_block = ""
        if action_label or evidence_claim:
            focus_block = (
                f"\nCurrent reasoning step: {action_label or 'step'}"
                + (f" | New observation: \"{evidence_claim}\"" if evidence_claim else "")
                + "\n"
            )
        prompt = (
            f"Question: {question}\n"
            f"Candidate hypotheses: {cands_str}\n"
            f"{history_block}"
            f"{focus_block}"
            "Formulate a NEW, distinct 1-sentence sub-issue or verification question that has NOT been "
            "investigated above and directly helps differentiate between the candidate answers. "
            "Output ONLY the single sentence sub-issue."
        )
        resp = llm_client.complete(prompt, max_tokens=60, temperature=0.0)
        if resp and len(resp.strip()) > 5:
            # Clean up response
            issue = resp.strip().split("\n")[0].strip('"').strip("'")
            return issue
        if not getattr(llm_client, "mock", False):
            raise RuntimeError(f"f_issue LLM returned unusable response: {resp!r}")

    # Deterministic issue formulation when llm_client is None or in mock mode
    if cands_str:
        base = f"Verify morphological features and visual properties distinguishing [{cands_str}] for '{question}'"
    else:
        base = f"Identify key visual entities and attributes relevant to '{question}'"

    if prior_issues and base in prior_issues:
        aspect = action_label or f"round {len(prior_issues) + 1}"
        clause = f" via {aspect}" + (f" focusing on '{evidence_claim[:60]}'" if evidence_claim else "")
        return f"{base}{clause}"
    return base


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
    box = [0.2, 0.2, 0.8, 0.8]
    loc_text = ""
    meta: Dict[str, Any] = {"claim": evidence.claim, "is_visual": True}

    # Query VLM for spatial grounding when a real VLM client is provided
    if vlm_client is not None and not getattr(vlm_client, "mock", False):
        target_desc = entity if entity != "primary_subject" else evidence.claim[:80]
        ground_prompt = (
            f"Question: Where in the image is {target_desc} located "
            "(top, bottom, left, right, or center)? Answer:"
        )
        preds = vlm_client.generate(image=image, prompt=ground_prompt, top_k=1)
        if preds:
            loc_text = str(preds[0][0]).strip()
            meta["vlm_location"] = loc_text
            meta["grounding_source"] = "vlm"

    loc_lower = f"{loc_text} {evidence.claim}".lower()
    if "left" in loc_lower and "top" in loc_lower:
        box = [0.05, 0.05, 0.5, 0.5]
    elif "right" in loc_lower and "top" in loc_lower:
        box = [0.05, 0.5, 0.5, 0.95]
    elif "left" in loc_lower and "bottom" in loc_lower:
        box = [0.5, 0.05, 0.95, 0.5]
    elif "right" in loc_lower and "bottom" in loc_lower:
        box = [0.5, 0.5, 0.95, 0.95]
    elif "left" in loc_lower:
        box = [0.1, 0.05, 0.9, 0.5]
    elif "right" in loc_lower:
        box = [0.1, 0.5, 0.9, 0.95]
    elif "top" in loc_lower or "above" in loc_lower:
        box = [0.05, 0.1, 0.5, 0.9]
    elif "bottom" in loc_lower or "below" in loc_lower:
        box = [0.5, 0.1, 0.95, 0.9]

    description = f"Grounded region for entity '{entity}'" + (f" ({loc_text})" if loc_text else "") + f": {evidence.claim}"

    region = GroundedRegion(
        box_2d=box,
        label=entity,
        description=description,
        confidence=evidence.confidence,
        metadata=meta,
    )

    # Attach to evidence regions list (deduplicate by label and bounding box)
    existing_keys = {(r.label, tuple(r.box_2d) if r.box_2d else None) for r in evidence.regions}
    new_key = (region.label, tuple(region.box_2d) if region.box_2d else None)
    if new_key not in existing_keys:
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
    question: str = "",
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
        q_line = f"Question: {question}\n" if question else ""
        prompt = (
            f"{q_line}"
            f"Evidence: \"{evidence.claim}\"\n"
            f"Candidate hypothesis: \"The correct answer is {cand_text}.\"\n"
            "How strongly does this evidence support or contradict the candidate hypothesis?\n"
            "Scoring rules:\n"
            "- 0.8 to 1.0: the evidence directly supports or matches this candidate\n"
            "- 0.5: the evidence is neutral, partial, or does not specify which candidate is correct\n"
            "- 0.0 to 0.2: ONLY if the evidence explicitly contradicts or rules out this candidate\n"
            "Output ONLY a single decimal number between 0.0 and 1.0 (e.g. 0.85):"
        )
        resp = client.complete(prompt, max_tokens=15, temperature=0.0)
        if resp:
            matches = re.findall(r"\b(1(?:\.0+)?|0(?:\.\d+)?)\b", resp.strip())
            if matches:
                score = float(matches[-1])
                if not math.isnan(score):
                    return max(0.0, min(1.0, score))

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

