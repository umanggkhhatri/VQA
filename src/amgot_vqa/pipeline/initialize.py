"""
Stage A: Multimodal Initialization & Candidate Belief Formation.

Processes an incoming (image, question, choices, task_type) sample and initializes
the sequential reasoning state:
1. Multiple-Choice Mode (e.g., ScienceQA): Strictly uses provided choices as candidate set Y.
2. Open-Ended Mode (e.g., OK-VQA, VQA-Introspect): Queries VLMClient for top-K candidates,
   normalizes strings, and deduplicates while preserving order.
3. Computes temperature-scaled initial probabilities p0 = Softmax(s / tau) with numerical stability.
4. Computes initial Shannon entropy U0 and top-2 margin Delta0.
5. Returns strongly typed InitialState.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..core.types import Candidate, InitialState, Sample
from ..utils.text_norm import normalize_answer

logger = logging.getLogger("AMGoT-VQA.StageA")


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


def compute_entropy_and_margin(probs: List[float], epsilon: float = 1e-9) -> Tuple[float, float]:
    """
    Computes normalized Shannon entropy U0 in [0, 1] and top-2 probability margin Delta0 in [0, 1].
    U0 = -sum(p * log(p + eps)) / log(max(K, 2))
    Delta0 = p_(1) - p_(2)
    """
    if not probs:
        return 0.0, 0.0

    k = len(probs)
    if k == 1:
        return 0.0, 1.0

    # Shannon entropy
    ent = 0.0
    for p in probs:
        p_clamped = max(0.0, min(1.0, p))
        ent -= p_clamped * math.log(p_clamped + epsilon)

    # Normalize by log(K)
    norm_factor = math.log(k)
    U0 = float(ent / norm_factor) if norm_factor > 0 else 0.0
    U0 = max(0.0, min(1.0, U0))

    # Top-2 margin
    sorted_probs = sorted(probs, reverse=True)
    top1 = sorted_probs[0]
    top2 = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
    Delta0 = max(0.0, min(1.0, float(top1 - top2)))

    return U0, Delta0


def initialize_deliberation(
    sample: Optional[Sample] = None,
    image: Optional[Any] = None,
    question: str = "",
    choices: Optional[List[str]] = None,
    vlm_client: Optional[Any] = None,
    tau: float = 0.3,
    K: int = 5,
    config: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> InitialState:
    """
    Stage A entry point: Initializes candidate hypotheses Y, initial beliefs p0,
    entropy U0, margin Delta0, and empty graph G0.
    """
    # 1. Resolve inputs from sample or direct arguments
    if sample is not None:
        target_image = sample.image if image is None else image
        target_question = sample.question if not question else question
        target_choices = sample.choices if choices is None else choices
        target_meta = {**sample.metadata, **(metadata or {})}
    else:
        target_image = image
        target_question = question
        target_choices = choices
        target_meta = metadata or {}

    # Read hyperparameters from config if provided
    if config is not None:
        reasoning_cfg = getattr(config, "reasoning", None)
        if reasoning_cfg is not None:
            tau = getattr(reasoning_cfg, "tau", tau)
            K = getattr(reasoning_cfg, "K", K)

    candidates: List[Candidate] = []
    raw_scores: List[float] = []

    # -------------------------------------------------------------------------
    # Mode A: Multiple-Choice (e.g. ScienceQA)
    # -------------------------------------------------------------------------
    if target_choices and len(target_choices) > 0:
        logger.debug(f"Initializing in Multiple-Choice mode with {len(target_choices)} choices.")
        
        # Strictly use provided choices as candidate set Y. Never regenerate choices.
        for i, choice_text in enumerate(target_choices):
            clean_choice = str(choice_text).strip()
            candidates.append(
                Candidate(
                    candidate_id=f"c{i}",
                    text=clean_choice,
                    current_belief=0.0,
                )
            )

        # Score choices using VLM
        if vlm_client is not None and target_question:
            try:
                # Query VLM once for answer candidates to avoid multiple forward passes
                vlm_preds = vlm_client.generate(image=target_image, prompt=target_question, top_k=5)
                scores = []
                for cand in candidates:
                    try:
                        sc = vlm_client.responder_verify(
                            candidate_text=cand.text,
                            responder_outputs=vlm_preds,
                            image=target_image,
                            question=target_question,
                        )
                    except TypeError:
                        try:
                            sc = vlm_client.responder_verify(target_image, target_question, cand.text)
                        except TypeError:
                            sc = vlm_client.responder_verify(cand.text, vlm_preds)
                    scores.append(float(sc))
                # If at least one candidate had non-zero agreement, use scores
                if any(s > 0 for s in scores):
                    raw_scores = scores
                else:
                    raw_scores = [1.0] * len(candidates)
            except Exception as e:
                logger.warning(f"Error querying VLM for choice scores: {e}. Falling back to uniform.")
                raw_scores = [1.0] * len(candidates)
        else:
            raw_scores = [1.0] * len(candidates)

    # -------------------------------------------------------------------------
    # Mode B: Open-Ended VQA (e.g. OK-VQA, VQA-Introspect)
    # -------------------------------------------------------------------------
    else:
        logger.debug(f"Initializing in Open-Ended mode (target K={K}).")
        
        extracted_candidates: List[Tuple[str, float]] = []
        if vlm_client is not None and target_question:
            try:
                # Query VLM beam search generation
                vlm_results = vlm_client.generate(
                    image=target_image,
                    prompt=f"Question: {target_question}\nAnswer:",
                    top_k=max(K * 2, 5),
                )
                if isinstance(vlm_results, list):
                    for item in vlm_results:
                        if isinstance(item, tuple) and len(item) == 2:
                            extracted_candidates.append((str(item[0]), float(item[1])))
                        elif isinstance(item, Candidate):
                            extracted_candidates.append((item.text, item.current_belief))
            except Exception as e:
                logger.warning(f"Error querying VLM for open-ended candidates: {e}")

        # If VLM returned nothing, provide deterministic fallback candidates
        if not extracted_candidates:
            extracted_candidates = [
                ("yes", 0.6),
                ("no", 0.4),
                ("unknown", 0.2),
                ("unspecified", 0.1),
                ("other", 0.05),
            ]

        # Normalize candidate strings and deduplicate while merging probabilities
        seen_texts: Dict[str, Tuple[str, float]] = {}  # norm_text -> (original_display_text, merged_score)
        for text, score in extracted_candidates:
            norm = normalize_answer(text)
            if not norm:
                norm = text.lower().strip()
            if not norm:
                continue

            if norm in seen_texts:
                disp, prev_score = seen_texts[norm]
                seen_texts[norm] = (disp, prev_score + score)
            else:
                seen_texts[norm] = (text.strip(), score)

        # Order candidates by score descending
        sorted_cands = sorted(seen_texts.values(), key=lambda x: x[1], reverse=True)[:K]

        # Ensure at least 1 candidate
        if not sorted_cands:
            sorted_cands = [("unknown", 1.0)]

        for i, (cand_text, score) in enumerate(sorted_cands):
            candidates.append(
                Candidate(
                    candidate_id=f"c{i}",
                    text=cand_text,
                    current_belief=0.0,
                )
            )
            raw_scores.append(score)

    # -------------------------------------------------------------------------
    # Probability and Uncertainty Computation
    # -------------------------------------------------------------------------
    p0 = softmax_stable(raw_scores, tau=tau)
    U0, Delta0 = compute_entropy_and_margin(p0)

    # Assign posterior beliefs to candidate objects
    for cand, prob in zip(candidates, p0):
        cand.current_belief = prob

    # Initial empty Graph-of-Thought (G0)
    G0 = {"nodes": [], "edges": []}

    return InitialState(
        candidates=candidates,
        p0=p0,
        U0=U0,
        Delta0=Delta0,
        G0=G0,
        sample=sample,
        metadata={
            **target_meta,
            "tau": tau,
            "raw_scores": raw_scores,
            "mode": "multiple_choice" if target_choices else "open_ended",
        },
    )


# Backward-compatible convenience alias
initialize_state = initialize_deliberation

