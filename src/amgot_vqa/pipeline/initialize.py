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

import json
import logging
import math
import re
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


def _extract_llm_candidates(raw_text: str, K: int) -> List[Tuple[str, float]]:
    """Parses compact candidate answers returned by an LLM for text-only open-ended tasks."""
    text = (raw_text or "").strip()
    if not text:
        return []

    parsed_items: List[str] = []
    # 1. Try JSON array
    m = re.search(r"\[.*?\]", text, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                parsed_items = [str(x).strip() for x in arr if str(x).strip()]
        except Exception:
            parsed_items = []

    # 2. Fall back to line-by-line parsing (strip numbering / bullets)
    if not parsed_items:
        for line in text.splitlines():
            clean = re.sub(r"^\s*(?:\d+[.):]|[-*])\s*", "", line).strip().strip('"').strip("'")
            if clean:
                parsed_items.append(clean)

    # Fallback: single line / comma-separated
    if len(parsed_items) == 1 and "," in parsed_items[0] and len(parsed_items[0]) < 120:
        parts = [p.strip() for p in parsed_items[0].split(",") if p.strip()]
        if len(parts) > 1:
            parsed_items = parts

    return [(item, 1.0 / (idx + 1)) for idx, item in enumerate(parsed_items[: max(K * 2, 5)])]


def _score_mc_choices_with_llm(
    question: str,
    candidates: List[Candidate],
    llm_client: Any,
) -> List[float]:
    """Scores provided multiple-choice options with LLM for text-only samples (never regenerates choices)."""
    opts_str = "\n".join(f"{i}: {c.text}" for i, c in enumerate(candidates))
    prompt = (
        f"Question: {question}\n"
        f"Options:\n{opts_str}\n"
        "Rate how likely each option index (0 to N-1) is to be correct on a scale from 0.0 to 1.0.\n"
        'Output ONLY a JSON object mapping option index to score, e.g. {"0": 0.1, "1": 0.8}:'
    )
    raw = str(llm_client.complete(prompt, max_tokens=100, temperature=0.0) or "").strip()
    scores = [0.2] * len(candidates)

    m = re.search(r"\{.*?\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                matched_any = False
                for i, cand in enumerate(candidates):
                    val = obj.get(str(i), obj.get(i, obj.get(cand.text)))
                    if val is not None:
                        try:
                            scores[i] = max(0.0, min(1.0, float(val)))
                            matched_any = True
                        except (TypeError, ValueError):
                            pass
                if matched_any and any(s > 0 for s in scores):
                    return scores
        except Exception:
            pass

    # Lexical fallback if LLM returned choice text or index
    raw_low = raw.lower()
    for i, cand in enumerate(candidates):
        if cand.text.lower() in raw_low or f"option {i}" in raw_low:
            scores[i] = 0.85
    return scores if any(s > 0.25 for s in scores) else [1.0] * len(candidates)


def initialize_deliberation(
    sample: Optional[Sample] = None,
    image: Optional[Any] = None,
    question: str = "",
    choices: Optional[List[str]] = None,
    vlm_client: Optional[Any] = None,
    llm_client: Optional[Any] = None,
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

        # Score choices: route text-only MC to LLM when available, otherwise use VLM
        if target_image is None and llm_client is not None and target_question:
            raw_scores = _score_mc_choices_with_llm(target_question, candidates, llm_client)
        elif vlm_client is not None and target_question:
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
        else:
            raw_scores = [1.0] * len(candidates)

    # -------------------------------------------------------------------------
    # Mode B: Open-Ended VQA / Text-Only Open-Ended
    # -------------------------------------------------------------------------
    else:
        logger.debug(f"Initializing in Open-Ended mode (target K={K}).")

        extracted_candidates: List[Tuple[str, float]] = []
        if target_image is None and llm_client is not None:
            if target_question:
                prompt = (
                    f"Question: {target_question}\n"
                    f"Propose up to {K} distinct, plausible final short answers (numbers, expressions, or short phrases) "
                    "ordered from most likely to least likely.\n"
                    f"Output ONLY a JSON array of {K} short answer strings, e.g. [\"ans1\", \"ans2\"]:"
                )
                llm_raw = llm_client.complete(prompt, max_tokens=120, temperature=0.0)
                extracted_candidates = _extract_llm_candidates(llm_raw, K=K)
            if not extracted_candidates:
                raise RuntimeError(
                    f"LLM returned no candidates for text-only open-ended question: {target_question!r}"
                )
        else:
            if vlm_client is None:
                raise ValueError("vlm_client is required for open-ended initialization.")

            if target_question:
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

            if not extracted_candidates:
                raise RuntimeError(
                    f"VLM returned no candidates for open-ended question: {target_question!r}"
                )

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

