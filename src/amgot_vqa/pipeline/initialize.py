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
from ..utils.math_utils import softmax_stable
from ..utils.text_norm import extract_math_answer, normalize_answer, normalize_math

logger = logging.getLogger("AMGoT-VQA.StageA")

# softmax_stable is imported from utils.math_utils (re-exported here for backward compatibility)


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


def _extract_llm_candidates(raw_text: str, K: int, is_math: bool = False) -> List[Tuple[str, float]]:
    """Parses compact candidate answers returned by an LLM for text-only open-ended tasks."""
    text = (raw_text or "").strip()
    if not text:
        return []

    parsed_items: List[str] = []
    # 1. Search JSON arrays from the END of the response; ignore mid-CoT numeric
    #    intervals like [0, 4] unless the array is at the tail or holds quoted strings.
    tail_stripped = re.sub(r"[\s`]+$", "", text)
    bracket_matches = list(re.finditer(r"\[[^\[\]]*\]", tail_stripped, re.DOTALL))
    for m in reversed(bracket_matches):
        block = m.group(0)
        is_at_tail = m.end() == len(tail_stripped)
        has_strings = '"' in block
        if is_math and not (is_at_tail or has_strings):
            continue
        # Escape LaTeX commands (\frac, \times, \beta, \nabla, \right) before json.loads
        # so JSON does not silently interpret \f, \t, \b, \n, \r as control chars.
        escaped_block = re.sub(r'(?<!\\)\\(?=[A-Za-z]{2,})', r'\\\\', block)
        escaped_block = re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', escaped_block)
        candidates_to_try = (escaped_block, block) if is_math else (block, escaped_block)
        for candidate_json in candidates_to_try:
            try:
                arr = json.loads(candidate_json)
                if isinstance(arr, list) and arr:
                    items = [str(x).strip() for x in arr if str(x).strip()]
                    if items:
                        parsed_items = items
                        break
            except Exception:
                continue
        if parsed_items:
            break

    # 2. If this is a multi-step math derivation and no JSON array parsed,
    #    do NOT split prose lines into fake candidates — let extract_math_answer handle it.
    if not parsed_items and is_math:
        ans = extract_math_answer(text)
        if ans and ans != "unknown":
            return [(ans, 1.0)]
        return []

    # 3. Fall back to line-by-line parsing (strip numbering / bullets) for short lists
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
                # For text-only tasks (e.g. MATH), let the LLM solve step-by-step
                # first, then extract candidate answers. Using max_tokens=512 gives
                # room for chain-of-thought reasoning. The two-step prompt avoids
                # the previous failure where the LLM was asked to produce ONLY a
                # JSON array of answers with max_tokens=120 without solving first,
                # leading to broken LaTeX fragments as candidates.
                prompt = (
                    f"Question: {target_question}\n"
                    "Solve step-by-step, then state the final answer.\n"
                    f"After your solution, output a JSON array of up to {K} "
                    "distinct plausible final short answers ordered by likelihood, "
                    'e.g. ["ans1", "ans2"]:'
                )
                llm_raw = llm_client.complete(prompt, max_tokens=512, temperature=0.0)
                extracted_candidates = _extract_llm_candidates(llm_raw, K=K, is_math=True)

                # Fallback: if JSON extraction failed, extract final answer from CoT
                if not extracted_candidates and llm_raw:
                    math_ans = extract_math_answer(llm_raw)
                    if math_ans and math_ans != "unknown":
                        extracted_candidates = [(math_ans, 1.0)]
            if not extracted_candidates:
                raise RuntimeError(
                    f"LLM returned no candidates for text-only open-ended question: {target_question!r}"
                )
        else:
            if vlm_client is None:
                raise ValueError("vlm_client is required for open-ended initialization.")

            if target_question:
                # Query VLM beam search generation
                # Use "Short answer:" to coax BLIP-2 into producing concise 1-3 word
                # answers (e.g. "yes", "no", "pizza") rather than full sentences
                # ("No visible trains in the image") that fail normalized VQA scoring.
                vlm_results = vlm_client.generate(
                    image=target_image,
                    prompt=f"Question: {target_question}\nShort answer:",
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
        # Use normalize_math for text-only tasks so signs/operators (-5 vs 5, x+1 vs x-1) are preserved.
        seen_texts: Dict[str, Tuple[str, float]] = {}  # norm_text -> (original_display_text, merged_score)
        for text, score in extracted_candidates:
            norm = normalize_math(text) if target_image is None else normalize_answer(text)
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

