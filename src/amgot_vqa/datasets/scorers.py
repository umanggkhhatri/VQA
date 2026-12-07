"""
Official scoring functions for AMGoT-VQA benchmarks.

Implements the official evaluation metrics specified in §13 of the project plan:
1. VQA Soft Score: Official VQA 2.0 / OK-VQA evaluation metric min(1.0, count / 3.0)
2. Exact Match: Binary normalized exact match
3. Choice Accuracy: Multiple-choice letter/index/content accuracy for ScienceQA
4. Symbolic Equivalence: Math expression and equation evaluation for MATH
"""

from __future__ import annotations

import math
import re
from typing import Any, List, Optional, Union

from ..core.types import Sample
from ..utils.text_norm import normalize_answer, normalize_choice, normalize_math


def compute_vqa_soft_score(
    prediction: str,
    ground_truths: Union[str, List[str]],
) -> float:
    """
    Computes the official VQA evaluation metric (Antol et al. / Goyal et al.):
        Accuracy = min(1.0, count / 3.0)
    where count is the number of ground-truth annotations matching the normalized prediction.
    """
    if not prediction:
        return 0.0

    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0

    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]

    if not ground_truths:
        return 0.0

    # Count matching annotator answers
    match_count = 0
    for gt in ground_truths:
        norm_gt = normalize_answer(gt)
        if norm_pred == norm_gt:
            match_count += 1

    return min(1.0, match_count / 3.0)


def compute_exact_match(
    prediction: str,
    ground_truths: Union[str, List[str]],
) -> float:
    """
    Computes binary exact match between normalized prediction and any normalized ground truth.
    Returns 1.0 for match, 0.0 otherwise.
    """
    if not prediction:
        return 0.0

    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0

    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]

    for gt in ground_truths:
        if norm_pred == normalize_answer(gt):
            return 1.0

    return 0.0


def compute_choice_accuracy(
    prediction: str,
    ground_truth: Union[str, int],
    choices: Optional[List[str]] = None,
) -> float:
    """
    Computes multiple-choice accuracy for benchmarks like ScienceQA.
    Matches prediction against ground truth via choice index, choice letter, or choice text.
    """
    if not prediction or ground_truth is None:
        return 0.0

    pred_str = str(prediction).strip()
    gt_str = str(ground_truth).strip()

    # Normalize ground truth
    norm_gt = normalize_answer(gt_str)

    # 1. Direct text match
    norm_pred = normalize_answer(pred_str)
    if norm_pred == norm_gt:
        return 1.0

    # 2. If choices provided, normalize choice selection
    if choices:
        resolved_pred = normalize_choice(pred_str, choices)
        resolved_gt = normalize_choice(gt_str, choices)

        if normalize_answer(resolved_pred) == normalize_answer(resolved_gt):
            return 1.0

        # Check if ground truth was an integer index
        if gt_str.isdigit():
            idx = int(gt_str)
            if 0 <= idx < len(choices):
                if normalize_answer(resolved_pred) == normalize_answer(choices[idx]):
                    return 1.0

    # 3. Soft match fallback: require word-boundary-aware comparison
    # instead of raw substring to prevent "3" matching "13" or "300"
    if norm_gt and norm_pred:
        # Only match if the shorter string equals the longer string OR
        # the shorter string appears as a full word (bounded by spaces/start/end)
        if len(norm_gt) <= len(norm_pred):
            if re.search(r'(?:^|\s)' + re.escape(norm_gt) + r'(?:\s|$)', norm_pred):
                return 1.0
        else:
            if re.search(r'(?:^|\s)' + re.escape(norm_pred) + r'(?:\s|$)', norm_gt):
                return 1.0

    return 0.0


def _parse_numeric(text: str) -> Optional[float]:
    """Helper to parse a float or fraction string."""
    clean = text.replace(" ", "")
    # Check fraction: a/b
    if "/" in clean:
        parts = clean.split("/")
        if len(parts) == 2:
            try:
                num = float(parts[0])
                denom = float(parts[1])
                if denom != 0:
                    return num / denom
            except ValueError:
                pass
    try:
        return float(clean)
    except ValueError:
        return None


def compute_symbolic_equivalence(
    prediction: str,
    ground_truth: str,
) -> float:
    """
    Computes mathematical / symbolic equivalence for MATH benchmark solutions.
    Handles numeric equivalence, fraction equivalence, and symbolic algebra.
    """
    if not prediction or not ground_truth:
        return 0.0

    norm_pred = normalize_math(prediction)
    norm_gt = normalize_math(ground_truth)

    # 1. Exact normalized match
    if norm_pred.lower() == norm_gt.lower():
        return 1.0

    # 2. Extract boxed answers if present
    pred_val = norm_pred
    gt_val = norm_gt

    # 3. Numeric comparison (floats, fractions)
    p_num = _parse_numeric(pred_val)
    g_num = _parse_numeric(gt_val)
    if p_num is not None and g_num is not None:
        if math.isclose(p_num, g_num, rel_tol=1e-5, abs_tol=1e-7):
            return 1.0

    # 4. Symbolic equivalence via SymPy if available
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            parse_expr,
            standard_transformations,
            implicit_multiplication_application,
        )

        transformations = standard_transformations + (implicit_multiplication_application,)
        sym_pred = parse_expr(pred_val, transformations=transformations, evaluate=True)
        sym_gt = parse_expr(gt_val, transformations=transformations, evaluate=True)

        diff = sympy.simplify(sym_pred - sym_gt)
        if diff == 0 or diff.is_zero:
            return 1.0
    except Exception:
        pass

    return 0.0


def score_prediction(
    prediction: str,
    sample: Sample,
    metric: Optional[str] = None,
) -> float:
    """
    Unified evaluation dispatcher according to dataset specifications.
    Dispatches to appropriate official scoring function:
    - ScienceQA: choice accuracy
    - OK-VQA: official VQA soft score
    - VQA-Introspect: official VQA soft score
    - MATH: symbolic equivalence
    """
    target_metric = metric or sample.dataset.lower()

    if target_metric in {"scienceqa", "choice", "choice_accuracy"}:
        gt = sample.answers[0] if sample.answers else ""
        return compute_choice_accuracy(prediction, gt, choices=sample.choices)

    if target_metric in {"okvqa", "ok-vqa", "vqa_introspect", "vqa", "vqa_soft_score"}:
        return compute_vqa_soft_score(prediction, sample.answers)

    if target_metric in {"math", "symbolic", "symbolic_equivalence"}:
        gt = sample.answers[0] if sample.answers else ""
        return compute_symbolic_equivalence(prediction, gt)

    # Default to exact match
    return compute_exact_match(prediction, sample.answers)
