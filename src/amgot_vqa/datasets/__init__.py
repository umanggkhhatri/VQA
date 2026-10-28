"""Datasets module for AMGoT-VQA."""

from .loaders import (
    load_scienceqa,
    load_okvqa,
    load_vqa_introspect,
    load_math,
    load_benchmark,
    LOADERS,
)
from .scorers import (
    compute_vqa_soft_score,
    compute_exact_match,
    compute_choice_accuracy,
    compute_symbolic_equivalence,
    score_prediction,
)

__all__ = [
    "load_scienceqa",
    "load_okvqa",
    "load_vqa_introspect",
    "load_math",
    "load_benchmark",
    "LOADERS",
    "compute_vqa_soft_score",
    "compute_exact_match",
    "compute_choice_accuracy",
    "compute_symbolic_equivalence",
    "score_prediction",
]
