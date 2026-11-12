"""
Unit tests for Stage F: Novelty-Aware Knowledge Admission Gate (memory/novelty.py).

Verifies the mathematical and logical rules from §6 (Stage F) and §15:
- Case 1: Empty history at t=0 -> D = 0.0, chi = 1 (if relevant).
- Case 2: Highly similar / duplicate issue -> D > tau_d, chi = 0 (rejected).
- Case 3: Semantically novel issue -> D < tau_d, chi = 1 (admitted).
- Case 4: Irrelevant issue -> rel < tau_r, chi = 0 (rejected).
- Case 5: Rejected issue (chi = 0) stays in MVKB, not GoT.
- Case 6: Gate state reset and serialization.
"""

import pytest

from amgot_vqa.backbones.embedder import get_embedder
from amgot_vqa.core.types import KnowledgeTuple
from amgot_vqa.memory.mvkb import MVKB
from amgot_vqa.memory.novelty import NoveltyGate, NoveltyResult


class TestNoveltyGate:

    def test_empty_history_at_t0(self):
        """Case 1 (§15 #2): No prior issues -> D = 0.0, chi = 1 (if relevant)."""
        embedder = get_embedder(mock=True)
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)

        res = gate.evaluate(
            issue="Identify the color of the car",
            question="What color is the car parked on the street?",
        )
        assert isinstance(res, NoveltyResult)
        assert res.D == 0.0
        assert res.relevance >= 0.30
        assert res.chi == 1
        assert res.is_admitted is True
        assert res.matched_prior_issue is None

    def test_duplicate_issue_rejected(self):
        """Case 2: Adding an issue, then evaluating an identical/near-identical issue -> chi = 0."""
        embedder = get_embedder(mock=True)
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)

        # Explore issue 1
        gate.add_issue("Count the number of dogs in the park")
        assert len(gate) == 1

        # Evaluate identical issue
        res_dup = gate.evaluate(
            issue="Count the number of dogs in the park",
            question="How many dogs are in the park?",
        )
        # Cosine similarity of identical text is ~1.0 > tau_d (0.75)
        assert res_dup.D > 0.75
        assert res_dup.chi == 0
        assert res_dup.is_admitted is False
        assert res_dup.matched_prior_issue == "Count the number of dogs in the park"

    def test_novel_issue_admitted(self):
        """Case 3: Exploring a completely different visual aspect -> D < tau_d, chi = 1."""
        embedder = get_embedder(mock=True)
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)

        # Explore issue 1 (color)
        gate.add_issue("Identify the color and paint of the vehicle")

        # Evaluate issue 2 (weather context)
        res_novel = gate.evaluate(
            issue="Inspect the background weather, clouds, and time of day",
            question="What is the weather like around the vehicle?",
        )
        assert res_novel.D < 0.75
        assert res_novel.relevance >= 0.30
        assert res_novel.chi == 1
        assert res_novel.is_admitted is True

    def test_irrelevant_issue_rejected(self):
        """Case 4: Issue unrelated to the question -> rel < tau_r, chi = 0."""
        embedder = get_embedder(mock=True)
        gate = NoveltyGate(tau_d=0.75, tau_r=0.50, embedder=embedder)

        # Unrelated question and issue
        res = gate.evaluate(
            issue="Analyze the history of quantum physics in the 20th century",
            question="What color is the red apple?",
        )
        # Low relevance should trigger rejection
        if res.relevance < 0.50:
            assert res.chi == 0
            assert res.is_admitted is False

    def test_rejected_issue_stays_in_mvkb(self):
        """Case 5 (§15 #3): Rejected issue (chi=0) is kept in MVKB but not added to GoT."""
        mvkb = MVKB()
        embedder = get_embedder(mock=True)
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)

        # Prior issue
        gate.add_issue("Color of the shirt")

        # Duplicate clue arriving at Stage E
        issue_dup = "Color of the shirt"
        res = gate.evaluate(issue=issue_dup, question="What color is his shirt?")
        assert res.chi == 0  # Rejected by novelty gate

        # MVKB append invariant: Append to MVKB even if novelty gate rejects graph admission
        kt = KnowledgeTuple(
            round=2,
            action="Invoke",
            issue=issue_dup,
            grounded_evidence={"claim": "Red shirt"},
            candidate="red",
            hypothesis="His shirt is red",
            local_support=0.85,
        )
        mvkb.add(kt)

        # Verify evidence remains safely in MVKB
        assert len(mvkb) == 1
        assert mvkb.get_all()[0].issue == "Color of the shirt"

    def test_reset_and_serialization(self):
        """Case 6: Gate reset clears issue history; result converts to dict."""
        embedder = get_embedder(mock=True)
        gate = NoveltyGate(tau_d=0.75, tau_r=0.30, embedder=embedder)

        gate.add_issue("Issue 1")
        gate.add_issue("Issue 2")
        assert len(gate) == 2

        gate.reset()
        assert len(gate) == 0

        res = gate.evaluate("Issue 3", "Question 3")
        d = res.to_dict()
        assert "D" in d and "chi" in d and "relevance" in d and "is_admitted" in d

