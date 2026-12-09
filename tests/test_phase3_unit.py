"""
Unit tests for Phase 3: Specialist Agent Team, Evidence Grounding, and Multi-View Knowledge Base.

Tests:
1. Stage A Initialization (ScienceQA MC, Open-Ended, stable softmax, U0, Delta0)
2. Specialized Agents (6 agents, fact_type separation, markdown parsing, fallback parser)
3. Grounding Pipeline (f_issue, f_ground, f_select, f_sup)
4. Multi-View Knowledge Base (MVKB storage, querying, candidate summary, serialization)
"""

import math
from PIL import Image
import pytest

from amgot_vqa.core.types import (
    Candidate,
    Evidence,
    GroundedRegion,
    InitialState,
    KnowledgeTuple,
    Sample,
)
from amgot_vqa.pipeline.initialize import (
    initialize_deliberation,
    softmax_stable,
    compute_entropy_and_margin,
)
from amgot_vqa.agents.prompts import (
    build_agent_prompt,
    extract_json_or_fallback,
)
from amgot_vqa.agents.specialized import (
    VisualAgent,
    SpatialAgent,
    CountingAgent,
    SemanticAgent,
    CommonsenseAgent,
    LogicalAgent,
    get_agent,
    AGENT_CLASSES,
)
from amgot_vqa.pipeline.grounding import (
    f_issue,
    f_ground,
    f_select,
    f_sup,
)
from amgot_vqa.memory.mvkb import MVKB
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.backbones.llm import LLMClient


# -------------------------------------------------------------------------
# Mock Clients for Deterministic Unit Testing
# -------------------------------------------------------------------------

class MockVLM:
    """Deterministic mock VLM for unit tests."""

    def __init__(self):
        self.mock = True

    def generate(self, image, prompt, top_k=5, max_new_tokens=50):
        # Deterministic candidates for open-ended questions
        return [
            ("red apple", 0.45),
            ("green apple", 0.25),
            ("apple", 0.15),
            ("pear", 0.10),
            ("fruit", 0.05),
        ]

    def responder_verify(self, image, question, candidate_text):
        # High score for heart, lower for others
        if "heart" in candidate_text.lower():
            return 0.92
        return 0.15


class MockLLM:
    """Deterministic mock LLM for unit tests."""

    def __init__(self):
        self.mock = True

    def complete(self, prompt, max_tokens=100, temperature=0.0):
        p_lower = prompt.lower()
        if "sub-issue" in p_lower:
            return "Investigate the color, texture, and physical shape of the object."
        if "affected" in p_lower:
            return "red apple, green apple"
        if "how strongly does this evidence support" in p_lower:
            if "red" in p_lower:
                return "0.85"
            return "0.15"
        return '{"claim": "Mock LLM verified finding.", "fact_type": "inferred_commonsense", "confidence": 0.9}'


# =========================================================================
# 1. Tests for pipeline/initialize.py (Stage A Initialization)
# =========================================================================

class TestStageAInitialization:

    def test_scienceqa_multiple_choice_exact_choices(self):
        """Verify ScienceQA (MC) mode strictly keeps exact input choices Y without modification."""
        choices = ["Brain", "Heart", "Lungs", "Kidneys"]
        sample = Sample(
            id="sqa_1",
            dataset="scienceqa",
            question="Which organ in the human body pumps blood?",
            choices=choices,
            answers=["Heart"],
        )
        mock_vlm = MockVLM()
        state = initialize_deliberation(sample=sample, vlm_client=mock_vlm, tau=0.3)

        assert isinstance(state, InitialState)
        assert len(state.candidates) == len(choices)
        assert [c.text for c in state.candidates] == choices
        # Assert beliefs sum to 1.0
        assert sum(state.p0) == pytest.approx(1.0, abs=1e-6)
        # Heart should have highest probability based on mock verification
        heart_cand = [c for c in state.candidates if c.text == "Heart"][0]
        assert heart_cand.current_belief > 0.5
        assert state.G0 == {"nodes": [], "edges": []}

    def test_open_ended_k_candidates_extraction(self):
        """Verify OK-VQA (Open-ended) mode extracts, normalizes, and deduplicates candidates."""
        sample = Sample(
            id="okvqa_1",
            dataset="okvqa",
            question="What fruit is on the table?",
            choices=None,
            answers=["apple"],
        )
        mock_vlm = MockVLM()
        state = initialize_deliberation(sample=sample, vlm_client=mock_vlm, K=5, tau=0.3)

        assert isinstance(state, InitialState)
        assert len(state.candidates) == 5
        assert sum(state.p0) == pytest.approx(1.0, abs=1e-6)
        assert all(c.current_belief > 0.0 for c in state.candidates)
        # Check normalization
        for c in state.candidates:
            assert c.text == c.text.strip()
        assert state.U0 >= 0.0 and state.U0 <= 1.0
        assert state.Delta0 >= 0.0 and state.Delta0 <= 1.0

    def test_softmax_stable_extreme_logits(self):
        """Assert sum p0 = 1.0 and no NaN/Inf under extreme logits."""
        extreme_scores = [1000.0, -1000.0, 0.0]
        p = softmax_stable(extreme_scores, tau=0.3)
        assert sum(p) == pytest.approx(1.0, abs=1e-6)
        assert not any(math.isnan(x) or math.isinf(x) for x in p)
        assert p[0] == pytest.approx(1.0, abs=1e-4)
        assert p[1] == pytest.approx(0.0, abs=1e-4)

        super_extreme = [1e8, -1e8, 50.0]
        p_super = softmax_stable(super_extreme, tau=0.3)
        assert sum(p_super) == pytest.approx(1.0, abs=1e-6)
        assert not any(math.isnan(x) for x in p_super)

    def test_softmax_stable_tau_zero_or_negative(self):
        """Assert softmax guards against non-positive temperature tau."""
        scores = [2.0, 1.0, 0.0]
        p_zero = softmax_stable(scores, tau=0.0)
        assert sum(p_zero) == pytest.approx(1.0, abs=1e-6)

        p_neg = softmax_stable(scores, tau=-0.5)
        assert sum(p_neg) == pytest.approx(1.0, abs=1e-6)

    def test_entropy_and_margin_computation(self):
        """Assert accurate mathematical entropy and top-2 margin computation."""
        # 1. Perfectly peaked distribution -> U0 = 0.0, Delta0 = 1.0
        peaked = [1.0, 0.0, 0.0]
        u_peak, delta_peak = compute_entropy_and_margin(peaked)
        assert u_peak == pytest.approx(0.0, abs=1e-4)
        assert delta_peak == pytest.approx(1.0, abs=1e-4)

        # 2. Perfectly uniform distribution -> U0 = 1.0, Delta0 = 0.0
        uniform = [0.25, 0.25, 0.25, 0.25]
        u_uni, delta_uni = compute_entropy_and_margin(uniform)
        assert u_uni == pytest.approx(1.0, abs=1e-4)
        assert delta_uni == pytest.approx(0.0, abs=1e-4)

    def test_math_cot_candidate_extraction_and_sign_dedup(self):
        """Assert MATH CoT extracts trailing JSON or boxed answer and preserves '-' signs."""
        from amgot_vqa.pipeline.initialize import _extract_llm_candidates

        cot_no_json = "Step 1: x lies in [0, 4].\nStep 2: solving gives x = \\boxed{-5}."
        cands_no_json = _extract_llm_candidates(cot_no_json, K=5, is_math=True)
        assert cands_no_json == [("-5", 1.0)]

        cot_with_json = 'Interval [0, 4] considered.\n["-5", "5", "\\frac{1}{2}"]'
        cands_with_json = _extract_llm_candidates(cot_with_json, K=5, is_math=True)
        assert [c for c, _ in cands_with_json] == ["-5", "5", "\\frac{1}{2}"]

        class _MathMockLLM:
            mock = False
            def complete(self, prompt, max_tokens=512, temperature=0.0):
                return '["-5", "5", "\\frac{1}{2}"]'

        sample = Sample(id="math_sign_1", dataset="math", image=None, question="Solve x^2 = 25", answers=["-5"])
        state = initialize_deliberation(sample=sample, llm_client=_MathMockLLM(), tau=0.3, K=5)
        assert [c.text for c in state.candidates] == ["-5", "5", "\\frac{1}{2}"]


# =========================================================================
# 2. Tests for agents/specialized.py and agents/prompts.py
# =========================================================================

class TestSpecializedAgents:

    def test_all_six_agents_invocation(self):
        """Invoke all 6 agents and verify valid Evidence output."""
        img = Image.new("RGB", (100, 100), color=(255, 0, 0))
        mock_vlm = MockVLM()
        mock_llm = MockLLM()

        agent_classes = [
            VisualAgent,
            SpatialAgent,
            CountingAgent,
            SemanticAgent,
            CommonsenseAgent,
            LogicalAgent,
        ]

        for cls in agent_classes:
            agent = cls(vlm_client=mock_vlm, llm_client=mock_llm)
            ev = agent.act(
                image=img,
                question="What color is the apple and where is it?",
                candidates=["red apple", "green apple"],
                round_num=1,
            )
            assert isinstance(ev, Evidence)
            assert ev.agent == agent.name
            assert ev.agent_role == agent.role
            assert len(ev.claim) > 0
            assert 0.0 <= ev.confidence <= 1.0
            assert ev.round == 1
            assert ev.action == "Invoke"

    def test_fact_type_strict_separation(self):
        """Verify strict separation of observed visual facts vs inferred commonsense facts."""
        mock_vlm = MockVLM()
        mock_llm = MockLLM()

        # Visual agents must have fact_type = 'observed_visual'
        for role_name in ("A_vis", "A_spa", "A_cnt", "A_sem"):
            ag = get_agent(role_name, vlm_client=mock_vlm, llm_client=mock_llm)
            ev = ag.act(image=None, question="Test question")
            assert ev.fact_type == "observed_visual"
            assert len(ev.observed_visual_facts) > 0

        # Commonsense & Logical agents must have fact_type = 'inferred_commonsense'
        for role_name in ("A_com", "A_log"):
            ag = get_agent(role_name, vlm_client=mock_vlm, llm_client=mock_llm)
            ev = ag.act(image=None, question="Test question")
            assert ev.fact_type == "inferred_commonsense"
            assert len(ev.inferred_commonsense_facts) > 0

    def test_parser_markdown_wrapped_json(self):
        """Test parser resilience when backbone returns markdown-wrapped JSON."""
        raw = """Here is my reasoning:
```json
{
  "claim": "Detected high-intensity crimson red pigment on the object surface.",
  "fact_type": "observed_visual",
  "observed_visual_facts": ["Crimson red surface"],
  "inferred_commonsense_facts": [],
  "visual_entities": ["apple"],
  "confidence": 0.95
}
```
Hope this helps!"""
        parsed = extract_json_or_fallback(raw, agent_name="A_vis")
        assert parsed["claim"] == "Detected high-intensity crimson red pigment on the object surface."
        assert parsed["confidence"] == 0.95
        assert parsed["fact_type"] == "observed_visual"
        assert "apple" in parsed["visual_entities"]

    def test_parser_malformed_text_resilience(self):
        """Test parser resilience when backbone returns raw unformatted text without JSON."""
        raw = "I can clearly see a large dog standing beside a tree. Confidence: 88%."
        parsed = extract_json_or_fallback(raw, agent_name="A_vis")
        assert isinstance(parsed["claim"], str)
        assert len(parsed["claim"]) > 0
        assert parsed["confidence"] == pytest.approx(0.88, abs=1e-2)
        assert parsed["fact_type"] == "observed_visual"

    def test_agent_factory_registry(self):
        """Test get_agent factory matches role tags and case-insensitivity."""
        assert isinstance(get_agent("A_vis"), VisualAgent)
        assert isinstance(get_agent("Spa"), SpatialAgent)
        assert isinstance(get_agent("counting"), CountingAgent)
        assert isinstance(get_agent("Sem"), SemanticAgent)
        assert isinstance(get_agent("commonsense"), CommonsenseAgent)
        assert isinstance(get_agent("Log"), LogicalAgent)


# =========================================================================
# 3. Tests for pipeline/grounding.py (Evidence Grounding Pipeline)
# =========================================================================

class TestEvidenceGrounding:

    def test_f_issue_formulation(self):
        """Test f_issue formulates candidate-conditioned sub-issues."""
        mock_llm = MockLLM()
        issue = f_issue(
            question="What animal is this?",
            candidates=["dog", "cat", "wolf"],
            llm_client=mock_llm,
        )
        assert isinstance(issue, str)
        assert len(issue) > 10

    def test_f_ground_visual_and_text(self):
        """Test f_ground attaches GroundedRegion for both visual and text-only samples."""
        ev = Evidence(
            round=1,
            action="Invoke",
            agent="A_vis",
            claim="Detected red apple in upper left corner",
            visual_entities=["apple"],
            confidence=0.9,
        )

        # 1. Image sample
        img = Image.new("RGB", (200, 200), color=(255, 0, 0))
        region = f_ground(img, ev)
        assert isinstance(region, GroundedRegion)
        assert region.box_2d is not None
        assert region.label == "apple"
        assert region.confidence == 0.9
        assert region in ev.regions

        # 2. Text-only sample
        ev_text = Evidence(round=1, action="Invoke", agent="A_log", claim="Derived algebra step")
        text_region = f_ground(None, ev_text)
        assert text_region.box_2d is None
        assert text_region.label == "text_only"

    def test_f_select_candidate_subset(self):
        """Test f_select identifies impacted candidate answers."""
        mock_llm = MockLLM()
        ev = Evidence(
            claim="The object is bright red with circular shape",
            visual_entities=["apple"],
        )
        cands = [Candidate(text="red apple"), Candidate(text="green pear"), Candidate(text="banana")]
        selected = f_select(ev, cands, llm_client=mock_llm)
        assert isinstance(selected, list)
        assert len(selected) > 0
        assert all(isinstance(s, str) for s in selected)

    def test_f_sup_clamping_and_sentiment(self):
        """Test f_sup local support score bounds and directional semantics."""
        ev_supp = Evidence(claim="Directly observed a crimson red apple on the table")
        ev_contra = Evidence(claim="The object is definitely not a red apple, it is green")
        ev_neutral = Evidence(claim="The background wall is painted white")

        # Support should be > 0.5
        phi_supp = f_sup(ev_supp, None, "red apple")
        assert phi_supp > 0.5
        assert 0.0 <= phi_supp <= 1.0

        # Contradiction should be < 0.5
        phi_contra = f_sup(ev_contra, None, "red apple")
        assert phi_contra < 0.5
        assert 0.0 <= phi_contra <= 1.0

        # Neutral should be ~ 0.5
        phi_neutral = f_sup(ev_neutral, None, "red apple")
        assert phi_neutral == pytest.approx(0.5, abs=0.1)

        # No NaNs under any candidate
        assert not math.isnan(f_sup(ev_supp, None, ""))


# =========================================================================
# 4. Tests for memory/mvkb.py (Multi-View Knowledge Base)
# =========================================================================

class TestMVKBStorage:

    def test_add_and_query_by_candidate(self):
        """Test inserting and filtering KnowledgeTuples by candidate."""
        mvkb = MVKB()
        kt1 = KnowledgeTuple(
            round=1,
            action="Invoke",
            issue="color of vehicle",
            grounded_evidence={"claim": "bright yellow paint"},
            candidate="sports car",
            hypothesis="The car is a yellow sports car",
            local_support=0.88,
            agent_role="A_vis",
        )
        kt2 = KnowledgeTuple(
            round=1,
            action="Invoke",
            issue="color of vehicle",
            grounded_evidence={"claim": "bright yellow paint"},
            candidate="school bus",
            hypothesis="The vehicle is a school bus",
            local_support=0.75,
            agent_role="A_vis",
        )
        kt3 = KnowledgeTuple(
            round=2,
            action="Invoke",
            issue="number of passengers",
            grounded_evidence={"claim": "only two seats"},
            candidate="sports car",
            hypothesis="Sports car has two seats",
            local_support=0.92,
            agent_role="A_cnt",
        )

        mvkb.add(kt1)
        mvkb.add_batch([kt2, kt3])
        assert len(mvkb) == 3

        # Query by candidate
        sports_car_tuples = mvkb.query_by_candidate("sports car")
        assert len(sports_car_tuples) == 2
        assert all(t.candidate == "sports car" for t in sports_car_tuples)

        bus_tuples = mvkb.query_by_candidate("school bus")
        assert len(bus_tuples) == 1
        assert bus_tuples[0].local_support == 0.75

    def test_query_by_round_and_agent(self):
        """Test filtering by round number and agent role."""
        mvkb = MVKB()
        kt_r1 = KnowledgeTuple(round=1, candidate="c1", agent_role="Vis", local_support=0.8)
        kt_r2 = KnowledgeTuple(round=2, candidate="c1", agent_role="Cnt", local_support=0.6)
        mvkb.add_batch([kt_r1, kt_r2])

        r1_records = mvkb.query_by_round(1)
        assert len(r1_records) == 1
        assert r1_records[0].agent_role == "Vis"

        cnt_records = mvkb.query_by_agent("Cnt")
        assert len(cnt_records) == 1
        assert cnt_records[0].round == 2

    def test_summary_for_candidate(self):
        """Test summary aggregation metrics for candidates."""
        mvkb = MVKB()
        mvkb.add(KnowledgeTuple(candidate="c1", hypothesis="h1", grounded_evidence={"claim": "support clue"}, local_support=0.9))
        mvkb.add(KnowledgeTuple(candidate="c1", hypothesis="h2", grounded_evidence={"claim": "contra clue"}, local_support=0.2))

        summary = mvkb.summary_for_candidate("c1")
        assert summary["candidate"] == "c1"
        assert summary["count"] == 2
        assert summary["mean_support"] == pytest.approx(0.55, abs=1e-4)
        assert summary["min_support"] == 0.2
        assert summary["max_support"] == 0.9
        assert "support clue" in summary["supporting_claims"]
        assert "contra clue" in summary["contradicting_claims"]

    def test_serialization_and_clear(self):
        """Test MVKB to_dict, from_dict, and clear."""
        mvkb = MVKB()
        mvkb.add(KnowledgeTuple(candidate="alpha", local_support=0.75))
        d = mvkb.to_dict()
        assert d["total_count"] == 1

        restored = MVKB.from_dict(d)
        assert len(restored) == 1
        assert restored.get_all()[0].candidate == "alpha"

        mvkb.clear()
        assert len(mvkb) == 0

