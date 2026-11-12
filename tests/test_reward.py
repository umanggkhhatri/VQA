"""
Unit tests for Phase 7: Stage O Mathematical Reward Engine.
Conforms strictly to RL_T.pdf (§4, Eq. 21-38).
"""

import pytest
import numpy as np
from PIL import Image

from amgot_vqa.controller.reward import RewardEngine, RewardBreakdown
from amgot_vqa.core.types import Sample
from amgot_vqa.got.graph import ReasoningGraph, GoTNode


@pytest.fixture
def multimodal_sample() -> Sample:
    img = Image.new("RGB", (64, 64), color="red")
    return Sample(
        id="sample_test_rew",
        dataset="scienceqa",
        image=img,
        question="What color is this square?",
        choices=["red", "blue", "green"],
        answers=["red"],
    )


@pytest.fixture
def text_only_sample() -> Sample:
    return Sample(
        id="sample_text_rew",
        dataset="math",
        image=None,
        question="What is 2 + 2?",
        choices=["3", "4", "5"],
        answers=["4"],
    )


@pytest.fixture
def reward_engine() -> RewardEngine:
    return RewardEngine(
        lambda_s=0.50,
        gamma=0.99,
        lambda_f=0.05,
        lambda_g=0.01,
        lambda_u=0.01,
        lambda_c=0.03,
        lambda_d=0.02,
        lambda_v=0.05,
        lambda_TF=0.15,
    )


class TestCandidateScoresAndPotentials:
    def test_candidate_scores_scienceqa(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue", "green"]
        scores = reward_engine.compute_candidate_scores(candidates, multimodal_sample)
        assert np.array_equal(scores, np.array([1.0, 0.0, 0.0]))

    def test_correctness_potential_computation(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue", "green"]
        scores = reward_engine.compute_candidate_scores(candidates, multimodal_sample)
        beliefs = [0.8, 0.1, 0.1]
        phi = reward_engine.compute_correctness_potential(beliefs, scores)
        # Phi = 0.8 * 1.0 + 0.1 * 0.0 + 0.1 * 0.0 = 0.8
        assert pytest.approx(phi, abs=1e-5) == 0.8


class TestPotentialBasedShaping:
    def test_non_terminal_potential_shaping(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue", "green"]
        b_prev = [0.33, 0.33, 0.34]  # Phi_prev = 0.33
        b_curr = [0.80, 0.10, 0.10]  # Phi_curr = 0.80

        total_r, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b_curr,
            beliefs_prev=b_prev,
            candidates=candidates,
            sample=multimodal_sample,
            faithfulness_curr={"red": 0.9, "blue": 0.2, "green": 0.2},
            faithfulness_prev={"red": 0.5, "blue": 0.5, "green": 0.5},
            is_terminal=False,
        )

        expected_shaping = 0.50 * (0.99 * 0.80 - 0.33)
        assert pytest.approx(breakdown.potential_shaping, abs=1e-4) == expected_shaping

    def test_absorbing_terminal_zero_potential(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        """Eq. 24: Terminal absorbing state has Phi(S_terminal) strictly zero."""
        candidates = ["red", "blue", "green"]
        b_prev = [0.70, 0.15, 0.15]
        b_curr = [0.90, 0.05, 0.05]

        total_r, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b_curr,
            beliefs_prev=b_prev,
            candidates=candidates,
            sample=multimodal_sample,
            faithfulness_curr={"red": 0.9, "blue": 0.2, "green": 0.2},
            faithfulness_prev={"red": 0.8, "blue": 0.3, "green": 0.3},
            is_terminal=True,
            prediction="red",
        )

        # On terminal step, phi_next = 0.0, so shaping = lambda_s * (0 - phi_t) = 0.50 * (-0.70) = -0.35
        expected_shaping = 0.50 * (0.0 - 0.70)
        assert pytest.approx(breakdown.potential_shaping, abs=1e-4) == expected_shaping


class TestFaithfulnessAndVisualMasking:
    def test_faithfulness_gain_multimodal(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue"]
        b_prev = [0.5, 0.5]
        b_curr = [0.5, 0.5]
        f_prev = {"red": 0.4, "blue": 0.4}
        f_curr = {"red": 0.8, "blue": 0.8}

        _, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b_curr,
            beliefs_prev=b_prev,
            candidates=candidates,
            sample=multimodal_sample,
            faithfulness_curr=f_curr,
            faithfulness_prev=f_prev,
            is_terminal=False,
        )

        # Delta F = 0.8 - 0.4 = 0.4. lambda_f = 0.05. gain = 0.05 * 0.4 = 0.02
        assert pytest.approx(breakdown.faithfulness_gain, abs=1e-4) == 0.02

    def test_faithfulness_masked_on_text_only(self, reward_engine: RewardEngine, text_only_sample: Sample):
        """Eq. 26: m = 0 for text-only questions, so visual faithfulness gain is 0."""
        candidates = ["3", "4", "5"]
        b = [0.1, 0.8, 0.1]
        f_prev = {"3": 0.2, "4": 0.2, "5": 0.2}
        f_curr = {"3": 0.9, "4": 0.9, "5": 0.9}

        _, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b,
            beliefs_prev=b,
            candidates=candidates,
            sample=text_only_sample,
            faithfulness_curr=f_curr,
            faithfulness_prev=f_prev,
            is_terminal=False,
        )

        assert breakdown.faithfulness_gain == 0.0


class TestComputationalCostAndPenalties:
    def test_normalized_computational_cost(self, reward_engine: RewardEngine):
        # 1 call, 300 tokens: 0.5 * min(1, 1/3) + 0.5 * min(1, 300/1500) = 0.5 * (1/3) + 0.5 * (0.2) = 0.16667 + 0.10 = 0.26667
        c = reward_engine.compute_computational_cost(num_calls=1, num_tokens=300)
        assert pytest.approx(c, abs=1e-4) == (1.0 / 6.0 + 0.1)

    def test_redundancy_penalty_when_chi_zero(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue"]
        b = [0.5, 0.5]
        _, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b,
            beliefs_prev=b,
            candidates=candidates,
            sample=multimodal_sample,
            faithfulness_curr={"red": 0.5, "blue": 0.5},
            chi=0,  # Redundant!
            is_terminal=False,
        )

        # lambda_d = 0.02, d_red = 1 - 0 = 1 -> penalty = -0.02
        assert pytest.approx(breakdown.redundancy_penalty, abs=1e-5) == -0.02

    def test_verification_failure_penalty(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue"]
        b = [0.5, 0.5]
        node1 = GoTNode(node_id="n1", candidate="red", hypothesis="claim 1")
        node2 = GoTNode(node_id="n2", candidate="red", hypothesis="claim 2")

        _, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b,
            beliefs_prev=b,
            candidates=candidates,
            sample=multimodal_sample,
            faithfulness_curr={"red": 0.5, "blue": 0.5},
            new_nodes=[node1, node2],
            failing_nodes=["n1"],  # 1 out of 2 failed -> v_t = 0.5
            is_terminal=False,
        )

        # lambda_v = 0.05, penalty = -0.05 * 0.5 = -0.025
        assert pytest.approx(breakdown.verification_penalty, abs=1e-5) == -0.025


class TestTerminalRewardAndBreakdown:
    def test_terminal_reward_correct_and_faithful(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue"]
        b = [0.9, 0.1]
        _, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b,
            beliefs_prev=b,
            candidates=candidates,
            sample=multimodal_sample,
            faithfulness_curr={"red": 0.8, "blue": 0.2},
            is_terminal=True,
            prediction="red",
            final_faithfulness=0.8,
        )

        # Correct answer -> A_T = 1.0. Visual question -> m = 1.0.
        # R_T = A_T + lambda_TF * m * A_T * F = 1.0 + 0.15 * 1.0 * 1.0 * 0.8 = 1.0 + 0.12 = 1.12
        assert pytest.approx(breakdown.terminal_reward, abs=1e-4) == 1.12

    def test_breakdown_dictionary_and_action_cost_alias(self, reward_engine: RewardEngine, multimodal_sample: Sample):
        candidates = ["red", "blue"]
        b = [0.5, 0.5]
        _, breakdown = reward_engine.compute_step_reward(
            beliefs_curr=b,
            beliefs_prev=b,
            candidates=candidates,
            sample=multimodal_sample,
            faithfulness_curr={"red": 0.5, "blue": 0.5},
            is_terminal=False,
        )

        d = breakdown.to_dict()
        assert "total_reward" in d
        assert "potential_shaping" in d
        assert "action_cost" in d  # Backward compatibility alias
        assert "computation_penalty" in d
        assert breakdown.action_cost == breakdown.computation_penalty
