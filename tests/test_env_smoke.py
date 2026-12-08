"""
Smoke and behavioral tests for AMGoTEnv (Stage B - Stage N).

Verifies:
1. Environment initialization, reset(), and initial observation/mask.
2. Random-valid policy execution over multiple episodes.
3. Strict non-negative budget invariant and termination conditions.
4. Reward decomposition logging on every step.
5. Heuristic sequential policy (Invoke -> Expand -> Verify -> Stop).
6. Text-only sample processing in environment.
7. Terminal decision and provenance explanation artifact generation.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from amgot_vqa.backbones.embedder import get_embedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.controller.action_space import OperationType, ReasoningAction
from amgot_vqa.core.types import Sample
from amgot_vqa.env.amgot_env import AMGoTEnv


class TestAMGoTEnvBasics:
    """Tests environment lifecycle, reset(), and initial state."""

    @pytest.fixture
    def env(self):
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)
        return AMGoTEnv(
            vlm_client=vlm,
            llm_client=llm,
            embedder=embedder,
            max_budget=5.0,
            max_rounds=5,
        )

    def test_initial_reset(self, env):
        sample = Sample(
            id="smoke_reset_1",
            dataset="scienceqa",
            image=Image.new("RGB", (64, 64), color="blue"),
            question="What color is the square?",
            choices=["blue", "red"],
            answers=["blue"],
        )

        obs, info = env.reset(sample=sample)

        assert isinstance(obs, np.ndarray)
        assert obs.shape == (128,)
        assert obs.dtype == np.float32
        assert not np.isnan(obs).any()
        assert not np.isinf(obs).any()

        assert info["round"] == 0
        assert info["sample_id"] == "smoke_reset_1"
        assert len(info["candidates"]) >= 1
        assert len(info["beliefs"]) == len(info["candidates"])
        assert pytest.approx(sum(info["beliefs"]), abs=1e-3) == 1.0
        assert info["budget"] == 5.0

        # Mask at round 0: only Invoke and Stop are valid
        valid_mask = info["valid_action_mask"]
        assert isinstance(valid_mask, np.ndarray)
        assert valid_mask.shape == (env.action_space_size,)
        assert valid_mask.sum() == 7  # 6 Invoke + 1 Stop

    def test_initial_reset_483_dim(self, env):
        """RL_T.pdf Eq. (2)-(3): State dimension 483 when configured."""
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)
        env_483 = AMGoTEnv(
            vlm_client=vlm,
            llm_client=llm,
            embedder=embedder,
            max_budget=5.0,
            max_rounds=6,
            state_dim=483,
        )
        sample = Sample(
            id="smoke_reset_483",
            dataset="scienceqa",
            image=Image.new("RGB", (64, 64), color="blue"),
            question="What color is the square?",
            choices=["blue", "red"],
            answers=["blue"],
        )

        obs, info = env_483.reset(sample=sample)
        assert obs.shape == (483,)
        assert obs.dtype == np.float32
        assert not np.isnan(obs).any()
        assert not np.isinf(obs).any()

    def test_stepping_after_done_raises(self, env):
        env.reset()
        # Execute Stop
        stop_idx = env.action_space_size - 1
        _, _, terminated, _, _ = env.step(stop_idx)
        assert terminated is True

        with pytest.raises(RuntimeError):
            env.step(stop_idx)


class TestAMGoTEnvPolicies:
    """Tests policy execution within AMGoTEnv."""

    @pytest.fixture
    def env(self):
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)
        return AMGoTEnv(
            vlm_client=vlm,
            llm_client=llm,
            embedder=embedder,
            max_budget=2.0,
            max_rounds=4,
        )

    def test_random_valid_policy_episodes(self, env):
        """Runs 10 episodes under random-valid policy to ensure robustness."""
        valid_termination_reasons = {"stop_action", "budget_exhausted", "max_rounds_reached"}

        for ep in range(10):
            sample = Sample(
                id=f"random_ep_{ep}",
                dataset="okvqa",
                image=Image.new("RGB", (48, 48), color="red" if ep % 2 == 0 else "green"),
                question="What color is shown?",
                choices=["red", "green", "blue"],
                answers=["red" if ep % 2 == 0 else "green"],
            )

            obs, info = env.reset(sample=sample, seed=ep * 42)
            terminated = False
            truncated = False
            step_count = 0

            while not (terminated or truncated):
                valid_mask = info["valid_action_mask"]
                valid_indices = np.where(valid_mask)[0]
                assert len(valid_indices) > 0, "Valid action mask must never be empty"

                action_idx = int(np.random.choice(valid_indices))
                obs, reward, terminated, truncated, info = env.step(action_idx)
                step_count += 1

                # Invariants during episode
                assert obs.shape == (128,)
                assert not np.isnan(obs).any()
                assert not np.isinf(obs).any()
                assert info["budget"] >= 0.0
                assert "reward_components" in info
                assert "total_reward" in info["reward_components"]

            # Terminal assertions
            assert terminated is True
            assert info["termination_reason"] in valid_termination_reasons
            assert "prediction" in info
            assert "normalized_prediction" in info
            assert "terminal_decision" in info
            assert "provenance_explanation" in info

    def test_heuristic_sequential_deliberation(self, env):
        """
        Executes a targeted sequential policy:
        Round 1: Invoke A_vis
        Round 2: Expand on created node (or Invoke if no nodes)
        Round 3: Stop
        """
        sample = Sample(
            id="heuristic_test",
            dataset="scienceqa",
            image=Image.new("RGB", (64, 64), color="red"),
            question="What is the color?",
            choices=["red", "yellow"],
            answers=["red"],
        )

        obs0, info0 = env.reset(sample=sample)

        # 1. Invoke A_vis (action index 0)
        obs1, r1, term1, trunc1, info1 = env.step(0)
        assert not term1
        assert info1["round"] == 1
        assert info1["action"]["operation"] == "Invoke"
        assert len(env.graph.nodes()) > 0

        # 2. Verify or Expand
        mask1 = info1["valid_action_mask"]
        # Verify node 0
        verify_start = 6 + 10 + 10 + 10
        act2 = verify_start if mask1[verify_start] else 0
        obs2, r2, term2, trunc2, info2 = env.step(act2)
        assert info2["round"] == 2

        # 3. Stop action
        stop_act = env.action_space_size - 1
        obs3, r3, term3, trunc3, info3 = env.step(stop_act)
        assert term3 is True
        assert info3["termination_reason"] == "stop_action"

        # Check terminal artifacts
        assert info3["prediction"] in ["red", "yellow"]
        assert 0.0 <= info3["final_belief"] <= 1.0
        assert 0.0 <= info3["final_faithfulness"] <= 1.0

        prov = info3["provenance_explanation"]
        assert prov["sample_id"] == "heuristic_test"
        assert len(prov["executed_actions"]) >= 3
        assert len(prov["human_readable_summary"]) > 0

    def test_text_only_sample_execution(self, env):
        """Tests that text-only (MATH) sample deliberates without visual errors."""
        sample = Sample(
            id="text_only_test",
            dataset="scienceqa",
            image=None,  # No visual input
            question="Is 7 a prime number?",
            choices=["yes", "no"],
            answers=["yes"],
        )

        obs0, info0 = env.reset(sample=sample)
        assert obs0.shape == (128,)

        # Invoke A_log (index 5)
        obs1, r1, term1, trunc1, info1 = env.step(5)
        assert not np.isnan(obs1).any()
        assert info1["action"]["target"] == "Log"

        # Stop
        stop_act = env.action_space_size - 1
        obs2, r2, term2, trunc2, info2 = env.step(stop_act)
        assert term2 is True
        assert "provenance_explanation" in info2

    def test_budget_exhaustion_terminates(self):
        """Tests that small budget naturally halts deliberation."""
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)

        env = AMGoTEnv(
            vlm_client=vlm,
            llm_client=llm,
            embedder=embedder,
            max_budget=0.10,  # Exactly enough for one Invoke (cost 0.10)
            max_rounds=5,
        )

        sample = Sample(
            id="budget_exhaust_test",
            dataset="okvqa",
            image=Image.new("RGB", (32, 32), color="red"),
            question="What is this?",
            answers=["apple"],
        )

        obs0, info0 = env.reset(sample=sample)
        # Invoke A_vis costs 0.10 -> budget becomes 0.0 -> episode terminates
        obs1, r1, term1, trunc1, info1 = env.step(0)
        assert term1 is True
        assert info1["termination_reason"] == "budget_exhausted"
        assert info1["budget"] == 0.0

