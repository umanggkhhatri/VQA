"""
Unit tests for Phase 7: PPO Meta-Controller Training and Rollout Buffer.
Conforms strictly to RL_T.pdf (§5, Algorithm 1, Eq. 40-48).
"""

import json
import tempfile
from pathlib import Path
import pytest
import numpy as np
import torch

from amgot_vqa.controller.policy import HierarchicalActorCritic, STATE_DIM_483, DEFAULT_ACTION_DIM
from amgot_vqa.controller.train_controller import RolloutBuffer, PPOTrainer
from amgot_vqa.core.config import PPOConfig
from amgot_vqa.env.amgot_env import AMGoTEnv


class TestRolloutBuffer:
    def test_buffer_add_and_clear(self):
        buf = RolloutBuffer()
        assert len(buf) == 0

        state = np.zeros(STATE_DIM_483, dtype=np.float32)
        buf.add(state=state, action=2, reward=1.0, value=0.5, log_prob=-1.2, done=False)
        assert len(buf) == 1

        buf.clear()
        assert len(buf) == 0

    def test_gae_computation_and_normalization(self):
        buf = RolloutBuffer()
        # Add 3 transitions
        for i in range(3):
            s = np.zeros(STATE_DIM_483, dtype=np.float32)
            buf.add(state=s, action=0, reward=1.0, value=float(i), log_prob=-0.5, done=(i == 2))

        buf.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95, normalize_adv=True)

        assert len(buf.advantages) == 3
        assert len(buf.returns) == 3
        # Check normalized mean is ~0.0
        adv_mean = float(np.mean(buf.advantages))
        assert pytest.approx(adv_mean, abs=1e-5) == 0.0

    def test_minibatch_generator(self):
        buf = RolloutBuffer()
        for i in range(10):
            s = np.ones(STATE_DIM_483, dtype=np.float32) * i
            buf.add(state=s, action=i % DEFAULT_ACTION_DIM, reward=0.5, value=1.0, log_prob=-0.2, done=False)

        buf.compute_returns_and_advantages(last_value=1.0, normalize_adv=False)

        device = torch.device("cpu")
        batches = list(buf.get_batches(batch_size=4, device=device))
        # 10 samples with batch_size 4 -> 3 batches (sizes 4, 4, 2)
        assert len(batches) == 3
        assert batches[0][0].shape == (4, STATE_DIM_483)
        assert batches[0][1].shape == (4,)
        assert batches[2][0].shape == (2, STATE_DIM_483)


class TestPPOTrainer:
    @pytest.fixture
    def env(self) -> AMGoTEnv:
        return AMGoTEnv(max_rounds=3)

    @pytest.fixture
    def policy(self) -> HierarchicalActorCritic:
        torch.manual_seed(42)
        return HierarchicalActorCritic(state_dim=STATE_DIM_483)

    @pytest.fixture
    def trainer(self, policy: HierarchicalActorCritic, env: AMGoTEnv) -> PPOTrainer:
        cfg = PPOConfig(
            lr_actor=0.001,
            lr_critic=0.001,
            ppo_epochs=2,
            batch_size=4,
            max_episodes=5,
        )
        return PPOTrainer(policy=policy, env=env, config=cfg, device="cpu")

    def test_collect_rollout(self, trainer: PPOTrainer):
        rollout_info = trainer.collect_rollout(max_steps=3)

        assert "total_reward" in rollout_info
        assert "episode_length" in rollout_info
        assert rollout_info["episode_length"] > 0
        assert len(trainer.buffer) == rollout_info["episode_length"]
        assert len(trainer.buffer.advantages) == rollout_info["episode_length"]

    def test_train_step_gradient_update(self, trainer: PPOTrainer):
        # Collect 1 rollout
        trainer.collect_rollout(max_steps=3)
        assert len(trainer.buffer) > 0

        # Snapshot weights before step
        weights_before = trainer.policy.encoder[0].weight.clone()

        metrics = trainer.train_step()

        assert "policy_loss" in metrics
        assert "value_loss" in metrics
        assert "entropy" in metrics
        assert "approx_kl" in metrics
        assert len(trainer.buffer) == 0  # Buffer must be cleared after update

        # Check weights have been updated by gradients
        weights_after = trainer.policy.encoder[0].weight
        assert not torch.equal(weights_before, weights_after)

    def test_full_training_run_and_curves_logging(self, trainer: PPOTrainer):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)

            summary = trainer.train(episodes=3, save_dir=out_dir, eval_interval=1)

            assert summary["total_episodes"] == 3
            assert (out_dir / "checkpoint_final.pt").exists()
            assert (out_dir / "training_curves.json").exists()

            with open(out_dir / "training_curves.json", "r", encoding="utf-8") as f:
                curves = json.load(f)

            assert len(curves) == 3
            assert curves[0]["episode"] == 1
            assert "reward" in curves[0]
            assert "policy_loss" in curves[0]
            assert "value_loss" in curves[0]

