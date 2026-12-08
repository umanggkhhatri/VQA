"""
Unit tests for PPO Meta-Controller Training and Rollout Buffer.
Conforms strictly to RL_T.pdf (§5-8, Algorithm 1, Eq. 40-48, Table 3).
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

    def test_gae_handles_episode_boundaries(self):
        """Multi-episode buffer: GAE chain resets at done=True transitions."""
        buf = RolloutBuffer()
        # Episode 1: 2 transitions (done=True at t=1)
        buf.add(state=np.zeros(STATE_DIM_483, dtype=np.float32), action=0, reward=1.0, value=0.5, log_prob=-0.5, done=False)
        buf.add(state=np.zeros(STATE_DIM_483, dtype=np.float32), action=0, reward=2.0, value=0.6, log_prob=-0.5, done=True)
        # Episode 2: 2 transitions (done=True at t=3)
        buf.add(state=np.zeros(STATE_DIM_483, dtype=np.float32), action=0, reward=0.5, value=0.3, log_prob=-0.5, done=False)
        buf.add(state=np.zeros(STATE_DIM_483, dtype=np.float32), action=0, reward=1.5, value=0.4, log_prob=-0.5, done=True)

        buf.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95, normalize_adv=False)

        assert len(buf.advantages) == 4
        assert len(buf.returns) == 4
        # At done=True, non_terminal = 0, so delta = r - V (no bootstrap)
        # t=1 (done=True): delta = 2.0 - 0.6 = 1.4, A_1 = 1.4 (chain resets)
        assert pytest.approx(buf.advantages[1], abs=1e-4) == 1.4
        # t=3 (done=True): delta = 1.5 - 0.4 = 1.1
        assert pytest.approx(buf.advantages[3], abs=1e-4) == 1.1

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
            lr=0.001,
            lr_actor=0.001,
            lr_critic=0.001,
            ppo_epochs=2,
            batch_size=4,
            rollout_batch_size=8,  # Small for testing
            max_episodes=5,
        )
        return PPOTrainer(policy=policy, env=env, config=cfg, device="cpu")

    def test_collect_episode_does_not_compute_gae(self, trainer: PPOTrainer):
        """collect_episode only adds to buffer; GAE is NOT computed yet."""
        ep_info = trainer.collect_episode(max_steps=3)

        assert "total_reward" in ep_info
        assert "episode_length" in ep_info
        assert ep_info["episode_length"] > 0
        assert len(trainer.buffer) == ep_info["episode_length"]
        # GAE not yet computed
        assert len(trainer.buffer.advantages) == 0

    def test_collect_rollout_backward_compat(self, trainer: PPOTrainer):
        """Legacy collect_rollout computes GAE immediately (backward compat)."""
        rollout_info = trainer.collect_rollout(max_steps=3)
        assert len(trainer.buffer.advantages) == rollout_info["episode_length"]

    def test_train_step_gradient_update(self, trainer: PPOTrainer):
        # Collect episodes until buffer is reasonably full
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

    def test_single_learning_rate(self, trainer: PPOTrainer):
        """RL_T.pdf Table 3: Single learning rate for entire actor-critic."""
        assert trainer.lr == trainer.lr_actor == trainer.lr_critic
        # Check optimizer has single LR for all parameter groups
        for pg in trainer.optimizer.param_groups:
            assert pg["lr"] == trainer.lr

    def test_rollout_batch_collection(self, trainer: PPOTrainer):
        """
        Algorithm 1: Collect rollout_batch_size transitions across multiple
        episodes before PPO update.
        """
        trainer.buffer.clear()
        total_transitions = 0
        while total_transitions < trainer.rollout_batch_size:
            ep_info = trainer.collect_episode(max_steps=3)
            total_transitions += ep_info["episode_length"]

        assert len(trainer.buffer) >= trainer.rollout_batch_size

    def test_full_training_run_and_curves_logging(self, trainer: PPOTrainer):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)

            summary = trainer.train(episodes=5, save_dir=out_dir, eval_interval=1)

            assert summary["total_episodes"] <= 5
            assert summary["ppo_iterations"] >= 1
            assert (out_dir / "checkpoint_final.pt").exists()
            assert (out_dir / "training_curves.json").exists()

            with open(out_dir / "training_curves.json", "r", encoding="utf-8") as f:
                curves = json.load(f)

            assert len(curves) >= 1
            assert curves[0]["ppo_iteration"] == 1
            assert "reward" in curves[0]
            assert "policy_loss" in curves[0]
            assert "value_loss" in curves[0]
            assert "num_transitions" in curves[0]
