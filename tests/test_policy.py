"""
Unit tests for Phase 7: Hierarchical Actor-Critic Policy Network.
Conforms strictly to RL_T.pdf (§3, Eq. 6-13).
"""

import tempfile
from pathlib import Path
import pytest
import numpy as np
import torch

from amgot_vqa.controller.policy import (
    HierarchicalActorCritic,
    ActorCriticPolicy,
    STATE_DIM_483,
    STATE_DIM_128,
    DEFAULT_ACTION_DIM,
    HIDDEN_DIM,
)


@pytest.fixture
def policy_483() -> HierarchicalActorCritic:
    torch.manual_seed(42)
    return HierarchicalActorCritic(state_dim=STATE_DIM_483, hidden_dim=HIDDEN_DIM)


@pytest.fixture
def policy_128() -> HierarchicalActorCritic:
    torch.manual_seed(42)
    return HierarchicalActorCritic(state_dim=STATE_DIM_128, hidden_dim=HIDDEN_DIM)


class TestPolicyArchitecture:
    def test_forward_pass_483_dim(self, policy_483: HierarchicalActorCritic):
        batch_size = 4
        state = torch.randn(batch_size, STATE_DIM_483)
        logits, value = policy_483(state)

        assert logits.shape == (batch_size, DEFAULT_ACTION_DIM)
        assert value.shape == (batch_size,)

    def test_forward_pass_128_dim_backward_compatibility(self, policy_483: HierarchicalActorCritic):
        """Passing a 128-dim state to a 483-dim policy auto-zero-pads properly."""
        state_128 = np.random.randn(STATE_DIM_128).astype(np.float32)
        action_idx, log_prob, val = policy_483.act(state_128)

        assert 0 <= action_idx < DEFAULT_ACTION_DIM
        assert isinstance(log_prob, float)
        assert isinstance(val, float)

    def test_shared_encoder_representation(self, policy_483: HierarchicalActorCritic):
        state = torch.randn(1, STATE_DIM_483)
        h_t = policy_483.encoder(state)
        assert h_t.shape == (1, HIDDEN_DIM)

    def test_critic_value_estimation(self, policy_483: HierarchicalActorCritic):
        state = np.random.randn(STATE_DIM_483).astype(np.float32)
        val = policy_483.get_value(state)
        assert isinstance(val, float)
        assert not np.isnan(val)


class TestDynamicActionMasking:
    def test_masked_actions_have_zero_probability(self, policy_483: HierarchicalActorCritic):
        state = np.random.randn(STATE_DIM_483).astype(np.float32)

        # Allow only action indices 5 and 10
        mask = np.zeros(DEFAULT_ACTION_DIM, dtype=bool)
        mask[5] = True
        mask[10] = True

        # Sample multiple times, all actions must strictly be either 5 or 10
        for _ in range(20):
            action, log_prob, _ = policy_483.act(state, mask=mask, deterministic=False)
            assert action in (5, 10)
            assert log_prob <= 0.0

    def test_deterministic_action_selection(self, policy_483: HierarchicalActorCritic):
        state = np.random.randn(STATE_DIM_483).astype(np.float32)
        mask = np.ones(DEFAULT_ACTION_DIM, dtype=bool)

        a1, _, _ = policy_483.act(state, mask=mask, deterministic=True)
        a2, _, _ = policy_483.act(state, mask=mask, deterministic=True)
        assert a1 == a2

    def test_hierarchical_operation_masking(self, policy_483: HierarchicalActorCritic):
        state = torch.randn(1, STATE_DIM_483)
        op_mask = torch.tensor([[True, False, False, False, False, False]])
        op_logits, val = policy_483.compute_hierarchical_logits(state, op_mask=op_mask)

        assert op_logits.shape == (1, 6)
        # Masked operations must have very large negative logits (-1e9)
        assert float(op_logits[0, 1].detach().item()) <= -1e8
        assert float(op_logits[0, 0].detach().item()) > -1e8


class TestActionEvaluationAndCheckpointing:
    def test_evaluate_actions_shapes_and_gradients(self, policy_483: HierarchicalActorCritic):
        batch_size = 8
        states = torch.randn(batch_size, STATE_DIM_483)
        actions = torch.randint(0, DEFAULT_ACTION_DIM, (batch_size,))
        masks = torch.ones(batch_size, DEFAULT_ACTION_DIM, dtype=torch.bool)

        values, log_probs, entropy = policy_483.evaluate_actions(states, actions, masks=masks)

        assert values.shape == (batch_size,)
        assert log_probs.shape == (batch_size,)
        assert entropy.ndim == 0
        assert entropy.item() > 0.0

    def test_save_and_load_checkpoint_round_trip(self, policy_483: HierarchicalActorCritic):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "test_policy.pt"
            meta = {"iteration": 100, "best_reward": 4.5}

            policy_483.save_checkpoint(ckpt_path, metadata=meta)
            assert ckpt_path.exists()

            loaded_policy, loaded_meta = HierarchicalActorCritic.load_checkpoint(ckpt_path)

            assert loaded_meta["iteration"] == 100
            assert loaded_meta["best_reward"] == 4.5
            assert loaded_policy.state_dim == policy_483.state_dim

            # Verify predictions match exactly
            test_state = np.random.randn(STATE_DIM_483).astype(np.float32)
            val_orig = policy_483.get_value(test_state)
            val_loaded = loaded_policy.get_value(test_state)
            assert pytest.approx(val_orig, abs=1e-5) == val_loaded
