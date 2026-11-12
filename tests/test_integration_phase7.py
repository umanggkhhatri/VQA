"""
Cross-Phase Integration Test for Phase 7: PPO Meta-Controller & Mathematical RL Optimization.

Validates the complete full-stack integration (Phases 1-7):
1. Dual-import compatibility (both amgot_vqa and root convenience aliases).
2. Closed-loop RL training pipeline:
   - Rollout collection under dynamic action masking
   - Generalized Advantage Estimation (GAE)
   - Multi-epoch PPO policy and critic optimization
   - Checkpoint persistence and reload into fresh policy
3. Closed-loop deployment of trained policy in AMGoTEnv:
   - Multi-round hierarchical reasoning under policy guidance
   - Stage O mathematical reward tracking (Eq. 21-38)
   - Terminal decision & provenance explanation generation
   - Full §17 schema validation via validate_trace_dict
"""

import tempfile
from pathlib import Path
import pytest
import numpy as np
from PIL import Image
import torch

# 1. Dual-Import Verification
from amgot_vqa.controller import (
    HierarchicalActorCritic,
    ActorCriticPolicy,
    RewardEngine,
    RewardBreakdown,
    PPOTrainer,
    RolloutBuffer,
    STATE_DIM_483,
    STATE_DIM_128,
    DEFAULT_ACTION_DIM,
)
from controller import (
    HierarchicalActorCritic as RootHierarchicalActorCritic,
    ActorCriticPolicy as RootActorCriticPolicy,
    RewardEngine as RootRewardEngine,
    RewardBreakdown as RootRewardBreakdown,
    PPOTrainer as RootPPOTrainer,
    RolloutBuffer as RootRolloutBuffer,
    STATE_DIM_483 as RootSTATE_DIM_483,
)

from amgot_vqa.core.types import Sample
from amgot_vqa.core.config import PPOConfig
from amgot_vqa.env.amgot_env import AMGoTEnv
from amgot_vqa.utils.trace_logger import validate_trace_dict


class TestPhase7DualImports:
    """Verifies that all Phase 7 controller modules are importable from both amgot_vqa and root."""

    def test_dual_imports_identity(self):
        assert HierarchicalActorCritic is RootHierarchicalActorCritic
        assert ActorCriticPolicy is RootActorCriticPolicy
        assert RewardEngine is RootRewardEngine
        assert RewardBreakdown is RootRewardBreakdown
        assert PPOTrainer is RootPPOTrainer
        assert RolloutBuffer is RootRolloutBuffer
        assert STATE_DIM_483 == RootSTATE_DIM_483


class TestPhase7FullClosedLoopIntegration:
    """End-to-end integration: Training -> Checkpointing -> Inference -> Provenance -> Schema Validation."""

    @pytest.fixture
    def multimodal_sample(self) -> Sample:
        img = Image.new("RGB", (64, 64), color="red")
        return Sample(
            id="phase7_int_sample_01",
            dataset="scienceqa",
            image=img,
            question="What color is this square?",
            choices=["red", "blue", "green", "yellow"],
            answers=["red"],
        )

    def test_training_to_deployment_closed_loop(self, multimodal_sample: Sample):
        with tempfile.TemporaryDirectory() as tmp_dir:
            save_dir = Path(tmp_dir)

            # Step 1: Initialize Environment and Hierarchical Policy
            env = AMGoTEnv(max_rounds=4)
            policy = HierarchicalActorCritic(state_dim=STATE_DIM_483)

            cfg = PPOConfig(
                lr_actor=0.001,
                lr_critic=0.001,
                ppo_epochs=2,
                batch_size=4,
                max_episodes=3,
            )

            trainer = PPOTrainer(
                policy=policy,
                env=env,
                config=cfg,
                device="cpu",
            )

            # Step 2: Run PPO training across multiple episodes
            train_results = trainer.train(
                episodes=3,
                save_dir=save_dir,
                samples=[multimodal_sample],
            )

            assert train_results["total_episodes"] == 3
            final_ckpt = save_dir / "checkpoint_final.pt"
            assert final_ckpt.exists()

            # Step 3: Load fresh policy from checkpoint
            deployed_policy, meta = HierarchicalActorCritic.load_checkpoint(final_ckpt, device="cpu")
            assert deployed_policy.state_dim == STATE_DIM_483

            # Step 4: Run inference in AMGoTEnv with the deployed policy
            state, info = env.reset(sample=multimodal_sample)
            cand_texts = list(info["candidates"])
            trace_rounds = []
            done = False
            total_reward = 0.0

            reward_engine = RewardEngine(lambda_s=0.50, gamma=0.99)
            prev_beliefs = list(info["beliefs"])
            prev_faith = {c: 0.5 for c in cand_texts}

            for round_idx in range(4):
                mask = info.get("valid_action_mask")
                # Policy selects action conforming to valid mask
                action_idx, log_prob, val = deployed_policy.act(state, mask=mask, deterministic=True)
                assert mask[action_idx] is True or mask[action_idx] == 1

                next_state, reward, terminated, truncated, step_info = env.step(action_idx)
                done = terminated or truncated
                total_reward += float(reward)

                # Compute Stage O reward breakdown for this step
                curr_beliefs = step_info.get("updated_beliefs", prev_beliefs)
                curr_faith = step_info.get("updated_faithfulness", prev_faith)

                step_r, breakdown = reward_engine.compute_step_reward(
                    beliefs_curr=curr_beliefs,
                    beliefs_prev=prev_beliefs,
                    candidates=cand_texts,
                    sample=multimodal_sample,
                    faithfulness_curr=curr_faith,
                    faithfulness_prev=prev_faith,
                    is_terminal=done,
                    prediction=step_info.get("final_prediction"),
                )

                assert isinstance(breakdown, RewardBreakdown)
                assert isinstance(breakdown.to_dict(), dict)

                # Record round for §17 schema validation
                trace_rounds.append({
                    "t": round_idx + 1,
                    "state_summary": state.tolist()[:16],
                    "valid_actions": [i for i, v in enumerate(mask) if v],
                    "selected_action": step_info.get("action", {}).get("operation", "Invoke"),
                    "target": str(step_info.get("action", {}).get("target", "")),
                    "evidence": step_info.get("evidence", {}).get("claim", "Evidence claim"),
                    "issue": step_info.get("issue", "Issue formulation"),
                    "grounded_evidence": step_info.get("evidence", {}),
                    "novelty": step_info.get("novelty", {}),
                    "graph_delta": {"added_nodes": len(env.graph.nodes()), "added_edges": len(env.graph.edges())},
                    "beliefs_before": list(prev_beliefs),
                    "beliefs_after": list(curr_beliefs),
                    "progress": step_info.get("progress", {}),
                    "verification": step_info.get("verification", {}),
                    "reward_components": step_info.get("reward_components", {}),
                    "reward": float(reward),
                    "cost": float(step_info.get("reward_components", {}).get("action_cost", 0.05)),
                    "remaining_budget": float(step_info.get("budget", 9.5)),
                })

                state = next_state
                info = step_info
                prev_beliefs = curr_beliefs
                prev_faith = curr_faith

                if done:
                    break

            assert done is True
            assert len(trace_rounds) > 0

            # Step 5: Construct complete trace dictionary and validate schema (§17)
            terminal_artifacts = env._generate_terminal_artifacts()
            prov = terminal_artifacts["provenance_explanation"]
            term_dec = terminal_artifacts["terminal_decision"]

            trace_dict = {
                "sample_id": multimodal_sample.id,
                "dataset": multimodal_sample.dataset,
                "question": multimodal_sample.question,
                "prediction": term_dec["prediction"],
                "ground_truth": multimodal_sample.answers[0],
                "task_score": 1.0 if term_dec["prediction"] == multimodal_sample.answers[0] else 0.0,
                "candidates": [c.to_dict() for c in env.candidates],
                "rounds": trace_rounds,
                "termination_reason": step_info.get("termination_reason", "max_rounds_reached"),
                "final_supporting_subgraph": {
                    "nodes": prov["supporting_nodes"],
                    "edges": prov["supporting_edges"],
                },
                "provenance_explanation": prov,
                "runtime": 0.35,
                "tokens": {"total": 350, "prompt": 250, "completion": 100},
                "model_calls": len(trace_rounds),
                "seed": 42,
                "config_hash": "test_hash_phase7",
            }

            # Must satisfy all schema constraints without throwing
            validate_trace_dict(trace_dict)
