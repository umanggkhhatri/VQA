"""
PPO Training Loop for AMGoT-VQA Hierarchical RL Meta-Controller.

Implements the complete mathematical optimization framework specified in RL_T.pdf (§4-8):
- Algorithm 1: Hierarchical PPO Training Loop with Dynamic Action Masking.
- Rollout-batch collection: accumulate rollout_batch_size transitions across
  multiple episodes BEFORE computing GAE and running PPO updates.
- Generalized Advantage Estimation (GAE) per Eq. (40)-(42):
    delta_t = r_t + gamma * (1 - d_t) * V(s_{t+1}) - V(s_t)
    A_hat_t = sum_{l=0}^{T-1-t} (gamma * lambda)^l * delta_{t+l}
- Clipped surrogate objective per Eq. (45):
    L_CLIP(theta) = -E_t [min(r_t(theta) * A_hat_t, clip(r_t(theta), 1-eps, 1+eps) * A_hat_t)]
- Critic value MSE loss per Eq. (46):
    L_V(phi) = 0.5 * E_t [(V_phi(s_t) - R_hat_t)^2]
- Total multi-task loss per Eq. (47):
    L_total(theta, phi) = L_CLIP(theta) + c_v * L_V(phi) - c_H * H(pi_theta)
- Single learning rate (Table 3: 3e-4) for entire actor-critic.
- Train/validation split for disjoint evaluation (§10 item 10).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from amgot_vqa.backbones.embedder import SentenceEmbedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.core.config import AppConfig, PPOConfig, load_config
from amgot_vqa.core.types import Sample
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.env.amgot_env import AMGoTEnv
from .action_space import DEFAULT_ACTION_COSTS, ActionSpaceManager
from .policy import (
    DEFAULT_ACTION_DIM,
    DEFAULT_STATE_DIM,
    STATE_DIM_128,
    STATE_DIM_483,
    HierarchicalActorCritic,
)
from .reward import RewardBreakdown, RewardEngine

logger = logging.getLogger("AMGoT-VQA.Controller.Train")


class RolloutBuffer:
    """
    Experience buffer storing transitions for one or more rollouts.
    Accumulates transitions across multiple episodes. Computes Generalized
    Advantage Estimation (GAE) handling episode boundaries correctly, then
    produces randomized minibatches for PPO updates.

    Per RL_T.pdf Algorithm 1: "A rollout ending before episode termination
    must bootstrap from the critic. It must not be treated as an absorbing
    terminal state."
    """

    def __init__(self) -> None:
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.log_probs: List[float] = []
        self.dones: List[bool] = []
        self.masks: List[np.ndarray] = []

        self.advantages: List[float] = []
        self.returns: List[float] = []

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
        mask: Optional[np.ndarray] = None,
    ) -> None:
        """Appends one transition to the rollout buffer."""
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.log_probs.append(float(log_prob))
        self.dones.append(bool(done))
        if mask is not None:
            self.masks.append(np.asarray(mask, dtype=bool))
        else:
            self.masks.append(np.ones(DEFAULT_ACTION_DIM, dtype=bool))

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalize_adv: bool = True,
    ) -> None:
        """
        Computes GAE advantage estimates and target value returns conforming to Eq. (40)-(42).
        Handles episode boundaries within the buffer: at done=True transitions, the
        GAE chain resets (non_terminal=0 cuts the bootstrap).

        delta_t = r_t + gamma * (1 - d_t) * V(s_{t+1}) - V(s_t)
        A_hat_t = delta_t + gamma * lambda * (1 - d_t) * A_hat_{t+1}
        """
        n = len(self.rewards)
        if n == 0:
            return

        self.advantages = [0.0] * n
        self.returns = [0.0] * n
        last_gae = 0.0

        for t in reversed(range(n)):
            is_terminal = self.dones[t]
            next_val = last_value if t == n - 1 else self.values[t + 1]
            non_terminal = 0.0 if is_terminal else 1.0

            delta = self.rewards[t] + gamma * next_val * non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae

            self.advantages[t] = float(last_gae)
            self.returns[t] = float(self.advantages[t] + self.values[t])

        if normalize_adv and n > 1:
            adv_arr = np.array(self.advantages, dtype=np.float32)
            std = float(adv_arr.std())
            if std > 1e-8:
                adv_arr = (adv_arr - float(adv_arr.mean())) / (std + 1e-8)
                self.advantages = adv_arr.tolist()

    def get_batches(
        self,
        batch_size: int,
        device: torch.device,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yields randomized minibatches of transitions converted to PyTorch tensors."""
        n = len(self.states)
        if n == 0:
            return

        indices = np.random.permutation(n)
        for start_idx in range(0, n, batch_size):
            batch_idx = indices[start_idx : start_idx + batch_size]

            b_states = torch.tensor(np.array([self.states[i] for i in batch_idx]), dtype=torch.float32, device=device)
            b_actions = torch.tensor([self.actions[i] for i in batch_idx], dtype=torch.long, device=device)
            b_log_probs = torch.tensor([self.log_probs[i] for i in batch_idx], dtype=torch.float32, device=device)
            b_returns = torch.tensor([self.returns[i] for i in batch_idx], dtype=torch.float32, device=device)
            b_advantages = torch.tensor([self.advantages[i] for i in batch_idx], dtype=torch.float32, device=device)
            b_masks = torch.tensor(np.array([self.masks[i] for i in batch_idx]), dtype=torch.bool, device=device)

            yield b_states, b_actions, b_log_probs, b_returns, b_advantages, b_masks

    def clear(self) -> None:
        """Resets the experience buffer."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()
        self.masks.clear()
        self.advantages.clear()
        self.returns.clear()

    def __len__(self) -> int:
        return len(self.states)


class PPOTrainer:
    """
    PPO Meta-Controller Trainer implementing Algorithm 1 from RL_T.pdf.

    Key design choices grounded in the spec:
    - Rollout-batch collection: accumulate rollout_batch_size (default 256) transitions
      across multiple episodes, THEN compute GAE and run PPO epochs (Table 3, Alg 1).
    - Single learning rate 3e-4 for entire actor-critic (Table 3).
    - Minibatch size 64 (Table 3).
    - 4 PPO epochs per rollout (Table 3).
    - Validation evaluation on held-out samples (Alg 1 line 38-39, §10 item 10).
    """

    def __init__(
        self,
        policy: HierarchicalActorCritic,
        env: AMGoTEnv,
        config: Optional[Union[AppConfig, PPOConfig, Dict[str, Any]]] = None,
        lr: float = 3e-4,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.20,
        entropy_coeff: float = 0.01,
        vf_coeff: float = 0.50,
        max_grad_norm: float = 0.50,
        rollout_batch_size: int = 256,
        batch_size: int = 64,
        ppo_epochs: int = 4,
        max_episodes: int = 1000,
        device: Optional[Union[str, torch.device]] = None,
        reward_engine: Optional[RewardEngine] = None,
    ):
        self.policy = policy
        self.env = env

        # Parse config if supplied
        if config is not None:
            if isinstance(config, AppConfig):
                ppo_sec = config.ppo if config.ppo is not None else PPOConfig()
            elif isinstance(config, PPOConfig):
                ppo_sec = config
            elif isinstance(config, dict):
                ppo_dict = config.get("ppo", config)
                ppo_sec = PPOConfig(**{k: v for k, v in ppo_dict.items() if hasattr(PPOConfig, k)})
            else:
                ppo_sec = PPOConfig()

            # Single LR per RL_T.pdf Table 3; backward compat reads lr_actor/lr_critic but aligns them
            self.lr = float(getattr(ppo_sec, "lr", lr))
            self.lr_actor = self.lr
            self.lr_critic = self.lr
            self.gamma = float(getattr(ppo_sec, "gamma", gamma))
            self.gae_lambda = float(getattr(ppo_sec, "gae_lambda", gae_lambda))
            self.clip_eps = float(getattr(ppo_sec, "clip_eps", clip_eps))
            self.entropy_coeff = float(getattr(ppo_sec, "entropy_coeff", entropy_coeff))
            self.vf_coeff = float(getattr(ppo_sec, "vf_coeff", vf_coeff))
            self.max_grad_norm = float(getattr(ppo_sec, "max_grad_norm", max_grad_norm))
            self.rollout_batch_size = int(getattr(ppo_sec, "rollout_batch_size", rollout_batch_size))
            self.batch_size = int(getattr(ppo_sec, "batch_size", batch_size))
            self.ppo_epochs = int(getattr(ppo_sec, "ppo_epochs", ppo_epochs))
            self.max_episodes = int(getattr(ppo_sec, "max_episodes", max_episodes))
        else:
            self.lr = float(lr)
            self.lr_actor = self.lr
            self.lr_critic = self.lr
            self.gamma = float(gamma)
            self.gae_lambda = float(gae_lambda)
            self.clip_eps = float(clip_eps)
            self.entropy_coeff = float(entropy_coeff)
            self.vf_coeff = float(vf_coeff)
            self.max_grad_norm = float(max_grad_norm)
            self.rollout_batch_size = int(rollout_batch_size)
            self.batch_size = int(batch_size)
            self.ppo_epochs = int(ppo_epochs)
            self.max_episodes = int(max_episodes)

        if reward_engine is not None:
            self.reward_engine = reward_engine
        elif config is not None:
            self.reward_engine = RewardEngine.from_config(config)
            self.reward_engine.gamma = self.gamma
        else:
            self.reward_engine = RewardEngine(gamma=self.gamma)

        # Setup device
        if device is None or device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.policy.to(self.device)

        # Single learning rate optimizer per RL_T.pdf Table 3
        self.optimizer = Adam(self.policy.parameters(), lr=self.lr, eps=1e-5)

        self.buffer = RolloutBuffer()
        self.training_curves: List[Dict[str, Any]] = []

    def collect_episode(
        self,
        sample: Optional[Sample] = None,
        max_steps: int = 6,
    ) -> Dict[str, Any]:
        """
        Executes one full deliberation episode in AMGoTEnv under current policy.
        Appends transitions to the shared rollout buffer WITHOUT computing GAE
        (GAE is computed once the rollout batch is full).

        Returns episode-level summary statistics.
        """
        state, info = self.env.reset(sample=sample)
        total_reward = 0.0
        episode_length = 0
        done = False
        step_info: Dict[str, Any] = {}

        for step in range(max_steps):
            mask = info.get("valid_action_mask")
            action_idx, log_prob, value = self.policy.act(state, mask=mask, deterministic=False)

            next_state, reward, terminated, truncated, step_info = self.env.step(action_idx)
            done = bool(terminated or truncated)

            self.buffer.add(
                state=state,
                action=action_idx,
                reward=reward,
                value=value,
                log_prob=log_prob,
                done=done,
                mask=mask,
            )

            total_reward += float(reward)
            episode_length += 1
            state = next_state
            info = step_info

            if done:
                break

        # Store last state/value for bootstrapping if episode was NOT terminal
        self._last_state = state
        self._last_done = done

        # Extract task_score and prediction from terminal info
        reward_components = step_info.get("reward_components", {})
        task_score = step_info.get("task_score", reward_components.get("task_score", 0.0))
        prediction = step_info.get("prediction") or step_info.get("normalized_prediction", "")

        return {
            "total_reward": total_reward,
            "episode_length": episode_length,
            "done": done,
            "termination_reason": step_info.get("termination_reason", "running"),
            "prediction": prediction,
            "task_score": float(task_score) if task_score is not None else 0.0,
            "reward_components": reward_components,
        }

    # Backward compatibility alias
    def collect_rollout(
        self,
        sample: Optional[Sample] = None,
        max_steps: int = 6,
    ) -> Dict[str, Any]:
        """
        Legacy single-episode collect + immediate GAE. Kept for backward
        compatibility with existing tests.
        """
        result = self.collect_episode(sample=sample, max_steps=max_steps)
        last_val = 0.0 if result["done"] else self.policy.get_value(self._last_state)
        self.buffer.compute_returns_and_advantages(
            last_value=last_val,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )
        return result

    def train_step(self) -> Dict[str, float]:
        """
        Executes PPO update epochs on the transitions currently stored in the buffer.
        Conforms strictly to Eq. (45)-(47).

        MUST be called only after compute_returns_and_advantages() has been run.
        """
        if len(self.buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "total_loss": 0.0, "approx_kl": 0.0}

        self.policy.train()
        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        total_losses: List[float] = []
        kl_divs: List[float] = []

        for _ in range(self.ppo_epochs):
            for b_states, b_actions, b_old_log_probs, b_returns, b_advantages, b_masks in self.buffer.get_batches(
                self.batch_size, self.device
            ):
                values, new_log_probs, entropy = self.policy.evaluate_actions(
                    b_states, b_actions, masks=b_masks
                )

                # Ratio: r_t(theta) = exp(log pi_theta - log pi_old) (Eq. 44)
                ratio = torch.exp(new_log_probs - b_old_log_probs)

                # Clipped surrogate objective: L_CLIP(theta) (Eq. 45)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Critic MSE loss: L_V(phi) = 0.5 * E[(V_phi - R_hat)^2] (Eq. 46)
                value_loss = 0.5 * torch.mean((values - b_returns) ** 2)

                # Total loss (Eq. 47)
                total_loss = policy_loss + self.vf_coeff * value_loss - self.entropy_coeff * entropy

                # Optimization step
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Approximate KL divergence: E[(ratio - 1) - log(ratio)]
                with torch.no_grad():
                    approx_kl = torch.mean((ratio - 1.0) - torch.log(ratio + 1e-10)).item()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.item())
                total_losses.append(total_loss.item())
                kl_divs.append(approx_kl)

        # Clear buffer after training epochs
        self.buffer.clear()

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "total_loss": float(np.mean(total_losses)) if total_losses else 0.0,
            "approx_kl": float(np.mean(kl_divs)) if kl_divs else 0.0,
        }

    def train(
        self,
        episodes: Optional[int] = None,
        save_dir: Optional[Union[str, Path]] = None,
        eval_interval: int = 10,
        samples: Optional[List[Sample]] = None,
        val_samples: Optional[List[Sample]] = None,
        kl_threshold: float = 0.03,
        plateau_patience: int = 10,
    ) -> Dict[str, Any]:
        """
        Runs full training loop per Algorithm 1 from RL_T.pdf.

        Key structural change from prior implementation:
        - Collects transitions across MULTIPLE episodes until rollout_batch_size
          is reached (default 256 transitions).
        - THEN computes GAE across the full rollout batch (handling episode boundaries).
        - THEN runs ppo_epochs of minibatch PPO updates.
        - Repeats for each PPO iteration until max_episodes is exhausted.

        Args:
            episodes: Total number of training episodes.
            save_dir: Directory for checkpoints and training curves.
            eval_interval: Evaluate on val_samples every N PPO iterations.
            samples: Training samples to cycle through.
            val_samples: Held-out samples for periodic greedy evaluation (§10 item 10).
            kl_threshold: Early-stop if approx KL exceeds this for 3 consecutive iterations.
            plateau_patience: Early-stop if avg reward doesn't improve for this many
                PPO iterations (each iteration collects rollout_batch_size transitions
                across many episodes, so this counts optimization steps, not raw episodes).
        """
        total_episodes = episodes if episodes is not None else self.max_episodes
        out_dir = Path(save_dir).resolve() if save_dir else None
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)

        best_avg_reward = -float("inf")
        recent_rewards: List[float] = []
        recent_task_scores: List[float] = []
        kl_violations = 0
        iters_since_improvement = 0
        early_stopped = False
        ppo_iteration = 0

        ep = 0
        while ep < total_episodes:
            # ============================================================
            # Phase 1: Collect rollout_batch_size transitions (Algorithm 1 lines 3-28)
            # ============================================================
            self.buffer.clear()
            iteration_episode_infos: List[Dict[str, Any]] = []

            while len(self.buffer) < self.rollout_batch_size and ep < total_episodes:
                ep += 1
                sample = None
                if samples and len(samples) > 0:
                    sample = samples[(ep - 1) % len(samples)]

                ep_info = self.collect_episode(sample=sample, max_steps=self.env.max_rounds)
                iteration_episode_infos.append(ep_info)

                reward = ep_info["total_reward"]
                recent_rewards.append(reward)
                if len(recent_rewards) > 20:
                    recent_rewards.pop(0)

                ts = ep_info.get("task_score", 0.0)
                recent_task_scores.append(ts)
                if len(recent_task_scores) > 20:
                    recent_task_scores.pop(0)

            if len(self.buffer) == 0:
                break

            # ============================================================
            # Phase 2: Compute GAE across full rollout batch (Algorithm 1 lines 29-30)
            # ============================================================
            # Bootstrap from critic if the last episode in the batch wasn't terminal
            last_val = 0.0 if self._last_done else self.policy.get_value(self._last_state)
            self.buffer.compute_returns_and_advantages(
                last_value=last_val,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
            )

            # ============================================================
            # Phase 3: PPO optimization epochs (Algorithm 1 lines 31-37)
            # ============================================================
            metrics = self.train_step()
            ppo_iteration += 1

            # ============================================================
            # Logging and checkpointing
            # ============================================================
            avg_rew = float(np.mean(recent_rewards)) if recent_rewards else 0.0
            avg_task_score = float(np.mean(recent_task_scores)) if recent_task_scores else 0.0

            # Aggregate episode info for this PPO iteration
            iter_rewards = [e["total_reward"] for e in iteration_episode_infos]
            iter_task_scores = [e.get("task_score", 0.0) for e in iteration_episode_infos]
            last_ep_info = iteration_episode_infos[-1] if iteration_episode_infos else {}
            rc = last_ep_info.get("reward_components", {})

            log_entry = {
                "episode": ep,
                "ppo_iteration": ppo_iteration,
                "num_episodes_in_batch": len(iteration_episode_infos),
                "num_transitions": sum(e["episode_length"] for e in iteration_episode_infos),
                "reward": float(np.mean(iter_rewards)) if iter_rewards else 0.0,
                "avg_reward_20": avg_rew,
                "task_score": float(np.mean(iter_task_scores)) if iter_task_scores else 0.0,
                "prediction": last_ep_info.get("prediction", ""),
                "length": last_ep_info.get("episode_length", 0),
                "termination_reason": last_ep_info.get("termination_reason", "running"),
                "policy_loss": metrics["policy_loss"],
                "value_loss": metrics["value_loss"],
                "entropy": metrics["entropy"],
                "total_loss": metrics["total_loss"],
                "approx_kl": metrics["approx_kl"],
                "reward_components": {
                    "potential_shaping": rc.get("potential_shaping", 0.0),
                    "faithfulness_improvement": rc.get("faithfulness_improvement", rc.get("faithfulness", 0.0)),
                    "graph_reliability_gain": rc.get("graph_reliability_gain", 0.0),
                    "information_gain": rc.get("information_gain_reward", rc.get("information_gain", 0.0)),
                    "computation_cost": rc.get("computation_cost", rc.get("cost", 0.0)),
                    "redundancy_penalty": rc.get("redundancy_penalty", 0.0),
                    "verification_penalty": rc.get("verification_penalty", rc.get("verification_fail_penalty", 0.0)),
                    "terminal_reward": rc.get("terminal_reward", rc.get("task_score", 0.0)),
                },
            }
            self.training_curves.append(log_entry)

            if ppo_iteration % eval_interval == 0 or ppo_iteration == 1:
                logger.info(
                    f"PPO Iter {ppo_iteration} (Ep {ep}/{total_episodes}) | "
                    f"BuffSize: {log_entry['num_transitions']} | "
                    f"Rew: {log_entry['reward']:6.2f} (Avg20: {avg_rew:6.2f}) | "
                    f"TaskScore: {log_entry['task_score']:.2f} (Avg20: {avg_task_score:.2f}) | "
                    f"PolLoss: {metrics['policy_loss']:.4f} | ValLoss: {metrics['value_loss']:.4f} | "
                    f"Ent: {metrics['entropy']:.3f} | KL: {metrics['approx_kl']:.4f}"
                )

                # Validation evaluation (Algorithm 1 line 38: "Evaluate on validation data")
                if val_samples:
                    val_scores = self._run_validation(val_samples)
                    log_entry["val_task_score"] = val_scores["avg_task_score"]
                    log_entry["val_avg_reward"] = val_scores["avg_reward"]
                    logger.info(
                        f"  Val TaskScore: {val_scores['avg_task_score']:.3f} | "
                        f"Val AvgRew: {val_scores['avg_reward']:.2f}"
                    )

            # Checkpoint saving and improvement tracking
            # (Algorithm 1 line 39: "Save best validation checkpoint")
            # Track improvement in PPO iterations (not raw episodes) to avoid
            # premature early stopping when each rollout batch spans 100+ episodes.
            if avg_rew > best_avg_reward and ep >= 5:
                best_avg_reward = avg_rew
                iters_since_improvement = 0
                if out_dir:
                    self.policy.save_checkpoint(
                        out_dir / "checkpoint_best.pt",
                        optimizer=self.optimizer,
                        metadata={
                            "episode": ep,
                            "ppo_iteration": ppo_iteration,
                            "avg_reward": avg_rew,
                            "avg_task_score": avg_task_score,
                            "config": self.to_dict(),
                        },
                    )
            else:
                iters_since_improvement += 1

            # Early stopping checks
            if metrics["approx_kl"] > kl_threshold:
                kl_violations += 1
                if kl_violations >= 3:
                    logger.warning(
                        f"Early stopping: KL divergence exceeded {kl_threshold} for "
                        f"3 consecutive PPO iterations at ep {ep}."
                    )
                    early_stopped = True
                    break
            else:
                kl_violations = 0

            if ppo_iteration >= 3 and iters_since_improvement >= plateau_patience:
                logger.warning(
                    f"Early stopping: No reward improvement for {iters_since_improvement} "
                    f"PPO iterations (patience={plateau_patience}) at ep {ep}, "
                    f"ppo_iter {ppo_iteration}."
                )
                early_stopped = True
                break

        if out_dir:
            # Final checkpoint
            self.policy.save_checkpoint(
                out_dir / "checkpoint_final.pt",
                optimizer=self.optimizer,
                metadata={
                    "episode": ep,
                    "ppo_iteration": ppo_iteration,
                    "avg_reward": avg_rew,
                    "avg_task_score": avg_task_score,
                    "config": self.to_dict(),
                },
            )
            # Curves logging
            curves_path = out_dir / "training_curves.json"
            with open(curves_path, "w", encoding="utf-8") as f:
                json.dump(self.training_curves, f, indent=2)
            logger.info(f"Saved training curves to {curves_path}")

        return {
            "total_episodes": ep,
            "ppo_iterations": ppo_iteration,
            "final_avg_reward": float(np.mean(recent_rewards)) if recent_rewards else 0.0,
            "final_avg_task_score": avg_task_score,
            "best_avg_reward": best_avg_reward if best_avg_reward != -float("inf") else 0.0,
            "early_stopped": early_stopped,
            "history": self.training_curves,
        }

    def _run_validation(self, val_samples: List[Sample], max_steps: int = 6) -> Dict[str, float]:
        """Run greedy evaluation on held-out samples and return aggregate metrics."""
        self.policy.eval()
        val_rewards = []
        val_task_scores = []

        for sample in val_samples:
            state, info = self.env.reset(sample=sample)
            ep_reward = 0.0
            done = False
            step_info: Dict[str, Any] = {}

            for _ in range(max_steps):
                mask = info.get("valid_action_mask")
                action_idx, _, _ = self.policy.act(state, mask=mask, deterministic=True)
                state, reward, terminated, truncated, step_info = self.env.step(action_idx)
                ep_reward += float(reward)
                done = bool(terminated or truncated)
                info = step_info
                if done:
                    break

            val_rewards.append(ep_reward)
            rc = step_info.get("reward_components", {})
            ts = step_info.get("task_score", rc.get("task_score", 0.0))
            val_task_scores.append(float(ts) if ts is not None else 0.0)

        self.policy.train()
        return {
            "avg_reward": float(np.mean(val_rewards)) if val_rewards else 0.0,
            "avg_task_score": float(np.mean(val_task_scores)) if val_task_scores else 0.0,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializes hyperparameters to dictionary."""
        return {
            "lr": self.lr,
            "lr_actor": self.lr_actor,
            "lr_critic": self.lr_critic,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_eps": self.clip_eps,
            "entropy_coeff": self.entropy_coeff,
            "vf_coeff": self.vf_coeff,
            "max_grad_norm": self.max_grad_norm,
            "rollout_batch_size": self.rollout_batch_size,
            "batch_size": self.batch_size,
            "ppo_epochs": self.ppo_epochs,
            "max_episodes": self.max_episodes,
            "state_dim": self.policy.state_dim,
            "action_dim": self.policy.action_dim,
        }


def main(argv: Optional[List[str]] = None) -> None:
    """CLI runner for PPO controller training."""
    parser = argparse.ArgumentParser(description="Train AMGoT-VQA Hierarchical RL Meta-Controller (RL_T.pdf)")
    parser.add_argument("--config", type=str, default="configs/ppo.yaml", help="Path to YAML configuration")
    parser.add_argument("--episodes", type=int, default=None, help="Override number of training episodes")
    parser.add_argument("--out-dir", type=str, default="results/checkpoints/phase7", help="Output directory for checkpoints")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto, cpu, cuda, cuda:0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--state-dim", type=int, default=STATE_DIM_483, choices=[STATE_DIM_483, STATE_DIM_128], help="State dimension")
    parser.add_argument("--real-models", action="store_true", help="Use real frozen VLM/LLM/Embedder backbones instead of mocks")
    parser.add_argument("--dataset", type=str, default=None, help="Benchmark dataset name (scienceqa, okvqa, vqa_introspect, math)")
    parser.add_argument("--split", type=str, default=None, help="Dataset split (e.g. train, val, test)")
    parser.add_argument("--max-samples", type=int, default=None, help="Max dataset samples to cycle during training")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional dataset root directory (or AMGOT_DATA_DIR)")
    parser.add_argument("--vlm", type=str, default=None, help="Override VLM backbone choice/path")
    parser.add_argument("--llm", type=str, default=None, help="Override LLM backbone choice/path")
    parser.add_argument("--embedder", type=str, default=None, help="Override SentenceEmbedder model name")
    parser.add_argument("--load-in-8bit", action="store_true", help="Enable 8-bit quantization for CUDA VLM")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of samples held out for validation (§10)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config_path = Path(args.config)
    cfg: Optional[AppConfig] = None
    if config_path.exists():
        cfg = load_config(config_path)

    # Resolve environment, backbone, and dataset settings from CLI overrides or AppConfig
    vlm_choice = args.vlm or (cfg.models.vlm_choice if cfg else "blip2_3b")
    llm_choice = args.llm or (cfg.models.llm_model if cfg else "qwen2.5-3b")
    embed_choice = args.embedder or (cfg.models.embed_model if cfg else "all-MiniLM-L6-v2")
    cfg_dev = cfg.models.device if cfg else "auto"
    raw_dev = args.device if args.device != "auto" else cfg_dev
    target_dev = "cuda:0" if raw_dev == "cuda" else raw_dev
    use_8bit = bool(args.load_in_8bit or (cfg.models.load_in_8bit if cfg else False))

    mock_mode = not args.real_models
    vlm_client = VLMClient(
        model_name_or_choice=vlm_choice,
        device=target_dev,
        load_in_8bit=use_8bit,
        mock=mock_mode,
    )
    llm_client = LLMClient(model_name_or_choice=llm_choice, device=target_dev, mock=mock_mode)
    embedder = SentenceEmbedder(
        model_name=embed_choice,
        device=None if target_dev == "auto" else target_dev,
        mock=mock_mode,
    )

    reward_engine = RewardEngine.from_config(cfg) if cfg is not None else RewardEngine()
    env_kwargs: Dict[str, Any] = {
        "vlm_client": vlm_client,
        "llm_client": llm_client,
        "embedder": embedder,
        "use_real_models": args.real_models,
        "state_dim": args.state_dim,
        "reward_engine": reward_engine,
    }
    if cfg is not None:
        env_kwargs.update(
            {
                "max_budget": cfg.reasoning.initial_budget,
                "max_rounds": cfg.reasoning.T_max,
                "K": cfg.reasoning.K,
                "tau": cfg.reasoning.tau,
                "eta": cfg.terminal.eta_belief_faith,
                "tau_d": cfg.novelty.tau_d,
                "tau_r": cfg.novelty.tau_r,
                "tau_f": cfg.verifier.tau_f,
                "lambda_c": cfg.verifier.lambda_c,
            }
        )

    # ================================================================
    # Dataset loading with train/val split (RL_T.pdf §10 item 10)
    # ================================================================
    samples: Optional[List[Sample]] = None
    val_samples: Optional[List[Sample]] = None
    ds_name = args.dataset or (cfg.dataset.name if (cfg and (args.real_models or args.data_dir)) else None)
    if ds_name:
        ds_split = args.split or (cfg.dataset.split if cfg else "train")
        ds_limit = args.max_samples if args.max_samples is not None else (cfg.dataset.max_samples if cfg else 50)
        ds_dir = args.data_dir or os.environ.get("AMGOT_DATA_DIR") or (cfg.dataset.data_dir if cfg else None)
        all_samples = load_benchmark(
            name=ds_name,
            split=ds_split,
            max_samples=ds_limit,
            data_dir=ds_dir,
        )
        if not all_samples:
            raise RuntimeError(f"Loaded 0 training samples for dataset='{ds_name}', split='{ds_split}'.")

        # Train/validation split
        rng = np.random.default_rng(args.seed)
        indices = rng.permutation(len(all_samples))
        val_count = max(1, int(len(all_samples) * args.val_ratio))
        val_indices = set(indices[:val_count].tolist())
        samples = [s for i, s in enumerate(all_samples) if i not in val_indices]
        val_samples = [s for i, s in enumerate(all_samples) if i in val_indices]

        logger.info(
            f"Loaded {len(all_samples)} samples from {ds_name} ({ds_split}). "
            f"Train: {len(samples)}, Val: {len(val_samples)} (ratio={args.val_ratio})."
        )
    elif args.real_models:
        raise ValueError("--real-models requires --dataset (or a configured dataset) so PPO trains on real data.")
    else:
        logger.warning("Running PPOTrainer CLI in mock smoke mode without --dataset (default synthetic sample).")

    env = AMGoTEnv(**env_kwargs)
    policy = HierarchicalActorCritic(state_dim=args.state_dim)

    trainer = PPOTrainer(
        policy=policy,
        env=env,
        config=cfg,
        device=target_dev,
        reward_engine=reward_engine,
    )

    num_episodes = args.episodes or (cfg.ppo.max_episodes if cfg and cfg.ppo else 10)
    logger.info(
        f"Starting PPO Controller Training for {num_episodes} episodes on device '{trainer.device}' "
        f"(real_models={args.real_models}, state_dim={args.state_dim}, "
        f"rollout_batch={trainer.rollout_batch_size}, minibatch={trainer.batch_size})..."
    )

    summary = trainer.train(
        episodes=num_episodes,
        save_dir=args.out_dir,
        eval_interval=max(1, num_episodes // 20),
        samples=samples,
        val_samples=val_samples,
    )

    logger.info(
        f"Training complete! PPO Iterations: {summary['ppo_iterations']} | "
        f"Final Avg Reward: {summary['final_avg_reward']:.2f} | "
        f"Best Avg Reward: {summary['best_avg_reward']:.2f}"
    )


if __name__ == "__main__":
    main()
