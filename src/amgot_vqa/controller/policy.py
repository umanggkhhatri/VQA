"""
Hierarchical Actor-Critic Policy Network for AMGoT-VQA Meta-Controller.

Implements the complete neural architecture specified in RL_T.pdf (§3, Eq. 6-13):
1. Shared State Encoder (Two-layer MLP, hidden_dim = 256):
     h_t^(1) = ReLU(W_1 s_t + b_1)
     h_t     = ReLU(W_2 h_t^(1) + b_2),  h_t in R^256
2. Masked Operation Policy:
     l_t^o   = W_o h_t + b_o in R^6
     pi_theta^o(o | s_t) = m_t^o(o) exp(l_t^o(o)) / sum_{o'} m_t^o(o') exp(l_t^o(o'))
3. Conditional Target Policy:
     u_t(o, z) = v^T tanh(W_s h_t + W_z e_z + W_e e_o)
     pi_theta^z(z | s_t, o) = exp(u_t(o, z)) / sum_{z'} exp(u_t(o, z'))
4. Complete Hierarchical Policy:
     pi_theta(a_t | s_t) = pi_theta^o(o_t | s_t) * pi_theta^z(z_t | s_t, o_t)
     log pi_theta(a_t | s_t) = log pi_theta^o(o_t | s_t) + log pi_theta^z(z_t | s_t, o_t)
5. Critic Head:
     V_phi(s_t) = W_v h_t + b_v in R
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .action_space import (
    DEFAULT_ACTION_COSTS,
    MAX_CANDIDATE_PAIRS,
    MAX_GOT_NODES,
    OperationType,
    SPECIALIST_AGENTS,
)

logger = logging.getLogger("AMGoT-VQA.Controller.Policy")

STATE_DIM_483: int = 483
STATE_DIM_128: int = 128
DEFAULT_STATE_DIM: int = STATE_DIM_483
NUM_OPERATIONS: int = 6  # Invoke, Expand, Compare, Revise, Verify, Stop
MAX_TARGETS_PER_OP: int = 10
TARGET_EMBED_DIM: int = 128
HIDDEN_DIM: int = 256


def _init_orthogonal(m: nn.Module, gain: float = np.sqrt(2)) -> None:
    """Applies orthogonal initialization to linear layer weights and zeroes bias."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class HierarchicalActorCritic(nn.Module):
    """
    Hierarchical Actor-Critic Policy Network conforming strictly to RL_T.pdf (§3).
    """

    def __init__(
        self,
        state_dim: int = DEFAULT_STATE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        target_dim: int = TARGET_EMBED_DIM,
        max_nodes: int = MAX_GOT_NODES,
        max_candidate_pairs: int = MAX_CANDIDATE_PAIRS,
        action_dim: int = 47,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.target_dim = target_dim
        self.max_nodes = max_nodes
        self.max_candidate_pairs = max_candidate_pairs
        self.action_dim = action_dim

        # -------------------------------------------------------------
        # 1. Shared State Encoder MLP (Eq. 6-7)
        # -------------------------------------------------------------
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # -------------------------------------------------------------
        # 2. Operation Policy Head (Eq. 8-9)
        # -------------------------------------------------------------
        self.op_head = nn.Linear(hidden_dim, NUM_OPERATIONS)

        # -------------------------------------------------------------
        # 3. Conditional Target Policy (Eq. 10-11)
        # -------------------------------------------------------------
        # Learned embeddings for operations e_o in R^128
        self.op_embeddings = nn.Embedding(NUM_OPERATIONS, target_dim)

        # Learned embeddings for targets e_z in R^128 (Agents, Nodes, Pairs, Null)
        # Total distinct target slots: 6 (agents) + max_nodes + max_pairs + 1 (null)
        self.max_target_slots = len(SPECIALIST_AGENTS) + max_nodes + max_candidate_pairs + 1
        self.target_embeddings = nn.Embedding(self.max_target_slots, target_dim)

        # Target scoring projections: v^T tanh(W_s h_t + W_z e_z + W_e e_o) (Eq. 10)
        self.W_s = nn.Linear(hidden_dim, target_dim, bias=False)
        self.W_z = nn.Linear(target_dim, target_dim, bias=False)
        self.W_e = nn.Linear(target_dim, target_dim, bias=False)
        self.v_score = nn.Linear(target_dim, 1, bias=False)

        # Flat action catalog head (47-D) retained only for non-standard custom action_dim fallback
        self.flat_action_head = nn.Linear(hidden_dim, action_dim)

        # Precompute catalog slice mapping matching ActionSpaceManager._build_discrete_catalog()
        n_agents = len(SPECIALIST_AGENTS)
        expected_catalog_dim = n_agents + 3 * max_nodes + max_candidate_pairs + 1
        self._use_hierarchical = (action_dim == expected_catalog_dim)
        if self._use_hierarchical:
            node_start = n_agents
            pair_start = n_agents + max_nodes
            null_slot = n_agents + max_nodes + max_candidate_pairs
            self._op_specs = [
                (0, 0, n_agents, list(range(0, n_agents))),
                (1, n_agents, n_agents + max_nodes, list(range(node_start, node_start + max_nodes))),
                (
                    2,
                    n_agents + max_nodes,
                    n_agents + max_nodes + max_candidate_pairs,
                    list(range(pair_start, pair_start + max_candidate_pairs)),
                ),
                (
                    3,
                    n_agents + max_nodes + max_candidate_pairs,
                    n_agents + 2 * max_nodes + max_candidate_pairs,
                    list(range(node_start, node_start + max_nodes)),
                ),
                (
                    4,
                    n_agents + 2 * max_nodes + max_candidate_pairs,
                    n_agents + 3 * max_nodes + max_candidate_pairs,
                    list(range(node_start, node_start + max_nodes)),
                ),
                (5, expected_catalog_dim - 1, expected_catalog_dim, [null_slot]),
            ]
        else:
            self._op_specs = []

        # -------------------------------------------------------------
        # 4. Critic Head V_phi(s_t) = W_v h_t + b_v (Eq. 13)
        # -------------------------------------------------------------
        self.critic = nn.Linear(hidden_dim, 1)

        # Orthogonal Initialization
        self.apply(lambda m: _init_orthogonal(m, gain=np.sqrt(2)))
        # Use moderate gain on policy heads so initial logits aren't all near-zero.
        # A very small gain (0.01) made all operations nearly equiprobable, causing
        # the agent to select STOP ~16% of the time at every step. This led to
        # extremely short episodes (~2 steps) and insufficient training signal.
        nn.init.orthogonal_(self.op_head.weight, gain=0.1)
        nn.init.orthogonal_(self.flat_action_head.weight, gain=0.1)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

        # Discourage early STOP: set a small negative bias on the Stop operation head
        # so the untrained policy initially favors reasoning actions over termination.
        # This does not prevent Stop from being selected — it just shifts the initial
        # distribution from ~16.7% Stop to ~5-8% Stop, encouraging longer episodes.
        with torch.no_grad():
            if self.op_head.bias is not None:
                self.op_head.bias[OperationType.STOP] = -1.0

    def _ensure_tensor(
        self,
        x: Union[np.ndarray, torch.Tensor],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Converts numpy arrays to tensor on the policy's device with proper shape."""
        dev = next(self.parameters()).device
        if isinstance(x, torch.Tensor):
            t = x.to(dtype=dtype, device=dev)
        else:
            t = torch.tensor(x, dtype=dtype, device=dev)

        # Adapt input dimension if needed (e.g. 128 -> 483 zero-pad)
        if t.shape[-1] < self.state_dim:
            if t.dim() == 1:
                pad = torch.zeros(self.state_dim - t.shape[0], dtype=dtype, device=dev)
                t = torch.cat([t, pad])
            elif t.dim() == 2:
                pad = torch.zeros(t.shape[0], self.state_dim - t.shape[1], dtype=dtype, device=dev)
                t = torch.cat([t, pad], dim=-1)
        elif t.shape[-1] > self.state_dim:
            t = t[..., : self.state_dim]

        return t

    def forward(
        self,
        state: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes factorized hierarchical action log-probabilities over the catalog (Eq. 8-12):
          log pi(a=(o, z) | s) = log pi^o(o | s) + log pi^z(z | s, o)
        and critic state value V(s).
        """
        s = self._ensure_tensor(state)
        h_t = self.encoder(s)
        squeeze_batch = (h_t.dim() == 1)
        if squeeze_batch:
            h_t = h_t.unsqueeze(0)

        m_bool = None
        if mask is not None:
            m_bool = mask.to(dtype=torch.bool, device=h_t.device)
            if m_bool.dim() == 1:
                m_bool = m_bool.unsqueeze(0)

        if not self._use_hierarchical:
            logits = self.flat_action_head(h_t)
            if m_bool is not None:
                logits = logits.masked_fill(~m_bool, -1e9)
            value = self.critic(h_t).squeeze(-1)
            return (logits.squeeze(0), value.squeeze(0)) if squeeze_batch else (logits, value)

        batch_size = h_t.shape[0]
        op_logits = self.op_head(h_t)  # (B, 6)

        if m_bool is not None:
            op_valid = torch.zeros((batch_size, NUM_OPERATIONS), dtype=torch.bool, device=h_t.device)
            for op_idx, start, end, _ in self._op_specs:
                op_valid[:, op_idx] = m_bool[:, start:end].any(dim=-1)
            # Safety fallback if an entire batch row had an all-false mask
            all_false = ~op_valid.any(dim=-1)
            if all_false.any():
                op_valid = op_valid.clone()
                op_valid[all_false, -1] = True
            op_logits = op_logits.masked_fill(~op_valid, -1e9)

        op_log_probs = torch.log_softmax(op_logits, dim=-1)  # (B, 6)
        ws_h = self.W_s(h_t)  # (B, target_dim)

        joint_parts: List[torch.Tensor] = []
        for op_idx, start, end, slot_ids in self._op_specs:
            slot_t = torch.tensor(slot_ids, dtype=torch.long, device=h_t.device)
            op_t = torch.tensor([op_idx], dtype=torch.long, device=h_t.device)
            we_o = self.W_e(self.op_embeddings(op_t))  # (1, target_dim)
            wz_z = self.W_z(self.target_embeddings(slot_t))  # (K_o, target_dim)

            # u_t(o, z) = v^T tanh(W_s h_t + W_z e_z + W_e e_o) (Eq. 10)
            att_in = torch.tanh(ws_h.unsqueeze(1) + wz_z.unsqueeze(0) + we_o.unsqueeze(0))
            target_scores = self.v_score(att_in).squeeze(-1)  # (B, K_o)

            if m_bool is not None:
                op_tmask = m_bool[:, start:end]
                no_target = ~op_tmask.any(dim=-1, keepdim=True)
                safe_tmask = torch.where(no_target, torch.ones_like(op_tmask), op_tmask)
                target_scores = target_scores.masked_fill(~safe_tmask, -1e9)

            target_log_probs = torch.log_softmax(target_scores, dim=-1)  # (B, K_o)
            joint_op = op_log_probs[:, op_idx : op_idx + 1] + target_log_probs
            joint_parts.append(joint_op)

        logits = torch.cat(joint_parts, dim=-1)  # (B, action_dim)
        if m_bool is not None:
            logits = logits.masked_fill(~m_bool, -1e9)

        value = self.critic(h_t).squeeze(-1)
        if squeeze_batch:
            return logits.squeeze(0), value.squeeze(0)
        return logits, value

    def compute_hierarchical_logits(
        self,
        state: torch.Tensor,
        op_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes operation logits and state value."""
        s = self._ensure_tensor(state)
        h_t = self.encoder(s)

        op_logits = self.op_head(h_t)
        if op_mask is not None:
            m = op_mask.to(dtype=torch.bool, device=op_logits.device)
            op_logits = op_logits.masked_fill(~m, -1e9)

        value = self.critic(h_t).squeeze(-1)
        return op_logits, value

    def act(
        self,
        state: Union[np.ndarray, torch.Tensor],
        mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """
        Samples hierarchical reasoning action a_t = (o_t, z_t) conforming to Eq. (9)-(12).
        Returns (action_idx, log_prob, value).
        """
        self.eval()
        with torch.no_grad():
            s_tensor = self._ensure_tensor(state)
            if s_tensor.dim() == 1:
                s_tensor = s_tensor.unsqueeze(0)

            m_tensor = (
                torch.tensor(mask, dtype=torch.bool, device=s_tensor.device).unsqueeze(0)
                if mask is not None
                else None
            )

            logits, value = self.forward(s_tensor, mask=m_tensor)
            dist = Categorical(logits=logits)

            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()

            log_prob = dist.log_prob(action)

        return int(action.item()), float(log_prob.item()), float(value.item())

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluates batch transitions during PPO update.
        Returns (values, log_probs, entropy).
        """
        logits, values = self.forward(states, mask=masks)
        dist = Categorical(logits=logits)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        return values, log_probs, entropy

    def get_value(self, state: Union[np.ndarray, torch.Tensor]) -> float:
        """Estimates critic baseline value V_phi(s_t) (Eq. 13)."""
        self.eval()
        with torch.no_grad():
            s = self._ensure_tensor(state)
            if s.dim() == 1:
                s = s.unsqueeze(0)
            h_t = self.encoder(s)
            val = self.critic(h_t).squeeze(-1)
        return float(val.item() if val.numel() == 1 else val.mean().item())

    def save_checkpoint(
        self,
        path: Union[str, Path],
        optimizer: Optional[torch.optim.Optimizer] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Serializes policy weights, architecture configuration, and training metadata."""
        save_path = Path(path).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "state_dict": self.state_dict(),
            "state_dim": self.state_dim,
            "hidden_dim": self.hidden_dim,
            "target_dim": self.target_dim,
            "action_dim": self.action_dim,
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "metadata": metadata or {},
        }
        torch.save(checkpoint, save_path)
        logger.info(f"Saved policy checkpoint to {save_path}")

    @classmethod
    def load_checkpoint(
        cls,
        path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[HierarchicalActorCritic, Dict[str, Any]]:
        """Loads policy from saved checkpoint file."""
        load_path = Path(path).resolve()
        if not load_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {load_path}")

        map_location = device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(load_path, map_location=map_location)

        policy = cls(
            state_dim=checkpoint.get("state_dim", DEFAULT_STATE_DIM),
            hidden_dim=checkpoint.get("hidden_dim", HIDDEN_DIM),
            target_dim=checkpoint.get("target_dim", TARGET_EMBED_DIM),
            action_dim=checkpoint.get("action_dim", 47),
        )
        policy.load_state_dict(checkpoint["state_dict"])
        policy.to(map_location)
        policy.eval()

        metadata = checkpoint.get("metadata", {})
        return policy, metadata


# Backwards compatibility alias
ActorCriticPolicy = HierarchicalActorCritic
DEFAULT_ACTION_DIM: int = 47

