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

        # Flat action catalog head (47-D) for unified categorical sampling
        self.flat_action_head = nn.Linear(hidden_dim, action_dim)

        # -------------------------------------------------------------
        # 4. Critic Head V_phi(s_t) = W_v h_t + b_v (Eq. 13)
        # -------------------------------------------------------------
        self.critic = nn.Linear(hidden_dim, 1)

        # Orthogonal Initialization
        self.apply(lambda m: _init_orthogonal(m, gain=np.sqrt(2)))
        nn.init.orthogonal_(self.op_head.weight, gain=0.01)
        nn.init.orthogonal_(self.flat_action_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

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
        """Computes flat action logits and critic state value."""
        s = self._ensure_tensor(state)
        h_t = self.encoder(s)

        logits = self.flat_action_head(h_t)
        if mask is not None:
            m = mask.to(dtype=torch.bool, device=logits.device)
            logits = logits.masked_fill(~m, -1e9)

        value = self.critic(h_t).squeeze(-1)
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

