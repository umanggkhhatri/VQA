"""
Stage B: Hierarchical Action Space and Dynamic Action Masking for AMGoT-VQA.

Defines the factorized reasoning action space:
  a_t = (o_t, z_t)
where:
  o_t in {Invoke, Expand, Compare, Revise, Verify, Stop}
  z_t is the operation-conditioned target:
    - Invoke: one of the 6 specialized agent capabilities
    - Expand / Revise / Verify: one existing GoT node
    - Compare: a valid competing hypothesis / candidate pair
    - Stop: null

Enforces critical architectural invariants:
- At t=0 (empty GoT): node-targeted actions and Compare are strictly masked.
- Valid action mask is always non-empty.
- Budget constraints mask unaffordable actions; at exhaustion, only Stop is valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import itertools
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger("AMGoT-VQA.Controller.ActionSpace")

# Agent roles for Invoke operation
SPECIALIST_AGENTS: List[str] = ["Vis", "Spa", "Cnt", "Sem", "Com", "Log"]
MAX_GOT_NODES: int = 10
MAX_CANDIDATE_PAIRS: int = 10


class OperationType(IntEnum):
    """The 6 core reasoning operations in AMGoT-VQA."""
    INVOKE = 0
    EXPAND = 1
    COMPARE = 2
    REVISE = 3
    VERIFY = 4
    STOP = 5

    @classmethod
    def from_str(cls, name: str) -> OperationType:
        key = name.strip().lower()
        mapping = {
            "invoke": cls.INVOKE,
            "expand": cls.EXPAND,
            "compare": cls.COMPARE,
            "revise": cls.REVISE,
            "verify": cls.VERIFY,
            "stop": cls.STOP,
        }
        if key not in mapping:
            raise ValueError(f"Unknown operation name: '{name}'")
        return mapping[key]


DEFAULT_ACTION_COSTS: Dict[OperationType, float] = {
    OperationType.INVOKE: 0.10,
    OperationType.EXPAND: 0.05,
    OperationType.COMPARE: 0.05,
    OperationType.REVISE: 0.05,
    OperationType.VERIFY: 0.05,
    OperationType.STOP: 0.00,
}


@dataclass
class ReasoningAction:
    """Structured hierarchical action."""
    operation: OperationType
    target: Any = None
    target_idx: int = 0
    discrete_index: int = 0

    @property
    def op_name(self) -> str:
        return self.operation.name.capitalize()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation": self.op_name,
            "target": str(self.target) if self.target is not None else "null",
            "target_idx": int(self.target_idx),
            "discrete_index": int(self.discrete_index),
        }


class ActionSpaceManager:
    """
    Manages discrete indexing and operation-conditioned action masking for RL agents.
    Provides a standardized discrete action space mapping suitable for Gymnasium environments.
    """

    def __init__(
        self,
        max_nodes: int = MAX_GOT_NODES,
        max_candidate_pairs: int = MAX_CANDIDATE_PAIRS,
        action_costs: Optional[Dict[OperationType, float]] = None,
    ):
        self.max_nodes = max_nodes
        self.max_candidate_pairs = max_candidate_pairs
        self.costs = dict(action_costs or DEFAULT_ACTION_COSTS)

        # Build discrete indexing map
        self.actions: List[ReasoningAction] = []
        self._build_discrete_catalog()

    def _build_discrete_catalog(self) -> None:
        """Constructs fixed discrete action list."""
        self.actions.clear()
        idx = 0

        # 1. INVOKE (6 agent targets)
        for t_idx, agent in enumerate(SPECIALIST_AGENTS):
            self.actions.append(
                ReasoningAction(
                    operation=OperationType.INVOKE,
                    target=agent,
                    target_idx=t_idx,
                    discrete_index=idx,
                )
            )
            idx += 1

        # 2. EXPAND (up to max_nodes)
        for t_idx in range(self.max_nodes):
            self.actions.append(
                ReasoningAction(
                    operation=OperationType.EXPAND,
                    target=f"node_{t_idx}",
                    target_idx=t_idx,
                    discrete_index=idx,
                )
            )
            idx += 1

        # 3. COMPARE (up to max_candidate_pairs)
        for t_idx in range(self.max_candidate_pairs):
            self.actions.append(
                ReasoningAction(
                    operation=OperationType.COMPARE,
                    target=f"pair_{t_idx}",
                    target_idx=t_idx,
                    discrete_index=idx,
                )
            )
            idx += 1

        # 4. REVISE (up to max_nodes)
        for t_idx in range(self.max_nodes):
            self.actions.append(
                ReasoningAction(
                    operation=OperationType.REVISE,
                    target=f"node_{t_idx}",
                    target_idx=t_idx,
                    discrete_index=idx,
                )
            )
            idx += 1

        # 5. VERIFY (up to max_nodes)
        for t_idx in range(self.max_nodes):
            self.actions.append(
                ReasoningAction(
                    operation=OperationType.VERIFY,
                    target=f"node_{t_idx}",
                    target_idx=t_idx,
                    discrete_index=idx,
                )
            )
            idx += 1

        # 6. STOP (null target)
        self.actions.append(
            ReasoningAction(
                operation=OperationType.STOP,
                target=None,
                target_idx=0,
                discrete_index=idx,
            )
        )
        idx += 1

    @property
    def total_actions(self) -> int:
        return len(self.actions)

    def get_action(self, index: int) -> ReasoningAction:
        if index < 0 or index >= len(self.actions):
            raise IndexError(f"Action index {index} out of range [0, {len(self.actions)-1}]")
        return self.actions[index]

    def get_cost(self, action: Union[ReasoningAction, OperationType, int]) -> float:
        if isinstance(action, ReasoningAction):
            op = action.operation
        elif isinstance(action, OperationType):
            op = action
        elif isinstance(action, int):
            op = self.get_action(action).operation
        else:
            raise TypeError(f"Invalid action type: {type(action)}")
        return float(self.costs.get(op, 0.05))

    def get_valid_mask(
        self,
        round_t: int,
        graph_nodes: List[Any],
        budget: float,
        candidates: Optional[List[str]] = None,
        max_rounds: int = 5,
    ) -> np.ndarray:
        """
        Computes boolean validity mask of shape (total_actions,).
        
        INVARIANTS:
        1. At round t=0 or empty GoT: Expand, Compare, Revise, Verify are masked out.
        2. Unaffordable actions (cost > budget) are masked out.
        3. Node-targeted actions are only valid for currently existing nodes.
        4. Exhausted budget or max rounds masks out all actions except STOP.
        5. The resulting mask is GUARANTEED to be non-empty (at least one valid action).
        """
        mask = np.zeros(self.total_actions, dtype=bool)
        num_existing_nodes = len(graph_nodes)
        num_cands = len(candidates) if candidates else 0
        cand_pairs = list(itertools.combinations(range(num_cands), 2)) if num_cands >= 2 else []
        num_valid_pairs = min(len(cand_pairs), self.max_candidate_pairs)

        # Termination conditions
        if budget <= 0.0 or round_t >= max_rounds:
            # Only STOP is allowed
            stop_idx = self.total_actions - 1
            mask[stop_idx] = True
            return mask

        for a in self.actions:
            cost = self.get_cost(a)
            if cost > budget:
                continue

            op = a.operation
            t_idx = a.target_idx

            if op == OperationType.INVOKE:
                # Invoke is always valid if affordable
                mask[a.discrete_index] = True

            elif op in (OperationType.EXPAND, OperationType.REVISE, OperationType.VERIFY):
                # Node actions require t > 0 and node must exist
                if round_t > 0 and num_existing_nodes > 0 and t_idx < num_existing_nodes:
                    mask[a.discrete_index] = True

            elif op == OperationType.COMPARE:
                # Compare requires t > 0 and valid pair index
                if round_t > 0 and num_existing_nodes > 0 and t_idx < num_valid_pairs:
                    mask[a.discrete_index] = True

            elif op == OperationType.STOP:
                # Stop is always available
                mask[a.discrete_index] = True

        # Safety Fallback: Guarantee mask is never all-false
        if not np.any(mask):
            stop_idx = self.total_actions - 1
            mask[stop_idx] = True

        return mask

