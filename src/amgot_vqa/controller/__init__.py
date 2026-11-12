"""Controller modules for AMGoT-VQA: Action Space, State Encoder, Policy, and Reward Engine."""

from .action_space import (
    DEFAULT_ACTION_COSTS,
    ActionSpaceManager,
    OperationType,
    ReasoningAction,
    SPECIALIST_AGENTS,
)
from .policy import (
    DEFAULT_ACTION_DIM,
    DEFAULT_STATE_DIM,
    ActorCriticPolicy,
    HierarchicalActorCritic,
)
from .progress import (
    ProgressState,
    compute_belief_shift,
    compute_normalized_entropy,
    compute_progress,
    compute_top2_margin,
)
from .reward import (
    RewardBreakdown,
    RewardEngine,
)
from .state_encoder import (
    FIXED_STATE_DIM,
    STATE_DIM_128,
    STATE_DIM_483,
    StateEncoder,
)

__all__ = [
    "ActionSpaceManager",
    "OperationType",
    "ReasoningAction",
    "SPECIALIST_AGENTS",
    "DEFAULT_ACTION_COSTS",
    "ProgressState",
    "compute_normalized_entropy",
    "compute_top2_margin",
    "compute_belief_shift",
    "compute_progress",
    "StateEncoder",
    "FIXED_STATE_DIM",
    "STATE_DIM_483",
    "STATE_DIM_128",
    "HierarchicalActorCritic",
    "ActorCriticPolicy",
    "DEFAULT_ACTION_DIM",
    "DEFAULT_STATE_DIM",
    "RewardEngine",
    "RewardBreakdown",
    "PPOTrainer",
    "RolloutBuffer",
]


def __getattr__(name: str):
    """Lazy imports for training components to avoid runpy execution warning."""
    if name in ("PPOTrainer", "RolloutBuffer"):
        from .train_controller import PPOTrainer, RolloutBuffer

        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
