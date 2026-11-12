"""Root convenience forwarding wrapper for amgot_vqa.controller."""

from amgot_vqa.controller import (
    DEFAULT_ACTION_COSTS,
    DEFAULT_ACTION_DIM,
    DEFAULT_STATE_DIM,
    FIXED_STATE_DIM,
    STATE_DIM_128,
    STATE_DIM_483,
    ActionSpaceManager,
    ActorCriticPolicy,
    HierarchicalActorCritic,
    OperationType,
    ProgressState,
    ReasoningAction,
    RewardBreakdown,
    RewardEngine,
    SPECIALIST_AGENTS,
    StateEncoder,
    compute_belief_shift,
    compute_normalized_entropy,
    compute_progress,
    compute_top2_margin,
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
        from amgot_vqa.controller.train_controller import PPOTrainer, RolloutBuffer

        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
