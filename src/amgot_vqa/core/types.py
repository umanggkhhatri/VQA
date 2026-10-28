"""
Runtime Dataclasses for AMGoT-VQA.

Defines the 10 core runtime objects specified in §5 of the system architecture:
1. Sample: Dataset-independent input unit
2. Candidate: Competing answer hypothesis
3. Evidence: Information obtained from an action
4. KnowledgeTuple: Provenance-aware MVKB unit
5. GoTNode: Reasoning hypothesis node in Graph-of-Thought
6. GoTEdge: Typed relational edge between GoT nodes
7. Verification: Faithfulness feedback from cross-modal verification
8. FailureRecord: Persistent memory record of undesirable reasoning
9. ControllerState: Fixed-dimensional RL observation representation
10. Trace: Full per-sample execution trace adhering to §17 schema specs
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class RelationType(str, Enum):
    """Typed relations for Graph-of-Thought edges."""
    SUP = "SUP"   # Support (+1.0)
    CON = "CON"   # Contradiction (-1.0)
    REF = "REF"   # Refinement (+lambda_r)
    IND = "IND"   # Independent (0.0)


# -------------------------------------------------------------------------
# 1. Sample: Dataset-independent input unit
# -------------------------------------------------------------------------
@dataclass
class Sample:
    """Dataset-independent input sample."""
    id: str = "sample_0"
    dataset: str = "default"
    image: Optional[Any] = None  # PIL.Image, ndarray, or None for text-only
    question: str = ""
    choices: Optional[List[str]] = None
    answers: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert sample to dict (image reference excluded or stringified)."""
        d = asdict(self)
        if self.image is not None:
            d["image"] = f"<Image: {type(self.image).__name__}>"
        return d


# -------------------------------------------------------------------------
# 2. Candidate: Competing answer hypothesis
# -------------------------------------------------------------------------
@dataclass
class Candidate:
    """Competing answer candidate with current posterior belief."""
    candidate_id: str = "c0"
    text: str = ""
    current_belief: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 3. Evidence: New information from an action
# -------------------------------------------------------------------------
@dataclass
class Evidence:
    """Action-conditioned evidence acquired from specialized agents or operators."""
    round: int = 0
    action: str = "Invoke"
    agent: str = "A_vis"  # e.g., A_vis, A_spa, A_cnt, A_sem, A_com, A_log or operator
    claim: str = ""
    regions: List[Any] = field(default_factory=list)
    confidence: float = 1.0
    raw_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 4. KnowledgeTuple: Provenance-aware MVKB unit
# -------------------------------------------------------------------------
@dataclass
class KnowledgeTuple:
    """Provenance-aware unit stored in Multi-View Knowledge Base (MVKB)."""
    round: int = 0
    action: str = "Invoke"
    issue: str = ""
    grounded_evidence: Dict[str, Any] = field(default_factory=dict)
    candidate: str = ""
    hypothesis: str = ""
    local_support: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 5. GoTNode: Reasoning hypothesis node
# -------------------------------------------------------------------------
@dataclass
class GoTNode:
    """Node in the dynamic Graph-of-Thought."""
    node_id: str = "n0"
    candidate: str = ""
    hypothesis: str = ""
    evidence: str = ""
    action: str = ""
    issue: str = ""
    local_support: float = 0.5
    embedding: Optional[List[float]] = None
    round: int = 0
    reliability: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 6. GoTEdge: Typed relational edge
# -------------------------------------------------------------------------
@dataclass
class GoTEdge:
    """Signed, typed relational edge between two GoT nodes."""
    src: str = "n0"
    dst: str = "n1"
    relation: str = "SUP"  # SUP, CON, REF, IND
    confidence: float = 1.0
    signed_weight: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 7. Verification: Faithfulness feedback
# -------------------------------------------------------------------------
@dataclass
class Verification:
    """Cross-modal verification results and structured failure feedback."""
    answer_consistency: float = 0.0
    node_visual_support: Dict[str, float] = field(default_factory=dict)  # V_u
    contradiction: Dict[str, float] = field(default_factory=dict)        # C_u
    faithfulness: Dict[str, float] = field(default_factory=dict)         # F_i or F_u
    failures: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 8. FailureRecord: Persistent memory record of undesirable reasoning
# -------------------------------------------------------------------------
@dataclass
class FailureRecord:
    """Structured record in persistent failure memory (Fmem)."""
    action: str = ""
    issue: str = ""
    novelty: float = 0.0  # D: max cosine similarity against prior issues
    admission: int = 0    # chi: 0 (rejected) or 1 (admitted)
    descriptors: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 9. ControllerState: Fixed-dimensional RL observation
# -------------------------------------------------------------------------
@dataclass
class ControllerState:
    """Fixed-dimensional neural observation vector components for RL policy."""
    multimodal_summary: List[float] = field(default_factory=list)
    beliefs: List[float] = field(default_factory=list)
    progress: Dict[str, float] = field(default_factory=dict)  # U, Delta, Gamma, IG
    graph_summary: List[float] = field(default_factory=list)
    faithfulness: List[float] = field(default_factory=list)
    failures: List[float] = field(default_factory=list)
    budget: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 10. Trace: Per-sample trace adhering to §17 schema specs
# -------------------------------------------------------------------------
@dataclass
class Trace:
    """Complete per-sample trace conforming to §17 schema specs."""
    sample_id: str = ""
    dataset: str = ""
    question: str = ""
    prediction: str = ""
    ground_truth: str = ""
    task_score: float = 0.0
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    termination_reason: str = "stop_action"
    final_supporting_subgraph: Dict[str, Any] = field(default_factory=dict)
    provenance_explanation: Dict[str, Any] = field(default_factory=dict)
    runtime: float = 0.0
    tokens: int = 0
    model_calls: int = 0
    seed: int = 42
    config_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
