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
class GroundedRegion:
    """Bounding box or spatial description pinning evidence to an image region."""
    box_2d: Optional[List[float]] = None  # [ymin, xmin, ymax, xmax] or normalized coordinates
    label: str = ""
    description: str = ""
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
    agent_role: str = ""  # Role tag: "Vis", "Spa", "Cnt", "Sem", "Com", "Log", or "A_vis"
    fact_type: str = "observed_visual"  # "observed_visual" vs "inferred_commonsense"
    observed_visual_facts: List[str] = field(default_factory=list)
    inferred_commonsense_facts: List[str] = field(default_factory=list)
    visual_entities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.agent_role:
            self.agent_role = self.agent
        if not self.agent:
            self.agent = self.agent_role
        self.confidence = max(0.0, min(1.0, float(self.confidence)))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["regions"] = [r.to_dict() if hasattr(r, "to_dict") else r for r in self.regions]
        return d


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
    agent_role: str = ""
    round_num: Optional[int] = None
    support_score: Optional[float] = None

    def __post_init__(self):
        if self.round_num is not None:
            self.round = self.round_num
        else:
            self.round_num = self.round
        if self.support_score is not None:
            self.local_support = self.support_score
        else:
            self.support_score = self.local_support
        self.local_support = max(0.0, min(1.0, float(self.local_support)))
        self.support_score = self.local_support

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if hasattr(self.grounded_evidence, "to_dict"):
            d["grounded_evidence"] = self.grounded_evidence.to_dict()
        return d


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
    model_revision: str = ""
    prompt_version: str = "v2.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------------
# 11. InitialState: Stage A Multimodal Initialization Output
# -------------------------------------------------------------------------
@dataclass
class InitialState:
    """Stage A multimodal initialization output state."""
    candidates: List[Candidate]  # Y = [c_1, ..., c_m]
    p0: List[float]              # Initial probabilities summing to 1.0
    U0: float                    # Initial uncertainty / entropy
    Delta0: float                # Initial top-2 margin
    G0: Any                      # Initial empty Graph-of-Thought
    sample: Optional[Sample] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def Y(self) -> List[Candidate]:
        """Convenience alias for candidate hypothesis list."""
        return self.candidates

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidates": [c.to_dict() for c in self.candidates],
            "p0": self.p0,
            "U0": self.U0,
            "Delta0": self.Delta0,
            "G0": self.G0 if not hasattr(self.G0, "to_dict") else self.G0.to_dict(),
            "metadata": self.metadata,
        }

