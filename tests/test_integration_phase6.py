"""
Cross-Phase Integration Test for Phase 6: RL Environment, State Observation, and Terminal Reasoning.

Validates the full multi-phase pipeline (Phase 1 -> Phase 2 -> Phase 3 -> Phase 4 -> Phase 5 -> Phase 6):
1. Dual-import compatibility (both amgot_vqa and root convenience aliases).
2. Closed-loop deliberation environment lifecycle (AMGoTEnv):
   - Sample & Prior Initialization (Stage A)
   - Action Space & Dynamic Action Masking (Stage B)
   - Specialized Reasoning Step Execution (Stage C)
   - Evidence Grounding Pipeline (Stage E)
   - Novelty Admission Gating (Stage F)
   - Graph-of-Thought Dynamic Construction & Edge Wiring (Stage G)
   - Signed Relational Propagation & Belief Refinement (Stage H)
   - Progress Indicator Vector Computation (Stage I)
   - Systematic Cross-Modal Faithfulness Verification (Stage J)
   - Persistent Selective Failure Memory Logging (Stage K)
   - Fixed-Dimensional State Observation Encoding (Stage L)
   - Faithfulness-Aware Terminal Log-Space Decision (Stage M)
   - Provenance-Grounded Structured Explanation (Stage N)
3. Conformance to §17 trace schema via validate_trace_dict.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

# 1. Dual-Import Verification
from amgot_vqa.controller import (
    ActionSpaceManager,
    OperationType,
    ProgressState,
    ReasoningAction,
    StateEncoder,
    compute_progress,
)
from controller import (
    ActionSpaceManager as RootActionSpaceManager,
    StateEncoder as RootStateEncoder,
    ProgressState as RootProgressState,
)

from amgot_vqa.env import AMGoTEnv
from env import AMGoTEnv as RootAMGoTEnv

from amgot_vqa.pipeline import (
    ProvenanceExplanation,
    ProvenanceGenerator,
    ReasoningStepDispatcher,
    TerminalDecision,
    make_terminal_decision,
)
from pipeline import (
    ProvenanceGenerator as RootProvenanceGenerator,
    TerminalDecision as RootTerminalDecision,
    make_terminal_decision as root_make_terminal_decision,
)

from amgot_vqa.backbones.embedder import get_embedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.core.types import Sample
from amgot_vqa.utils.trace_logger import validate_trace_dict


class TestPhase6DualImports:
    """Verifies that all new Phase 6 modules are importable from both amgot_vqa and root."""

    def test_imports_match(self):
        assert ActionSpaceManager is RootActionSpaceManager
        assert StateEncoder is RootStateEncoder
        assert ProgressState is RootProgressState
        assert AMGoTEnv is RootAMGoTEnv
        assert ProvenanceGenerator is RootProvenanceGenerator
        assert TerminalDecision is RootTerminalDecision
        assert make_terminal_decision is root_make_terminal_decision


class TestPhase6FullClosedLoopIntegration:
    """End-to-end integration of Phase 1 through Phase 6 deliberation."""

    @pytest.fixture
    def test_sample(self):
        # A realistic ScienceQA / OK-VQA style sample with a clear visual target
        img = Image.new("RGB", (100, 100), color="red")
        return Sample(
            id="phase6_int_sample_01",
            dataset="scienceqa",
            image=img,
            question="What is the color of the square displayed?",
            choices=["red", "blue", "yellow", "green"],
            answers=["red"],
        )

    def test_multi_round_deliberation_and_provenance(self, test_sample):
        """
        Executes a 3-round deliberation episode:
        Round 1: Invoke A_vis -> grounds evidence, updates GoT, updates beliefs.
        Round 2: Expand on node -> further refines graph.
        Round 3: Stop -> triggers Stage M terminal decision & Stage N provenance explanation.
        Validates output against §17 schema specifications.
        """
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)

        env = AMGoTEnv(
            vlm_client=vlm,
            llm_client=llm,
            embedder=embedder,
            max_budget=5.0,
            max_rounds=5,
            eta=0.5,
        )

        # -------------------------------------------------------------
        # 1. Reset Environment (Stage A, B, L)
        # -------------------------------------------------------------
        s_0, info_0 = env.reset(sample=test_sample)

        assert isinstance(s_0, np.ndarray)
        assert s_0.shape == (128,)
        assert s_0.dtype == np.float32
        assert not np.isnan(s_0).any()

        assert info_0["round"] == 0
        assert info_0["sample_id"] == "phase6_int_sample_01"
        assert len(info_0["candidates"]) == 4
        assert pytest.approx(sum(info_0["beliefs"]), abs=1e-3) == 1.0

        mask_0 = info_0["valid_action_mask"]
        assert mask_0.sum() == 7  # 6 Invoke + 1 Stop

        rounds_trace = []

        # -------------------------------------------------------------
        # 2. Step 1: Invoke A_vis (Visual Specialist)
        # -------------------------------------------------------------
        # Action 0: Invoke A_vis
        s_1, r_1, term_1, trunc_1, info_1 = env.step(0)

        assert not term_1
        assert not trunc_1
        assert info_1["round"] == 1
        assert info_1["action"]["operation"] == "Invoke"
        assert info_1["action"]["target"] == "Vis"
        assert len(env.graph.nodes()) > 0
        assert info_1["budget"] < 5.0
        assert "reward_components" in info_1

        rounds_trace.append({
            "t": 1,
            "state_summary": s_0.tolist()[:16],
            "valid_actions": [i for i, v in enumerate(mask_0) if v],
            "selected_action": "Invoke",
            "target": "Vis",
            "evidence": info_1["evidence"]["claim"],
            "issue": info_1["issue"],
            "grounded_evidence": info_1["evidence"],
            "novelty": info_1["novelty"],
            "graph_delta": {"added_nodes": len(env.graph.nodes()), "added_edges": len(env.graph.edges())},
            "beliefs_before": list(info_0["beliefs"]),
            "beliefs_after": list(info_1["beliefs"]),
            "progress": info_1["progress"],
            "verification": info_1["verification"],
            "reward_components": info_1["reward_components"],
            "reward": float(r_1),
            "cost": float(info_1["reward_components"]["action_cost"]),
            "remaining_budget": float(info_1["budget"]),
        })

        # -------------------------------------------------------------
        # 3. Step 2: Expand on existing node or Verify
        # -------------------------------------------------------------
        mask_1 = info_1["valid_action_mask"]
        # Select first valid Expand or Verify action
        expand_start = 6
        verify_start = 6 + 10 + 10 + 10
        target_action = expand_start if mask_1[expand_start] else verify_start

        s_2, r_2, term_2, trunc_2, info_2 = env.step(target_action)

        assert not term_2
        assert not trunc_2
        assert info_2["round"] == 2
        assert s_2.shape == (128,)
        assert not np.isnan(s_2).any()

        rounds_trace.append({
            "t": 2,
            "state_summary": s_1.tolist()[:16],
            "valid_actions": [i for i, v in enumerate(mask_1) if v],
            "selected_action": info_2["action"]["operation"],
            "target": info_2["action"]["target"],
            "evidence": info_2["evidence"]["claim"],
            "issue": info_2["issue"],
            "grounded_evidence": info_2["evidence"],
            "novelty": info_2["novelty"],
            "graph_delta": {"added_nodes": 0, "added_edges": 0},
            "beliefs_before": list(info_1["beliefs"]),
            "beliefs_after": list(info_2["beliefs"]),
            "progress": info_2["progress"],
            "verification": info_2["verification"],
            "reward_components": info_2["reward_components"],
            "reward": float(r_2),
            "cost": float(info_2["reward_components"]["action_cost"]),
            "remaining_budget": float(info_2["budget"]),
        })

        # -------------------------------------------------------------
        # 4. Step 3: Stop Action (Stage M & Stage N)
        # -------------------------------------------------------------
        stop_action_idx = env.action_space_size - 1
        s_3, r_3, term_3, trunc_3, info_3 = env.step(stop_action_idx)

        assert term_3 is True
        assert not trunc_3
        assert info_3["termination_reason"] == "stop_action"

        # Verify Stage M Terminal Decision
        term_dec = info_3["terminal_decision"]
        assert term_dec["prediction"] in test_sample.choices
        assert term_dec["normalized_prediction"] in test_sample.choices
        assert len(term_dec["fused_scores"]) == 4

        # Verify Stage N Provenance Explanation
        prov = info_3["provenance_explanation"]
        assert prov["sample_id"] == "phase6_int_sample_01"
        assert prov["prediction"] == term_dec["prediction"]
        assert 0.0 <= prov["final_belief"] <= 1.0
        assert 0.0 <= prov["final_faithfulness"] <= 1.0
        assert len(prov["executed_actions"]) >= 3
        assert len(prov["human_readable_summary"]) > 0

        # -------------------------------------------------------------
        # 5. Schema Validation (§17 JSONL Trace Specification)
        # -------------------------------------------------------------
        full_trace_record = {
            "sample_id": test_sample.id,
            "dataset": test_sample.dataset,
            "question": test_sample.question,
            "prediction": info_3["prediction"],
            "ground_truth": test_sample.answers[0],
            "task_score": float(info_3["task_score"]),
            "candidates": [c.to_dict() for c in env.candidates],
            "rounds": rounds_trace,
            "termination_reason": info_3["termination_reason"],
            "final_supporting_subgraph": {
                "nodes": prov["supporting_nodes"],
                "edges": prov["supporting_edges"],
            },
            "provenance_explanation": prov,
            "runtime": 0.42,
            "tokens": {"total": 500, "prompt": 400, "completion": 100},
            "model_calls": 3,
            "seed": 42,
            "config_hash": "mock_hash_phase6",
        }

        # Must not raise ValueError or TypeError
        validate_trace_dict(full_trace_record)

