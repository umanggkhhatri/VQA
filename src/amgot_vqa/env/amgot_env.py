"""
Gymnasium-Compatible Reasoning Environment (AMGoTEnv).

Implements the sequential decision-making visual deliberation environment:
- State: Fixed-dimensional vector s_t in R^d (via StateEncoder)
- Action: Discrete index in [0, total_actions - 1] (via ActionSpaceManager)
- Action Masking: Dynamically computed valid action boolean mask
- Step Transition:
    Acquire Evidence -> Ground -> Novelty Gate -> GoT Update -> Relational Propagation
    -> Progress Indicator -> Systematic Verification -> Failure Memory -> State Encoding
- Reward Decomposition:
    Information gain, faithfulness improvement, relational reliability gain,
    action cost penalty, redundancy penalty, verification-failure penalty, terminal score.
"""

from __future__ import annotations

from dataclasses import asdict
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from ..backbones.embedder import SentenceEmbedder, get_embedder
from ..backbones.llm import LLMClient
from ..backbones.vlm import VLMClient
from ..controller.action_space import (
    ActionSpaceManager,
    OperationType,
    ReasoningAction,
    SPECIALIST_AGENTS,
)
from ..controller.progress import ProgressState, compute_progress
from ..controller.reward import RewardEngine
from ..controller.state_encoder import StateEncoder, FIXED_STATE_DIM
from ..core.types import Candidate, GoTNode, KnowledgeTuple, Sample, Trace
from ..datasets.scorers import score_prediction
from ..got.graph import ReasoningGraph
from ..got.propagation import refine_candidate_beliefs
from ..got.relation_estimator import RelationEstimator
from ..memory.failure_memory import FailureMemory
from ..memory.mvkb import MVKB
from ..memory.novelty import NoveltyGate
from ..pipeline.grounding import f_ground, f_issue, f_select, f_sup
from ..pipeline.initialize import InitialState, initialize_deliberation
from ..pipeline.provenance import ProvenanceExplanation, ProvenanceGenerator
from ..pipeline.reasoning_step import ReasoningStepDispatcher
from ..pipeline.terminal import TerminalDecision, make_terminal_decision

logger = logging.getLogger("AMGoT-VQA.Env")


class AMGoTEnv:
    """Gymnasium-compatible multi-agent Graph-of-Thought reasoning environment."""

    def __init__(
        self,
        vlm_client: Optional[VLMClient] = None,
        llm_client: Optional[LLMClient] = None,
        embedder: Optional[SentenceEmbedder] = None,
        max_budget: float = 10.0,
        max_rounds: int = 6,
        K: int = 5,
        tau: float = 0.3,
        eta: float = 0.5,
        tau_d: float = 0.75,
        tau_r: float = 0.30,
        tau_f: float = 0.50,
        lambda_c: float = 1.0,
        use_real_models: bool = False,
        vlm_choice: str = "blip2_3b",
        llm_choice: str = "qwen2.5-3b",
        embed_choice: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        state_dim: int = FIXED_STATE_DIM,
        reward_engine: Optional[RewardEngine] = None,
    ):
        mock_mode = not use_real_models
        self.vlm = vlm_client or VLMClient(model_name_or_choice=vlm_choice, device=device, mock=mock_mode)
        self.llm = llm_client or LLMClient(model_name_or_choice=llm_choice, device=device, mock=mock_mode)
        self.embedder = embedder or SentenceEmbedder(model_name=embed_choice, device=device, mock=mock_mode)

        self.max_budget = float(max_budget)
        self.max_rounds = int(max_rounds)
        self.K = int(K)
        self.tau = float(tau)
        self.eta = float(eta)

        # Gate and Verifier parameters
        self.tau_d = float(tau_d)
        self.tau_r = float(tau_r)
        self.tau_f = float(tau_f)
        self.lambda_c = float(lambda_c)

        # Reward engine (all reward coefficients managed by RewardEngine per RL_T.pdf §5)
        self.reward_engine = reward_engine or RewardEngine()

        # Subsystems
        self.observation_dim = int(state_dim)
        self.action_space_mgr = ActionSpaceManager()

        # Ablation flags (Phase 8: set by run_ablations.py, default False)
        self._disable_got_propagation = False    # Ablation 4: skip GoT belief update
        self._force_all_sup = False              # Ablation 5: all relations become SUP
        self._skip_verification = False          # Ablation 7: skip cross-modal verifier
        self._verifier_no_feedback = False       # Ablation 8: run verifier but don't feed into state

        self.state_encoder = StateEncoder(
            embedder=self.embedder,
            fixed_dim=self.observation_dim,
            max_budget=self.max_budget,
        )
        self.dispatcher = ReasoningStepDispatcher(vlm_client=self.vlm, llm_client=self.llm)
        self.estimator = RelationEstimator(
            lambda_r=0.5,
            min_relation_conf=0.5,
            llm_client=self.llm if not getattr(self.llm, "mock", False) else None,
        )
        from ..verifier.cross_modal import CrossModalVisualJudge
        from ..verifier.faithfulness import FaithfulnessEvaluator

        self.visual_judge = CrossModalVisualJudge(vlm_client=self.vlm, llm_client=self.llm)
        self.faithfulness_evaluator = FaithfulnessEvaluator(
            tau_f=self.tau_f,
            lambda_c=self.lambda_c,
            visual_judge=self.visual_judge,
        )
        self.provenance_gen = ProvenanceGenerator()

        # Action and observation space definitions
        self.action_space_size = self.action_space_mgr.total_actions

        # Episode runtime state
        self.current_sample: Optional[Sample] = None
        self.candidates: List[Candidate] = []
        self.cand_texts: List[str] = []
        self.current_beliefs: List[float] = []
        self.current_faithfulness: Dict[str, float] = {}
        self.current_node_faithfulness: Dict[str, float] = {}
        self.answer_consistency: float = 0.5
        self.budget: float = self.max_budget
        self.round_t: int = 0
        self.done: bool = False
        self.termination_reason: str = "running"

        self.graph: ReasoningGraph = ReasoningGraph()
        self.mvkb: MVKB = MVKB()
        self.novelty_gate: NoveltyGate = NoveltyGate(tau_d=self.tau_d, tau_r=self.tau_r, embedder=self.embedder)
        self.failure_memory: FailureMemory = FailureMemory()
        self.progress: ProgressState = ProgressState()

        self.action_history: List[Dict[str, Any]] = []
        self.issue_history: List[str] = []
        self.node_counter: int = 0

    def reset(
        self,
        sample: Optional[Sample] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Resets environment for a new deliberation episode.
        Returns (s_0, info).
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            # Also set legacy seed for backward compat with libraries using np.random
            np.random.seed(seed)

        if sample is None:
            if not getattr(self.vlm, "mock", False) or not getattr(self.llm, "mock", False):
                raise ValueError("sample must be provided when running AMGoTEnv with real models.")
            # Default mock sample for unit testing
            img = Image.new("RGB", (64, 64), color="red")
            sample = Sample(
                id="env_default_sample",
                dataset="scienceqa",
                image=img,
                question="What color is this square?",
                choices=["red", "blue", "green"],
                answers=["red"],
            )

        self.current_sample = sample
        self.graph.clear()
        self.mvkb.clear()
        self.novelty_gate.reset()
        self.failure_memory.clear()
        self.action_history.clear()
        self.issue_history.clear()
        self.node_counter = 0

        # Clear per-episode caches to avoid stale data across episodes
        self.faithfulness_evaluator._node_judgement_cache.clear()
        self.state_encoder._x0_cache.clear()

        self.budget = float(self.max_budget)
        self.round_t = 0
        self.done = False
        self.termination_reason = "running"

        # Stage A Initialization
        init_state: InitialState = initialize_deliberation(
            sample=sample,
            vlm_client=self.vlm,
            llm_client=self.llm,
            K=self.K,
            tau=self.tau,
        )
        self.candidates = init_state.candidates
        self.cand_texts = [c.text for c in self.candidates]
        self.current_beliefs = list(init_state.p0)

        # Initial progress
        self.progress = ProgressState(
            U=init_state.U0,
            Delta=init_state.Delta0,
            Gamma=0.0,
            IG=0.0,
            D=0.0,
            chi=1,
        )

        # Initial neutral faithfulness
        self.current_faithfulness = {c: 0.5 for c in self.cand_texts}
        self.current_node_faithfulness = {}
        self.answer_consistency = 0.5

        # Encode initial state s_0
        s_0, cs = self.state_encoder.encode(
            sample=self.current_sample,
            current_beliefs=self.current_beliefs,
            progress=self.progress,
            graph=self.graph,
            faithfulness_scores=self.current_faithfulness,
            failure_memory=self.failure_memory,
            remaining_budget=self.budget,
            answer_consistency=self.answer_consistency,
            round_t=self.round_t,
            max_rounds=self.max_rounds,
            candidates=self.cand_texts,
        )

        valid_mask = self.action_space_mgr.get_valid_mask(
            round_t=self.round_t,
            graph_nodes=self.graph.nodes(),
            budget=self.budget,
            candidates=self.cand_texts,
            max_rounds=self.max_rounds,
        )

        info = {
            "round": self.round_t,
            "valid_action_mask": valid_mask,
            "sample_id": self.current_sample.id,
            "candidates": self.cand_texts,
            "beliefs": self.current_beliefs,
            "budget": self.budget,
            "controller_state": cs.to_dict(),
        }

        return s_0, info

    def step(
        self,
        action: Union[ReasoningAction, int],
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one deliberation reasoning step.
        Returns (next_state, reward, terminated, truncated, info).
        """
        if self.done:
            raise RuntimeError("Cannot step in a completed episode. Call reset() first.")

        # Resolve action
        if isinstance(action, (int, np.integer)):
            action_obj = self.action_space_mgr.get_action(int(action))
        elif isinstance(action, ReasoningAction):
            action_obj = action
        else:
            raise TypeError(f"Invalid action type: {type(action)}")

        cost = self.action_space_mgr.get_cost(action_obj)
        self.budget = max(0.0, float(self.budget - cost))
        self.round_t += 1

        self.action_history.append(action_obj.to_dict())

        # -------------------------------------------------------------
        # Case A: Terminal STOP Operation
        # -------------------------------------------------------------
        if action_obj.operation == OperationType.STOP:
            self.done = True
            self.termination_reason = "stop_action"
            return self._handle_termination(action_obj, cost)

        # -------------------------------------------------------------
        # Case B: Non-Terminal Reasoning Action
        # -------------------------------------------------------------
        # Snapshot prior state for Stage O reward computation
        prior_graph = ReasoningGraph.from_dict(self.graph.to_dict())
        prior_faithfulness = dict(self.current_faithfulness)

        # 1. Dispatch action to acquire Evidence under full deliberation context C_t
        evidence = self.dispatcher.dispatch(
            action=action_obj,
            sample=self.current_sample,
            candidates=self.candidates,
            graph=self.graph,
            round_num=self.round_t,
            beliefs=self.current_beliefs,
            mvkb=self.mvkb,
            failure_memory=self.failure_memory,
        )

        # 2. Evidence Grounding Pipeline
        issue = f_issue(
            self.current_sample.question,
            self.cand_texts,
            llm_client=self.llm,
            issue_history=self.issue_history,
            evidence=evidence,
            action=action_obj,
        )
        self.issue_history.append(issue)
        region = f_ground(self.current_sample.image, evidence, vlm_client=self.vlm)
        affected = f_select(evidence, self.cand_texts, llm_client=self.llm)

        # 3. Stage F: Novelty Admission Gate
        novelty_res = self.novelty_gate.evaluate(issue, self.current_sample.question)
        if novelty_res.chi == 1:
            self.novelty_gate.add_issue(issue)

        # 4. Store in MVKB and Grow GoT
        admitted_nodes: List[GoTNode] = []
        for c_text in affected:
            phi = f_sup(
                evidence,
                region,
                c_text,
                client=self.llm,
                question=self.current_sample.question,
            )

            # MVKB stores all evidence regardless of novelty
            kt = KnowledgeTuple(
                round=self.round_t,
                action=evidence.action,
                issue=issue,
                grounded_evidence={"claim": evidence.claim, "region": region.to_dict()},
                candidate=c_text,
                hypothesis=f"Hypothesis regarding '{c_text}'",
                local_support=phi,
                agent_role=evidence.agent_role,
            )
            self.mvkb.add(kt)

            # Grow GoT only if admitted (chi=1)
            if novelty_res.chi == 1:
                node = GoTNode(
                    node_id=f"n_{self.node_counter}",
                    candidate=c_text,
                    hypothesis=kt.hypothesis,
                    evidence=evidence.claim,
                    action=evidence.action,
                    issue=issue,
                    local_support=phi,
                    round=self.round_t,
                    reliability=phi,
                )
                self.node_counter += 1
                self.graph.add_node(node)
                admitted_nodes.append(node)

        # 5. Estimate relations between admitted nodes and existing nodes (capped per Stage G)
        existing_nodes = [n for n in self.graph.nodes() if n not in admitted_nodes]
        for node_a in admitted_nodes:
            for src_node, dst_node in self.estimator.select_comparison_pairs(node_a, existing_nodes):
                edge = self.estimator.create_edge_if_valid(src_node, dst_node)
                if edge is not None:
                    # Ablation 5: Force all relations to SUP (+1.0)
                    if self._force_all_sup and edge is not None:
                        edge.relation = "SUP"
                        edge.signed_weight = 1.0
                    self.graph.add_edge(edge)

        # 6. Stage H: Signed Relational Propagation & Belief Refinement
        prior_beliefs = list(self.current_beliefs)
        # Ablation 4: Skip GoT propagation (keep beliefs unchanged)
        if not self._disable_got_propagation:
            prop_res = refine_candidate_beliefs(
                candidates=self.candidates,
                current_beliefs=self.current_beliefs,
                graph=self.graph,
                tau=self.tau,
            )
            self.current_beliefs = list(prop_res.updated_beliefs)
        else:
            # Create a minimal prop_res for downstream compatibility
            from amgot_vqa.got.propagation import PropagationResult
            prop_res = PropagationResult(
                updated_beliefs=list(self.current_beliefs),
                node_reliabilities={},
                candidate_graph_evidence={},
                candidate_beliefs_dict={c.text: b for c, b in zip(self.candidates, self.current_beliefs)},
            )

        # 7. Stage I: Progress Indicators
        self.progress = compute_progress(
            current_beliefs=self.current_beliefs,
            prior_beliefs=prior_beliefs,
            novelty_D=novelty_res.D,
            novelty_chi=novelty_res.chi,
        )

        # 8. Stage J: Systematic Cross-Modal Verification
        # Ablation 7: Skip verification entirely
        if self._skip_verification:
            from amgot_vqa.verifier.faithfulness import FaithfulnessResult
            from amgot_vqa.core.types import Verification
            v_res = FaithfulnessResult(
                verification=Verification(
                    answer_consistency=0.5,
                    node_visual_support={},
                    contradiction={},
                    faithfulness={c: 0.5 for c in self.cand_texts},
                    failures=[],
                ),
                candidate_faithfulness={c: 0.5 for c in self.cand_texts},
                node_faithfulness={},
                supporting_paths={},
                failures=[],
            )
        else:
            v_res = self.faithfulness_evaluator.verify_round(
                graph=self.graph,
                candidates=self.cand_texts,
                image=self.current_sample.image,
                question=self.current_sample.question,
                choices=self.current_sample.choices,
            )

        # Ablation 8: Run verifier but don't update faithfulness (no feedback into state)
        if not self._verifier_no_feedback:
            self.current_faithfulness = dict(v_res.candidate_faithfulness)
            self.current_node_faithfulness = dict(v_res.node_faithfulness)
            self.answer_consistency = float(v_res.verification.answer_consistency)
        # else: keep previous faithfulness values (or defaults from reset)

        # 9. Stage K: Persistent Failure Memory Update (Selective update)
        self.failure_memory.maybe_record(
            action=action_obj.op_name,
            issue=issue,
            novelty_distance=novelty_res.D,
            chi=novelty_res.chi,
            failures=v_res.failures,
        )

        # 10. Check Termination
        terminated = False
        if self.budget <= 0.0:
            terminated = True
            self.done = True
            self.termination_reason = "budget_exhausted"
        elif self.round_t >= self.max_rounds:
            terminated = True
            self.done = True
            self.termination_reason = "max_rounds_reached"

        # 11. Compute Stage O Reward
        terminal_info: Optional[Dict[str, Any]] = None
        if terminated:
            terminal_info = self._generate_terminal_artifacts()

        failing_node_ids = [
            f["node_id"] for f in v_res.failures if isinstance(f, dict) and "node_id" in f
        ]
        num_tokens = max(1, len(evidence.claim.split()) + len(issue.split()))
        step_reward, rb = self.reward_engine.compute_step_reward(
            beliefs_curr=self.current_beliefs,
            beliefs_prev=prior_beliefs,
            candidates=self.cand_texts,
            sample=self.current_sample,
            faithfulness_curr=self.current_faithfulness,
            faithfulness_prev=prior_faithfulness,
            graph_curr=self.graph,
            graph_prev=prior_graph,
            ig=self.progress.IG,
            chi=novelty_res.chi,
            action=action_obj,
            num_calls=1,
            num_tokens=num_tokens,
            new_nodes=admitted_nodes,
            failing_nodes=failing_node_ids,
            is_terminal=terminated,
            prediction=terminal_info["normalized_prediction"] if terminal_info else None,
            final_faithfulness=terminal_info["final_faithfulness"] if terminal_info else 0.5,
        )
        reward_components = rb.to_dict()
        reward_components.update(
            {
                "faithfulness": rb.faithfulness_improvement,
                "redundancy_penalty": rb.redundancy_penalty,
                "verification_fail_penalty": rb.verification_penalty,
                "task_score": rb.terminal_reward,
            }
        )

        # 12. Next State & Action Mask
        s_next, cs = self.state_encoder.encode(
            sample=self.current_sample,
            current_beliefs=self.current_beliefs,
            progress=self.progress,
            graph=self.graph,
            faithfulness_scores=self.current_faithfulness,
            failure_memory=self.failure_memory,
            remaining_budget=self.budget,
            answer_consistency=self.answer_consistency,
            round_t=self.round_t,
            max_rounds=self.max_rounds,
            candidates=self.cand_texts,
        )

        valid_mask = self.action_space_mgr.get_valid_mask(
            round_t=self.round_t,
            graph_nodes=self.graph.nodes(),
            budget=self.budget,
            candidates=self.cand_texts,
            max_rounds=self.max_rounds,
        )

        info = {
            "round": self.round_t,
            "action": action_obj.to_dict(),
            "evidence": evidence.to_dict(),
            "issue": issue,
            "novelty": {"D": novelty_res.D, "chi": novelty_res.chi},
            "beliefs": list(self.current_beliefs),
            "progress": self.progress.to_dict(),
            "verification": v_res.verification.to_dict(),
            "failures": list(v_res.failures),
            "reward_components": reward_components,
            "budget": self.budget,
            "termination_reason": self.termination_reason,
            "valid_action_mask": valid_mask,
        }

        # If terminated on budget or max rounds, attach final decision & explanation
        if terminal_info is not None:
            info.update(terminal_info)

        return s_next, step_reward, terminated, False, info

    def _handle_termination(
        self,
        action: ReasoningAction,
        cost: float,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Handles explicit Stop action termination."""
        terminal_info = self._generate_terminal_artifacts()

        # Compute Stage O terminal reward (absorbing terminal potential Phi(S_term) = 0)
        task_score = float(terminal_info["task_score"])
        final_faith = float(terminal_info["final_faithfulness"])
        term_reward, rb = self.reward_engine.compute_step_reward(
            beliefs_curr=self.current_beliefs,
            beliefs_prev=self.current_beliefs,
            candidates=self.cand_texts,
            sample=self.current_sample,
            faithfulness_curr=self.current_faithfulness,
            faithfulness_prev=self.current_faithfulness,
            graph_curr=self.graph,
            graph_prev=self.graph,
            ig=0.0,
            chi=1,
            action=action,
            num_calls=0,
            num_tokens=0,
            is_terminal=True,
            prediction=terminal_info["normalized_prediction"],
            final_faithfulness=final_faith,
        )
        reward_components = rb.to_dict()
        reward_components.update(
            {
                "task_score": task_score,
                "final_faithfulness": final_faith,
                "cost": cost,
            }
        )

        s_term, cs = self.state_encoder.encode(
            sample=self.current_sample,
            current_beliefs=self.current_beliefs,
            progress=self.progress,
            graph=self.graph,
            faithfulness_scores=self.current_faithfulness,
            failure_memory=self.failure_memory,
            remaining_budget=self.budget,
            answer_consistency=self.answer_consistency,
            round_t=self.round_t,
            max_rounds=self.max_rounds,
            candidates=self.cand_texts,
        )

        info = {
            "round": self.round_t,
            "action": action.to_dict(),
            "budget": self.budget,
            "termination_reason": self.termination_reason,
            "reward_components": reward_components,
            "valid_action_mask": np.array([True], dtype=bool),
        }
        info.update(terminal_info)

        return s_term, term_reward, True, False, info

    def _generate_terminal_artifacts(self) -> Dict[str, Any]:
        """Generates terminal decision and provenance explanation."""
        decision: TerminalDecision = make_terminal_decision(
            candidates=self.cand_texts,
            beliefs=self.current_beliefs,
            faithfulness_scores=self.current_faithfulness,
            eta=self.eta,
            m=1.0 if (self.current_sample is not None and self.current_sample.image is not None) else 0.0,
        )

        task_score = 0.0
        if self.current_sample and self.current_sample.answers:
            # Use raw prediction for scoring — score_prediction() applies the
            # correct per-dataset normalization internally (normalize_math for MATH,
            # normalize_answer for VQA, normalize_choice for ScienceQA).
            task_score = score_prediction(decision.prediction, self.current_sample)

        # Generate Provenance Explanation
        final_faith = float(self.current_faithfulness.get(decision.prediction, 0.5))
        final_belief = (
            float(self.current_beliefs[decision.candidate_idx])
            if 0 <= decision.candidate_idx < len(self.current_beliefs)
            else 0.5
        )

        explanation: ProvenanceExplanation = self.provenance_gen.generate(
            sample=self.current_sample,
            prediction=decision.prediction,
            final_belief=final_belief,
            final_faithfulness=final_faith,
            graph=self.graph,
            action_history=self.action_history,
            issue_history=self.issue_history,
            node_faithfulness=self.current_node_faithfulness,
            failures=self.failure_memory.get_records(),
        )

        return {
            "prediction": decision.prediction,
            "normalized_prediction": decision.normalized_prediction,
            "task_score": float(task_score),
            "final_belief": final_belief,
            "final_faithfulness": final_faith,
            "terminal_decision": decision.to_dict(),
            "provenance_explanation": explanation.to_dict(),
        }

