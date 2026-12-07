"""
Stage D: Action-Conditioned Evidence Acquisition Dispatcher.

Dispatches all 6 hierarchical reasoning operations:
1. Invoke: Executes specialized agent A_{z_t} on context
2. Expand: Deepens investigation on existing GoT node
3. Compare: Investigates distinguishing features between competing candidate pair
4. Revise: Re-examines existing GoT node hypothesis under updated context
5. Verify: Executes targeted verification of node against image pixels (RL action)
6. Stop: Terminal operation (signals deliberation completion)

Always returns a standardized Evidence object adhering to the core schema.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image

from ..agents.prompts import format_deliberation_context
from ..agents.specialized import get_specialized_agent, BaseAgent
from ..backbones.llm import LLMClient
from ..backbones.vlm import VLMClient
from ..controller.action_space import OperationType, ReasoningAction, SPECIALIST_AGENTS
from ..core.types import Candidate, Evidence, GoTNode, Sample
from ..got.graph import ReasoningGraph

logger = logging.getLogger("AMGoT-VQA.Pipeline.ReasoningStep")


def _context_block(delib_context: Optional[Dict[str, Any]]) -> str:
    """Formats non-empty C_t summary lines for graph operator prompts."""
    if not delib_context:
        return ""
    lines = []
    for key, label in (
        ("beliefs_summary", "Current beliefs"),
        ("mvkb_summary", "Prior MVKB clues"),
        ("got_summary", "Current GoT"),
        ("failure_summary", "Failures to avoid"),
    ):
        val = delib_context.get(key)
        if val:
            lines.append(f"{label}: {val}")
    return ("\n" + "\n".join(lines)) if lines else ""


class ReasoningStepDispatcher:
    """Dispatches hierarchical actions to specialized agents or graph reasoning operators."""

    def __init__(
        self,
        vlm_client: Optional[VLMClient] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self.vlm = vlm_client
        self.llm = llm_client

    def dispatch(
        self,
        action: ReasoningAction,
        sample: Sample,
        candidates: List[Union[Candidate, str]],
        graph: ReasoningGraph,
        round_num: int = 1,
        beliefs: Optional[List[float]] = None,
        mvkb: Optional[Any] = None,
        failure_memory: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Evidence:
        """
        Executes action a_t = (o_t, z_t) under C_t = (I, Q, Y, p_t, M_t, G_t, Fmem_t)
        and returns standardized Evidence E_{t+1}.
        """
        op = action.operation
        cand_texts = [c.text if isinstance(c, Candidate) else str(c) for c in candidates]
        delib_context = format_deliberation_context(
            candidates=cand_texts,
            beliefs=beliefs,
            mvkb=mvkb,
            graph=graph,
            failure_memory=failure_memory,
            round_num=round_num,
            is_text_only=sample.image is None,
        )
        if context:
            delib_context.update(context)

        if op == OperationType.INVOKE:
            return self._execute_invoke(action, sample, cand_texts, round_num, context=delib_context)
        elif op == OperationType.EXPAND:
            return self._execute_expand(action, sample, cand_texts, graph, round_num, context=delib_context)
        elif op == OperationType.COMPARE:
            return self._execute_compare(action, sample, cand_texts, graph, round_num, context=delib_context)
        elif op == OperationType.REVISE:
            return self._execute_revise(action, sample, cand_texts, graph, round_num, context=delib_context)
        elif op == OperationType.VERIFY:
            return self._execute_verify(action, sample, cand_texts, graph, round_num, context=delib_context)
        elif op == OperationType.STOP:
            return Evidence(
                round=round_num,
                action="Stop",
                agent="Controller",
                agent_role="Stop",
                claim="Deliberation terminated by controller stop action.",
                confidence=1.0,
            )
        else:
            raise ValueError(f"Unknown operation: {op}")

    def _execute_invoke(
        self,
        action: ReasoningAction,
        sample: Sample,
        candidates: List[str],
        round_num: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> Evidence:
        """Invokes one of the 6 specialized agent roles with full C_t context."""
        role = str(action.target) if action.target in SPECIALIST_AGENTS else SPECIALIST_AGENTS[0]
        agent = get_specialized_agent(role, vlm_client=self.vlm, llm_client=self.llm)
        ev = agent.act(
            image=sample.image,
            question=sample.question,
            candidates=candidates,
            context=context if context is not None else {"is_text_only": sample.image is None},
            round_num=round_num,
        )
        ev.action = "Invoke"
        return ev

    def _execute_expand(
        self,
        action: ReasoningAction,
        sample: Sample,
        candidates: List[str],
        graph: ReasoningGraph,
        round_num: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> Evidence:
        """Expands upon an existing GoT node with deeper visual/semantic detail."""
        target_node = self._resolve_target_node(action, graph)
        if target_node is None:
            raise RuntimeError("Cannot execute Expand: GoT graph has no nodes.")

        claim_base = target_node.evidence or target_node.hypothesis
        ctx_str = _context_block(context)
        prompt = (
            f"Question: {sample.question}\n"
            f"Current finding: \"{claim_base}\" for candidate '{target_node.candidate}'."
            f"{ctx_str}\n"
            "Investigate finer visual details or spatial relations that further refine or substantiate this finding.\n"
            "State a concise, specific refined claim:"
        )
        vlm_prompt = (
            f"Question: {sample.question} Looking closer at '{claim_base}' for '{target_node.candidate}', "
            "what specific visual detail or object type is visible? Answer:"
        )

        expanded_claim = ""
        if sample.image is not None and self.vlm is not None:
            preds = self.vlm.generate(sample.image, vlm_prompt, top_k=1)
            expanded_claim = preds[0][0] if preds else ""

        if not expanded_claim and self.llm is not None:
            expanded_claim = self.llm.complete(prompt, max_tokens=60)

        if not expanded_claim or not expanded_claim.strip():
            raise RuntimeError("Expand operation failed to obtain a claim from VLM/LLM.")

        return Evidence(
            round=round_num,
            action="Expand",
            agent="A_vis" if sample.image is not None else "A_log",
            agent_role="Vis" if sample.image is not None else "Log",
            claim=expanded_claim.strip(),
            confidence=0.85,
            fact_type="observed_visual" if sample.image is not None else "inferred_commonsense",
        )

    def _execute_compare(
        self,
        action: ReasoningAction,
        sample: Sample,
        candidates: List[str],
        graph: ReasoningGraph,
        round_num: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> Evidence:
        """Compares a pair of competing candidates to isolate discriminating evidence."""
        c1, c2 = self._resolve_candidate_pair(action, candidates)
        ctx_str = _context_block(context)
        prompt = (
            f"Question: {sample.question}\n"
            f"Competing candidate answers: Option 1: '{c1}', Option 2: '{c2}'."
            f"{ctx_str}\n"
            f"What specific observable visual or logical difference in the scene distinguishes '{c1}' from '{c2}'?\n"
            "State the key distinguishing evidence:"
        )
        vlm_prompt = (
            f"Question: Regarding '{sample.question}', does the image better support '{c1}' or '{c2}', and why? Answer:"
        )

        diff_claim = ""
        if sample.image is not None and self.vlm is not None:
            preds = self.vlm.generate(sample.image, vlm_prompt, top_k=1)
            diff_claim = preds[0][0] if preds else ""

        if not diff_claim and self.llm is not None:
            diff_claim = self.llm.complete(prompt, max_tokens=60)

        if not diff_claim or not diff_claim.strip():
            raise RuntimeError("Compare operation failed to obtain a claim from VLM/LLM.")

        return Evidence(
            round=round_num,
            action="Compare",
            agent="A_log",
            agent_role="Log",
            claim=diff_claim.strip(),
            confidence=0.80,
            fact_type="inferred_commonsense",
        )

    def _execute_revise(
        self,
        action: ReasoningAction,
        sample: Sample,
        candidates: List[str],
        graph: ReasoningGraph,
        round_num: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> Evidence:
        """Revises an existing hypothesis node in light of contradictory or updated clues."""
        target_node = self._resolve_target_node(action, graph)
        if target_node is None:
            raise RuntimeError("Cannot execute Revise: GoT graph has no nodes.")

        claim_base = target_node.evidence or target_node.hypothesis
        ctx_str = _context_block(context)
        prompt = (
            f"Question: {sample.question}\n"
            f"Previous claim: \"{claim_base}\" for candidate '{target_node.candidate}'."
            f"{ctx_str}\n"
            "Critically re-examine this claim against the scene. If there is ambiguity or error, state the revised finding:"
        )

        revised_claim = ""
        if self.llm is not None:
            revised_claim = self.llm.complete(prompt, max_tokens=60)
        if not revised_claim and sample.image is not None and self.vlm is not None:
            vlm_prompt = f"Question: Re-examine '{claim_base}' for '{sample.question}'. What is actually shown? Answer:"
            preds = self.vlm.generate(sample.image, vlm_prompt, top_k=1)
            revised_claim = preds[0][0] if preds else ""

        if not revised_claim or not revised_claim.strip():
            raise RuntimeError("Revise operation failed to obtain a claim from LLM/VLM.")

        return Evidence(
            round=round_num,
            action="Revise",
            agent="A_log",
            agent_role="Log",
            claim=revised_claim.strip(),
            confidence=0.75,
            fact_type="inferred_commonsense",
        )

    def _execute_verify(
        self,
        action: ReasoningAction,
        sample: Sample,
        candidates: List[str],
        graph: ReasoningGraph,
        round_num: int,
        context: Optional[Dict[str, Any]] = None,
    ) -> Evidence:
        """Targeted verification of node evidence against image pixels (RL action)."""
        target_node = self._resolve_target_node(action, graph)
        if target_node is None:
            raise RuntimeError("Cannot execute Verify: GoT graph has no nodes.")
        claim = target_node.evidence or target_node.hypothesis

        verify_prompt = f"Question: Does the image show or confirm that {claim}? Answer yes or no:"

        ver_claim = ""
        if sample.image is not None and self.vlm is not None:
            preds = self.vlm.generate(sample.image, verify_prompt, top_k=1)
            ver_claim = preds[0][0] if preds else ""
        elif self.llm is not None:
            ver_claim = self.llm.complete(
                f"Question: {sample.question}\nVerification target: \"{claim}\".\nIs this finding logically consistent and accurate?",
                max_tokens=60,
            )

        if not ver_claim or not ver_claim.strip():
            raise RuntimeError("Verify operation failed to obtain a claim from VLM/LLM.")

        return Evidence(
            round=round_num,
            action="Verify",
            agent="A_vis" if sample.image is not None else "A_log",
            agent_role="Vis" if sample.image is not None else "Log",
            claim=ver_claim.strip(),
            confidence=0.90,
            fact_type="observed_visual" if sample.image is not None else "inferred_commonsense",
        )

    def _resolve_target_node(self, action: ReasoningAction, graph: ReasoningGraph) -> Optional[GoTNode]:
        """Resolves target node from action index or identifier."""
        nodes = graph.nodes()
        if not nodes:
            return None
        if action.target_idx < len(nodes):
            return nodes[action.target_idx]
        # Out-of-bounds target index: log warning and return None instead of silently
        # falling back to the last node, which would mask action space bugs.
        logger.warning(
            f"target_idx={action.target_idx} out of bounds (graph has {len(nodes)} nodes). "
            "Returning None; caller should handle gracefully."
        )
        return None

    def _resolve_candidate_pair(self, action: ReasoningAction, candidates: List[str]) -> Tuple[str, str]:
        """Resolves candidate pair from action target index."""
        if len(candidates) < 2:
            c = candidates[0] if candidates else "candidate"
            return c, c
        import itertools
        pairs = list(itertools.combinations(candidates, 2))
        idx = action.target_idx % len(pairs)
        return pairs[idx]

