"""
Specialized Capability Agents for AMGoT-VQA.

Implements the 6 capability-specialized reasoning agents specified in §6 (Stage C):
1. A_vis (VisualAgent): Colors, shapes, attributes, textures, and visible objects.
2. A_spa (SpatialAgent): Directions, relative positions, scene layout, and distances.
3. A_cnt (CountingAgent): Strictly counts instances of target objects in the scene.
4. A_sem (SemanticAgent): Object categories, affordances, functions, and labels.
5. A_com (CommonsenseAgent): World facts, physical rules, and domain knowledge.
6. A_log (LogicalAgent): Compositional reasoning, condition checking, and candidate elimination.

All agents are role-conditioned prompts over shared frozen backbones (VLMClient / LLMClient).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type, Union

from ..core.types import Candidate, Evidence
from .base import BaseAgent
from .prompts import build_agent_prompt, extract_json_or_fallback

logger = logging.getLogger("AMGoT-VQA.SpecializedAgents")


class _CommonAgentImpl(BaseAgent):
    """Internal base implementing the standard execution pattern for all 6 agents."""

    def __init__(
        self,
        name: str,
        role: str,
        vlm_client: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        default_claim: str = "",
    ):
        super().__init__(name=name, role=role, vlm_client=vlm_client, llm_client=llm_client)
        self.default_claim = default_claim

    def _extract_candidate_texts(
        self, candidates: Optional[List[Union[Candidate, str]]]
    ) -> List[str]:
        if not candidates:
            return []
        texts: List[str] = []
        for c in candidates:
            if isinstance(c, Candidate):
                texts.append(c.text)
            else:
                texts.append(str(c))
        return texts

    def _execute_model(self, prompt: str, image: Optional[Any], question: str = "") -> str:
        """Dispatches prompt to VLM or LLM depending on agent capability and input availability."""
        # 1. Prefer VLM for visual agents when an image is present
        if self.role in ("Vis", "Spa", "Cnt", "Sem") and self.vlm_client is not None and image is not None:
            try:
                # For VLM backbones (like BLIP-2), pass concise visual question rather than multi-page schema prompt
                vlm_query = f"Question: {question} Answer:" if question else prompt
                results = self.vlm_client.generate(image=image, prompt=vlm_query, top_k=1, max_new_tokens=30)
                if results and isinstance(results, list):
                    cand = results[0]
                    if isinstance(cand, tuple) and len(cand) >= 1:
                        return str(cand[0])
                    elif isinstance(cand, Candidate):
                        return cand.text
                return str(results)
            except Exception as e:
                logger.warning(f"Agent {self.name} VLM execution error: {e}")

        # 2. Prefer LLM for reasoning / commonsense or when image is absent
        if self.llm_client is not None:
            try:
                out = self.llm_client.complete(prompt, max_tokens=150, temperature=0.0)
                if out:
                    return str(out)
            except Exception as e:
                logger.warning(f"Agent {self.name} LLM execution error: {e}")

        # 3. Fallback to VLM if LLM was unavailable
        if self.vlm_client is not None:
            try:
                vlm_query = f"Question: {question} Answer:" if question else prompt
                results = self.vlm_client.generate(image=image, prompt=vlm_query, top_k=1, max_new_tokens=30)
                if results and isinstance(results, list):
                    cand = results[0]
                    return str(cand[0]) if isinstance(cand, tuple) else str(cand)
            except Exception as e:
                logger.warning(f"Agent {self.name} secondary VLM fallback error: {e}")

        # 4. Deterministic heuristic fallback
        return self._heuristic_mock_response(prompt, image)

    def _heuristic_mock_response(self, prompt: str, image: Optional[Any]) -> str:
        """Deterministic mock response for sandboxed or offline execution."""
        return (
            f'{{"claim": "{self.default_claim}", '
            f'"fact_type": "{"observed_visual" if self.role in ("Vis", "Spa", "Cnt", "Sem") else "inferred_commonsense"}", '
            f'"observed_visual_facts": ["{self.default_claim}"] if "{self.role}" in ["Vis", "Spa", "Cnt", "Sem"] else [], '
            f'"inferred_commonsense_facts": ["{self.default_claim}"] if "{self.role}" in ["Com", "Log"] else [], '
            f'"visual_entities": ["target_object"], '
            f'"confidence": 0.85}}'
        )

    def act(
        self,
        image: Optional[Any],
        question: str,
        candidates: Optional[List[Union[Candidate, str]]] = None,
        context: Optional[Dict[str, Any]] = None,
        round_num: int = 0,
    ) -> Evidence:
        cand_texts = self._extract_candidate_texts(candidates)
        prompt = build_agent_prompt(self.name, question, cand_texts, context)

        raw_output = self._execute_model(prompt, image, question=question)
        parsed = extract_json_or_fallback(raw_output, agent_name=self.name, default_claim=self.default_claim)

        # Enforce strict architecture invariant: fact_type separation based on role
        if self.role in ("Vis", "Spa", "Cnt", "Sem"):
            fact_type = "observed_visual"
            obs_facts = parsed["observed_visual_facts"] or ([parsed["claim"]] if parsed["claim"] else [])
            inf_facts = []
        else:
            fact_type = "inferred_commonsense"
            obs_facts = []
            inf_facts = parsed["inferred_commonsense_facts"] or ([parsed["claim"]] if parsed["claim"] else [])

        return Evidence(
            round=round_num,
            action="Invoke",
            agent=self.name,
            agent_role=self.role,
            claim=parsed["claim"],
            regions=[],
            confidence=parsed["confidence"],
            raw_output=raw_output,
            fact_type=fact_type,
            observed_visual_facts=obs_facts,
            inferred_commonsense_facts=inf_facts,
            visual_entities=parsed["visual_entities"],
        )


class VisualAgent(_CommonAgentImpl):
    """A_vis: Observes colors, shapes, attributes, textures, and visible entities."""

    def __init__(self, vlm_client: Optional[Any] = None, llm_client: Optional[Any] = None):
        super().__init__(
            name="A_vis",
            role="Vis",
            vlm_client=vlm_client,
            llm_client=llm_client,
            default_claim="Observed distinct color, texture, and physical attributes on the primary subject.",
        )


class SpatialAgent(_CommonAgentImpl):
    """A_spa: Observes spatial layout, positions, directions, and distances."""

    def __init__(self, vlm_client: Optional[Any] = None, llm_client: Optional[Any] = None):
        super().__init__(
            name="A_spa",
            role="Spa",
            vlm_client=vlm_client,
            llm_client=llm_client,
            default_claim="Identified relative position and directional alignment of entities in the scene.",
        )


class CountingAgent(_CommonAgentImpl):
    """A_cnt: Strictly counts instances of target objects in the scene."""

    def __init__(self, vlm_client: Optional[Any] = None, llm_client: Optional[Any] = None):
        super().__init__(
            name="A_cnt",
            role="Cnt",
            vlm_client=vlm_client,
            llm_client=llm_client,
            default_claim="Counted the occurrences and distinct instances of the queried object.",
        )


class SemanticAgent(_CommonAgentImpl):
    """A_sem: Categorizes objects, affordances, functions, and fine-grained labels."""

    def __init__(self, vlm_client: Optional[Any] = None, llm_client: Optional[Any] = None):
        super().__init__(
            name="A_sem",
            role="Sem",
            vlm_client=vlm_client,
            llm_client=llm_client,
            default_claim="Identified semantic category, affordance, and functional role of visible entities.",
        )


class CommonsenseAgent(_CommonAgentImpl):
    """A_com: Injects external world facts, physical rules, and domain knowledge."""

    def __init__(self, vlm_client: Optional[Any] = None, llm_client: Optional[Any] = None):
        super().__init__(
            name="A_com",
            role="Com",
            vlm_client=vlm_client,
            llm_client=llm_client,
            default_claim="Applied relevant physical laws and external world knowledge to the situation.",
        )


class LogicalAgent(_CommonAgentImpl):
    """A_log: Compositional deductions, multi-step checking, and candidate elimination."""

    def __init__(self, vlm_client: Optional[Any] = None, llm_client: Optional[Any] = None):
        super().__init__(
            name="A_log",
            role="Log",
            vlm_client=vlm_client,
            llm_client=llm_client,
            default_claim="Performed logical deduction and process of elimination across candidate hypotheses.",
        )


# -------------------------------------------------------------------------
# Agent Registry & Factory
# -------------------------------------------------------------------------

AGENT_CLASSES: Dict[str, Type[BaseAgent]] = {
    "A_vis": VisualAgent,
    "Vis": VisualAgent,
    "visual": VisualAgent,
    "A_spa": SpatialAgent,
    "Spa": SpatialAgent,
    "spatial": SpatialAgent,
    "A_cnt": CountingAgent,
    "Cnt": CountingAgent,
    "counting": CountingAgent,
    "A_sem": SemanticAgent,
    "Sem": SemanticAgent,
    "semantic": SemanticAgent,
    "A_com": CommonsenseAgent,
    "Com": CommonsenseAgent,
    "commonsense": CommonsenseAgent,
    "A_log": LogicalAgent,
    "Log": LogicalAgent,
    "logical": LogicalAgent,
}


def get_agent(
    agent_name_or_role: str,
    vlm_client: Optional[Any] = None,
    llm_client: Optional[Any] = None,
) -> BaseAgent:
    """Factory function returning the instantiated capability agent."""
    key = str(agent_name_or_role).strip()
    cls = AGENT_CLASSES.get(key)
    if cls is None:
        # Case insensitive match
        for k, c in AGENT_CLASSES.items():
            if k.lower() == key.lower():
                cls = c
                break
    if cls is None:
        logger.warning(f"Unknown agent '{agent_name_or_role}'. Defaulting to VisualAgent (A_vis).")
        cls = VisualAgent

    return cls(vlm_client=vlm_client, llm_client=llm_client)


get_specialized_agent = get_agent

