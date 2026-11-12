"""
Base Agent Interface for AMGoT-VQA Reasoning Capabilities.

Defines the abstract BaseAgent contract guaranteeing that all capability agents
return strongly typed, validated Evidence objects adhering to §5 and §6 specifications.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import Any, Dict, List, Optional, Union

from ..core.types import Candidate, Evidence

logger = logging.getLogger("AMGoT-VQA.Agents")


class BaseAgent(ABC):
    """
    Abstract base class for capability-specialized reasoning agents.
    Every agent wraps a frozen backbone (VLM or LLM) and returns structured Evidence.
    """

    def __init__(
        self,
        name: str = "A_vis",
        role: str = "Vis",
        vlm_client: Optional[Any] = None,
        llm_client: Optional[Any] = None,
    ):
        self.name = name
        self.role = role
        self.vlm_client = vlm_client
        self.llm_client = llm_client

    @abstractmethod
    def act(
        self,
        image: Optional[Any],
        question: str,
        candidates: Optional[List[Union[Candidate, str]]] = None,
        context: Optional[Dict[str, Any]] = None,
        round_num: int = 0,
    ) -> Evidence:
        """
        Executes reasoning action and returns validated Evidence.
        Must never throw an unhandled exception to prevent breaking the RL deliberation loop.
        """
        pass

    def __call__(
        self,
        image: Optional[Any],
        question: str,
        candidates: Optional[List[Union[Candidate, str]]] = None,
        context: Optional[Dict[str, Any]] = None,
        round_num: int = 0,
    ) -> Evidence:
        """Enables callable execution syntax: agent(image, question)."""
        return self.act(image, question, candidates=candidates, context=context, round_num=round_num)

