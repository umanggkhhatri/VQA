"""Agents package for AMGoT-VQA."""

from .base import BaseAgent
from .prompts import build_agent_prompt, extract_json_or_fallback
from .specialized import (
    VisualAgent,
    SpatialAgent,
    CountingAgent,
    SemanticAgent,
    CommonsenseAgent,
    LogicalAgent,
    get_agent,
    AGENT_CLASSES,
)

__all__ = [
    "BaseAgent",
    "build_agent_prompt",
    "extract_json_or_fallback",
    "VisualAgent",
    "SpatialAgent",
    "CountingAgent",
    "SemanticAgent",
    "CommonsenseAgent",
    "LogicalAgent",
    "get_agent",
    "AGENT_CLASSES",
]

