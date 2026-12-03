"""
Prompt Templates and Structured Parsing for AMGoT-VQA Specialized Agents.

Defines role-conditioned prompt templates and a hardened fallback parser that
extracts structured Evidence fields (claim, observed visual facts, inferred commonsense facts,
visual entities, confidence) from any VLM/LLM completion without crashing.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger("AMGoT-VQA.Prompts")

PROMPT_VERSION: str = "v2.0"

# -------------------------------------------------------------------------
# Prompt Templates for 6 Specialist Roles
# -------------------------------------------------------------------------

SYSTEM_PROMPT_HEADER = """You are a specialized reasoning agent in a multi-agent Visual Question Answering system.
Your job is to investigate an image and question from your specific capability standpoint.
You MUST output your finding as a strictly valid, non-empty JSON object adhering to this schema:
{
  "claim": "<concise 1-2 sentence statement of your finding>",
  "fact_type": "<observed_visual OR inferred_commonsense>",
  "observed_visual_facts": ["<purely visible fact 1>", "<purely visible fact 2>"],
  "inferred_commonsense_facts": ["<inferred deduction or domain rule 1>"],
  "visual_entities": ["<object or region 1>", "<object or region 2>"],
  "confidence": <float between 0.0 and 1.0>
}
Keep observed visual facts STRICTLY separate from inferred commonsense facts. Do not mix them.
Escape any LaTeX backslashes as \\\\ inside JSON strings, and NEVER return an empty {} object.
"""

ROLE_INSTRUCTIONS: Dict[str, str] = {
    "A_vis": (
        "ROLE: Visual Perception Specialist (A_vis).\n"
        "Focus exclusively on directly visible physical attributes: colors, textures, materials, "
        "shapes, lighting, and clearly visible objects. Set fact_type='observed_visual'."
    ),
    "A_spa": (
        "ROLE: Spatial Relationship Specialist (A_spa).\n"
        "Focus on relative positions, directions (left, right, above, below, behind, inside), "
        "distances, scene layout, and perspective between entities. Set fact_type='observed_visual'."
    ),
    "A_cnt": (
        "ROLE: Counting & Numerical Specialist (A_cnt).\n"
        "Focus strictly on counting specific entities or enumerating instances, parts, or groups "
        "present in the scene. Provide precise numerical findings. Set fact_type='observed_visual'."
    ),
    "A_sem": (
        "ROLE: Semantic & Functional Specialist (A_sem).\n"
        "Focus on fine-grained object categories, names, labels, affordances, and functions of "
        "identifiable objects. Set fact_type='observed_visual'."
    ),
    "A_com": (
        "ROLE: Commonsense & World Knowledge Specialist (A_com).\n"
        "Focus on external world knowledge, physical laws, biological rules, causal mechanisms, "
        "and cultural context that cannot be seen directly in pixels. Set fact_type='inferred_commonsense'."
    ),
    "A_log": (
        "ROLE: Compositional & Logical Deductions Specialist (A_log).\n"
        "Focus on multi-clause logical reasoning, condition checking, consistency verification, "
        "and process of elimination across candidate answers. Set fact_type='inferred_commonsense'."
    ),
}


VLM_ROLE_FOCUSES: Dict[str, str] = {
    "A_vis": "Observe visible colors, shapes, textures, materials, and key objects",
    "A_spa": "Observe spatial positions, directions (left/right/above/below), and scene layout",
    "A_cnt": "Count the exact number of relevant objects or instances shown",
    "A_sem": "Identify fine-grained object categories, labels, affordances, and functions",
    "A_com": "Identify physical rules, world knowledge, and causal facts",
    "A_log": "Compare the candidates logically and identify the key distinguishing visual clue",
}


def format_deliberation_context(
    candidates: Optional[List[str]] = None,
    beliefs: Optional[List[float]] = None,
    mvkb: Optional[Any] = None,
    graph: Optional[Any] = None,
    failure_memory: Optional[Any] = None,
    round_num: int = 0,
    is_text_only: bool = False,
    max_items: int = 3,
) -> Dict[str, Any]:
    """Builds compact C_t = (I, Q, Y, p_t, M_t, G_t, Fmem_t) summary for prompts."""
    ctx: Dict[str, Any] = {"is_text_only": is_text_only, "round": int(round_num)}

    if candidates and beliefs and len(candidates) == len(beliefs):
        ranked = sorted(zip(candidates, beliefs), key=lambda x: x[1], reverse=True)
        ctx["beliefs_summary"] = ", ".join(f"{c} ({p:.2f})" for c, p in ranked[:4])

    if mvkb is not None and hasattr(mvkb, "get_all"):
        entries = mvkb.get_all()
        if entries:
            recent = entries[-max_items:]
            clues = []
            for kt in recent:
                ge = kt.grounded_evidence if isinstance(kt.grounded_evidence, dict) else {}
                claim = str(ge.get("claim", "") or "").strip()
                if claim:
                    clues.append(f"[{kt.agent_role or kt.action}] {claim[:80]}")
            if clues:
                ctx["mvkb_summary"] = "; ".join(clues)

    if graph is not None and hasattr(graph, "nodes"):
        nodes = graph.nodes()
        edges = graph.edges() if hasattr(graph, "edges") else []
        if nodes:
            top_nodes = sorted(nodes, key=lambda n: float(getattr(n, "reliability", 0.0)), reverse=True)[:max_items]
            node_str = "; ".join(
                f"{n.node_id}({n.candidate}, rel={n.reliability:.2f}): {str(n.evidence)[:60]}"
                for n in top_nodes
            )
            ctx["got_summary"] = f"{len(nodes)} nodes, {len(edges)} edges | {node_str}"

    if failure_memory is not None and hasattr(failure_memory, "get_records"):
        recs = failure_memory.get_records()
        if recs:
            recent_fails = recs[-2:]
            fail_strs = []
            for rec in recent_fails:
                if rec.admission == 0:
                    fail_strs.append(f"redundant({rec.action}): {str(rec.issue)[:50]}")
                elif rec.descriptors:
                    d0 = rec.descriptors[0] if isinstance(rec.descriptors[0], dict) else {}
                    fail_strs.append(
                        f"{d0.get('failure_type', 'fail')}({d0.get('candidate', '')}): {str(d0.get('claim', ''))[:45]}"
                    )
            if fail_strs:
                ctx["failure_summary"] = "; ".join(fail_strs)

    return ctx


def build_vlm_agent_prompt(
    agent_name: str,
    question: str,
    candidates: Optional[List[str]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """Builds a concise, role-conditioned VQA prompt compatible with short-context VLMs (e.g. BLIP-2)."""
    role_focus = VLM_ROLE_FOCUSES.get(agent_name, VLM_ROLE_FOCUSES["A_vis"])
    hints: List[str] = []
    if context:
        if context.get("mvkb_summary"):
            hints.append(f"Prior clues: {str(context['mvkb_summary'])[:110]}")
        elif context.get("beliefs_summary"):
            hints.append(f"Top candidates: {str(context['beliefs_summary'])[:90]}")
        if context.get("failure_summary"):
            hints.append(f"Avoid: {str(context['failure_summary'])[:80]}")
    elif candidates:
        hints.append("Options: " + ", ".join(str(c) for c in candidates[:4]))

    hint_block = (" " + " | ".join(hints) + ".") if hints else ""
    return f"Task: {role_focus}.{hint_block} Question: {question} Answer:"


def build_agent_prompt(
    agent_name: str,
    question: str,
    candidates: Optional[List[str]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """Constructs role-conditioned prompt for a specialist agent."""
    role_instruction = ROLE_INSTRUCTIONS.get(agent_name, ROLE_INSTRUCTIONS["A_vis"])
    cands_str = ""
    if candidates:
        cands_str = "\nCompeting Candidate Answers:\n" + "\n".join(f"- {c}" for c in candidates)

    ctx_str = ""
    text_only_note = ""
    if context:
        if context.get("is_text_only"):
            text_only_note = (
                "\nNote: This is a text-only problem (no image is present). "
                "Set fact_type='inferred_commonsense', keep observed_visual_facts=[], "
                "and put your reasoning in claim and inferred_commonsense_facts."
            )
        ctx_items = [
            f"{k}: {v}"
            for k, v in context.items()
            if k not in ("image", "vlm_client", "is_text_only") and v not in (None, "", [])
        ]
        if ctx_items:
            ctx_str = "\nDeliberation Context (C_t):\n" + "\n".join(ctx_items)

    prompt = (
        f"{SYSTEM_PROMPT_HEADER}\n"
        f"{role_instruction}\n\n"
        f"Question to investigate: {question}"
        f"{cands_str}"
        f"{ctx_str}"
        f"{text_only_note}\n\n"
        "Return ONLY the non-empty JSON object. Do not include markdown preamble."
    )
    return prompt


# -------------------------------------------------------------------------
# Robust JSON Extraction and Fallback Parsing
# -------------------------------------------------------------------------

def _try_parse_json_dict(blob: str) -> Optional[Dict[str, Any]]:
    """Parses JSON dict, tolerating unescaped LaTeX backslashes inside strings."""
    if not blob:
        return None
    for candidate_str in (blob, re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", blob)):
        try:
            obj = json.loads(candidate_str)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def extract_json_or_fallback(
    raw_text: str,
    agent_name: str = "A_vis",
    default_claim: str = "",
) -> Dict[str, Any]:
    """
    Robustly parses agent output into Evidence fields.
    Handles pure JSON, markdown-wrapped JSON (```json ... ```), partial/LaTeX-escaped JSON,
    and unstructured text completions without throwing exceptions.
    """
    default_fact_type = "observed_visual" if agent_name in ("A_vis", "A_spa", "A_cnt", "A_sem") else "inferred_commonsense"

    parsed: Optional[Dict[str, Any]] = None

    if not raw_text or not raw_text.strip():
        return {
            "claim": default_claim or f"{agent_name} observed default feature.",
            "fact_type": default_fact_type,
            "observed_visual_facts": [default_claim] if default_fact_type == "observed_visual" and default_claim else [],
            "inferred_commonsense_facts": [default_claim] if default_fact_type == "inferred_commonsense" and default_claim else [],
            "visual_entities": [],
            "confidence": 0.8,
            "raw_output": raw_text or "",
        }

    # 1. Attempt markdown code block extraction
    json_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    if json_block_match:
        parsed = _try_parse_json_dict(json_block_match.group(1))

    # 2. Attempt direct JSON parsing of the entire string or substring
    if parsed is None:
        parsed = _try_parse_json_dict(raw_text.strip())
    if parsed is None:
        brace_match = re.search(r"(\{.*\})", raw_text, re.DOTALL)
        if brace_match:
            parsed = _try_parse_json_dict(brace_match.group(1))

    # 2b. Regex field extraction for malformed JSON with embedded LaTeX/quotes
    if parsed is None and '"claim"' in raw_text:
        m_claim = re.search(r'"claim"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_text, re.DOTALL)
        if m_claim:
            extracted_claim = m_claim.group(1).replace('\\"', '"').strip()
            if extracted_claim:
                m_conf = re.search(r'"confidence"\s*:\s*(0\.\d+|1\.0|\d+(?:\.\d+)?)', raw_text)
                parsed = {
                    "claim": extracted_claim,
                    "fact_type": default_fact_type,
                    "confidence": float(m_conf.group(1)) if m_conf else 0.8,
                }

    # 3. If valid JSON was found, clean and validate fields
    if isinstance(parsed, dict):
        claim = str(parsed.get("claim") or parsed.get("finding") or "").strip()
        fact_type = str(parsed.get("fact_type") or default_fact_type).strip()
        if fact_type not in ("observed_visual", "inferred_commonsense"):
            fact_type = default_fact_type

        obs_facts = parsed.get("observed_visual_facts", [])
        if not isinstance(obs_facts, list):
            obs_facts = [str(obs_facts)] if obs_facts else []
        obs_facts = [str(f).strip() for f in obs_facts if str(f).strip()]

        inf_facts = parsed.get("inferred_commonsense_facts", [])
        if not isinstance(inf_facts, list):
            inf_facts = [str(inf_facts)] if inf_facts else []
        inf_facts = [str(f).strip() for f in inf_facts if str(f).strip()]

        entities = parsed.get("visual_entities", [])
        if not isinstance(entities, list):
            entities = [str(entities)] if entities else []
        entities = [str(e).strip() for e in entities if str(e).strip()]

        try:
            confidence = float(parsed.get("confidence", 0.8))
        except (ValueError, TypeError):
            confidence = 0.8
        confidence = max(0.0, min(1.0, confidence))

        if not claim:
            claim = obs_facts[0] if obs_facts else (inf_facts[0] if inf_facts else "Extracted agent clue.")

        # Ensure separation: if fact_type is observed_visual, ensure at least one visual fact
        if fact_type == "observed_visual" and not obs_facts and claim:
            obs_facts = [claim]
        elif fact_type == "inferred_commonsense" and not inf_facts and claim:
            inf_facts = [claim]

        return {
            "claim": claim,
            "fact_type": fact_type,
            "observed_visual_facts": obs_facts,
            "inferred_commonsense_facts": inf_facts,
            "visual_entities": entities,
            "confidence": confidence,
            "raw_output": raw_text,
        }

    # 4. Fallback: Parse unstructured text using heuristics and regex
    clean_text = raw_text.strip()
    first_line = clean_text.split("\n")[0].strip()
    claim = first_line[:200] if first_line else default_claim or "Extracted feature finding."

    # Look for confidence numbers (e.g., "confidence: 0.85" or "85%")
    conf_match = re.search(r"(?:confidence|certainty|score)[:=\s]+(0\.\d+|1\.0|\d{1,3}%)", clean_text, re.IGNORECASE)
    confidence = 0.8
    if conf_match:
        val_str = conf_match.group(1)
        if "%" in val_str:
            confidence = float(val_str.replace("%", "")) / 100.0
        else:
            confidence = float(val_str)
    confidence = max(0.0, min(1.0, confidence))

    # Look for bullet points or entities
    entities: List[str] = []
    entity_matches = re.findall(r"(?:entity|object|region)[:\s]+([a-zA-Z0-9_\-\s]+)", clean_text, re.IGNORECASE)
    for em in entity_matches:
        for item in em.split(","):
            if item.strip() and len(item.strip()) < 40:
                entities.append(item.strip())

    obs_facts = [claim] if default_fact_type == "observed_visual" else []
    inf_facts = [claim] if default_fact_type == "inferred_commonsense" else []

    return {
        "claim": claim,
        "fact_type": default_fact_type,
        "observed_visual_facts": obs_facts,
        "inferred_commonsense_facts": inf_facts,
        "visual_entities": entities,
        "confidence": confidence,
        "raw_output": raw_text,
    }

