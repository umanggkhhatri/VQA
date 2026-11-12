"""
Multi-View Knowledge Base (MVKB) for AMGoT-VQA.

Implements the persistent deliberation memory storage specified in §6 (Stage E):
Stores provenance-aware KnowledgeTuple records across rounds.
Allows querying by candidate, round, and agent role, generating candidate summaries,
and serializing/deserializing the complete deliberation record.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

from ..core.types import KnowledgeTuple

logger = logging.getLogger("AMGoT-VQA.MVKB")


class MVKB:
    """
    Multi-View Knowledge Base (MVKB).
    Persistent memory repository storing all grounded evidence and hypotheses across rounds.
    Guarantees evidence is retained even if rejected from graph admission by novelty gates.
    """

    def __init__(self, records: Optional[List[KnowledgeTuple]] = None):
        self._records: List[KnowledgeTuple] = list(records) if records else []

    def add(self, record: KnowledgeTuple) -> None:
        """Appends a single KnowledgeTuple to the memory bank."""
        if not isinstance(record, KnowledgeTuple):
            raise TypeError(f"Expected KnowledgeTuple, got {type(record).__name__}")
        self._records.append(record)

    def add_batch(self, records: List[KnowledgeTuple]) -> None:
        """Appends multiple KnowledgeTuple records to the memory bank."""
        for rec in records:
            self.add(rec)

    def query_by_candidate(self, candidate: str) -> List[KnowledgeTuple]:
        """Returns all KnowledgeTuples relating to the given candidate hypothesis."""
        cand_norm = candidate.strip().lower()
        return [
            kt for kt in self._records
            if kt.candidate.strip().lower() == cand_norm or cand_norm in kt.candidate.strip().lower()
        ]

    def query_by_round(self, round_num: int) -> List[KnowledgeTuple]:
        """Returns all KnowledgeTuples gathered in the specified reasoning round."""
        return [kt for kt in self._records if kt.round == round_num or kt.round_num == round_num]

    def query_by_agent(self, agent_role: str) -> List[KnowledgeTuple]:
        """Returns all KnowledgeTuples contributed by the specified agent capability."""
        role_norm = agent_role.strip().lower()
        return [
            kt for kt in self._records
            if kt.agent_role.strip().lower() == role_norm
            or kt.action.strip().lower() == role_norm
        ]

    def get_all(self) -> List[KnowledgeTuple]:
        """Returns a copy of all stored KnowledgeTuples."""
        return list(self._records)

    def summary_for_candidate(self, candidate: str) -> Dict[str, Any]:
        """
        Aggregates evidence metrics for a candidate hypothesis:
        Returns count, mean/min/max local support phi, supporting claims, and contradicting claims.
        """
        tuples = self.query_by_candidate(candidate)
        if not tuples:
            return {
                "candidate": candidate,
                "count": 0,
                "mean_support": 0.5,
                "min_support": 0.5,
                "max_support": 0.5,
                "supporting_claims": [],
                "contradicting_claims": [],
            }

        scores = [kt.local_support for kt in tuples]
        mean_sc = sum(scores) / len(scores)
        min_sc = min(scores)
        max_sc = max(scores)

        supporting_claims: List[str] = []
        contradicting_claims: List[str] = []

        for kt in tuples:
            claim = ""
            if isinstance(kt.grounded_evidence, dict):
                claim = kt.grounded_evidence.get("claim", "")
            elif hasattr(kt.grounded_evidence, "claim"):
                claim = kt.grounded_evidence.claim
            if not claim:
                claim = kt.hypothesis

            if kt.local_support > 0.5 and claim:
                supporting_claims.append(claim)
            elif kt.local_support < 0.5 and claim:
                contradicting_claims.append(claim)

        return {
            "candidate": candidate,
            "count": len(tuples),
            "mean_support": float(mean_sc),
            "min_support": float(min_sc),
            "max_support": float(max_sc),
            "supporting_claims": supporting_claims,
            "contradicting_claims": contradicting_claims,
        }

    def clear(self) -> None:
        """Clears all stored records."""
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes MVKB to a plain dictionary."""
        return {
            "records": [kt.to_dict() for kt in self._records],
            "total_count": len(self._records),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MVKB:
        """Deserializes MVKB from dictionary data."""
        raw_list = data.get("records", [])
        records = [KnowledgeTuple(**item) for item in raw_list]
        return cls(records=records)

