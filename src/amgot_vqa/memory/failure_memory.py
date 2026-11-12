"""
Stage K: Persistent Failure Memory (Fmem).

Stores persistent structured records of undesirable reasoning:
- Redundant or off-topic reasoning rejected by the Novelty Gate (chi = 0).
- Cross-modal verification failures detected by Stage J (F_u < tau_f).

Distinct from MVKB, which stores the complete reasoning history.
Invariant: Successful actions (chi = 1 with zero verification failures) are NEVER stored in failure memory.
"""

from __future__ import annotations

from dataclasses import asdict
import logging
from typing import Any, Dict, List, Optional

from ..core.types import FailureRecord

logger = logging.getLogger("AMGoT-VQA.Memory.FailureMemory")


class FailureMemory:
    """
    Persistent deliberation failure memory (Fmem).
    Maintains structured failure feedback across reasoning rounds for state encoding and policy self-correction.
    """

    def __init__(self):
        self._records: List[FailureRecord] = []

    def maybe_record(
        self,
        action: str,
        issue: str,
        novelty_distance: float,
        chi: int,
        failures: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[FailureRecord]:
        """
        Conditionally persists an undesirable reasoning record to Failure Memory.
        
        RULES (Stage K & Section 15 Case 9):
        - If chi == 0 (novelty gate rejection), record as redundant/irrelevant issue.
        - If failures is non-empty (verifier failures), record with failure descriptors.
        - If chi == 1 AND failures is empty, do NOT record; return None.
        """
        curr_failures = list(failures) if failures is not None else []

        # Selective update invariant
        if int(chi) == 0 or len(curr_failures) > 0:
            record = FailureRecord(
                action=str(action),
                issue=str(issue),
                novelty=float(novelty_distance),
                admission=int(chi),
                descriptors=curr_failures,
            )
            self._records.append(record)
            logger.info(
                f"Recorded undesirable reasoning in FailureMemory: action='{action}', "
                f"chi={chi}, num_failures={len(curr_failures)}"
            )
            return record

        return None

    def add_record(self, record: FailureRecord) -> bool:
        """
        Appends a FailureRecord directly if it represents undesirable reasoning.
        Returns True if admitted, False if ignored.
        """
        if int(record.admission) == 0 or len(record.descriptors) > 0:
            self._records.append(record)
            return True
        return False

    def get_records(self) -> List[FailureRecord]:
        """Returns all persisted failure records in chronological order."""
        return list(self._records)

    def has_failures(self) -> bool:
        """Returns True if there is at least one recorded failure."""
        return len(self._records) > 0

    def count(self) -> int:
        """Returns the total number of failure records stored."""
        return len(self._records)

    def get_recent_failures(self, k: int = 5) -> List[FailureRecord]:
        """Returns the most recent k failure records."""
        return self._records[-k:] if k > 0 else []

    def summary(self) -> Dict[str, Any]:
        """Returns aggregated diagnostic summary of accumulated failures."""
        redundant_count = sum(1 for r in self._records if r.admission == 0)
        verifier_count = sum(1 for r in self._records if len(r.descriptors) > 0)
        total_descriptors = sum(len(r.descriptors) for r in self._records)

        return {
            "total_records": len(self._records),
            "redundant_issues": redundant_count,
            "verifier_failure_records": verifier_count,
            "total_failure_descriptors": total_descriptors,
            "has_failures": len(self._records) > 0,
        }

    def clear(self) -> None:
        """Clears all accumulated failure records."""
        self._records.clear()

    def reset(self) -> None:
        """Alias for clear()."""
        self.clear()

    def to_dict(self) -> List[Dict[str, Any]]:
        """Serializes failure memory to list of dictionaries."""
        return [r.to_dict() if hasattr(r, "to_dict") else asdict(r) for r in self._records]

    @classmethod
    def from_dict(cls, data: List[Dict[str, Any]]) -> FailureMemory:
        """Deserializes a list of dictionaries into a FailureMemory instance."""
        fmem = cls()
        for item in data:
            rec = FailureRecord(
                action=item.get("action", ""),
                issue=item.get("issue", ""),
                novelty=float(item.get("novelty", 0.0)),
                admission=int(item.get("admission", 0)),
                descriptors=item.get("descriptors", []),
            )
            fmem._records.append(rec)
        return fmem

