"""
Per-sample JSONL trace logger adhering to §17 schema specs.

Provides structured logging and validation of execution traces for reproducibility,
provenance generation, and automated paper table generation.
"""

from __future__ import annotations

import json
from dataclasses import is_dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..core.types import Trace

REQUIRED_TOP_FIELDS = [
    "sample_id",
    "dataset",
    "question",
    "prediction",
    "ground_truth",
    "task_score",
    "candidates",
    "rounds",
    "termination_reason",
    "final_supporting_subgraph",
    "provenance_explanation",
    "runtime",
    "tokens",
    "model_calls",
    "seed",
    "config_hash",
]

REQUIRED_ROUND_FIELDS = [
    "t",
    "state_summary",
    "valid_actions",
    "selected_action",
    "target",
    "evidence",
    "issue",
    "grounded_evidence",
    "novelty",
    "graph_delta",
    "beliefs_before",
    "beliefs_after",
    "progress",
    "verification",
    "reward_components",
    "reward",
    "cost",
    "remaining_budget",
]


class TraceJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder to safely handle numpy types and non-serializable objects."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        return super().default(obj)


def validate_trace_dict(record: Dict[str, Any]) -> None:
    """Validates that a trace record dictionary satisfies the §17 schema specifications."""
    if not isinstance(record, dict):
        raise TypeError(f"Trace record must be a dict, got {type(record).__name__}")

    missing_top = [f for f in REQUIRED_TOP_FIELDS if f not in record]
    if missing_top:
        raise ValueError(f"Trace record missing required top-level fields: {missing_top}")

    if not isinstance(record["candidates"], list):
        raise TypeError(f"Field 'candidates' must be a list, got {type(record['candidates']).__name__}")

    if not isinstance(record["rounds"], list):
        raise TypeError(f"Field 'rounds' must be a list, got {type(record['rounds']).__name__}")

    for idx, r in enumerate(record["rounds"]):
        if not isinstance(r, dict):
            raise TypeError(f"Round {idx} must be a dict, got {type(r).__name__}")
        missing_round = [f for f in REQUIRED_ROUND_FIELDS if f not in r]
        if missing_round:
            raise ValueError(f"Round {idx} missing required fields: {missing_round}")


class TraceLogger:
    """
    Per-sample JSONL trace logger.
    Writes and reads valid JSONL trace files conforming to §17.
    """

    def __init__(self, log_path: Union[str, Path]):
        self.log_path = Path(log_path).resolve()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, trace: Union[Trace, Dict[str, Any]]) -> None:
        """
        Validates and logs a single sample trace to the JSONL file.
        Accepts a Trace dataclass or raw dictionary.
        """
        if isinstance(trace, Trace):
            record = trace.to_dict()
        elif isinstance(trace, dict):
            record = trace
        else:
            raise TypeError(f"Expected Trace or dict, got {type(trace).__name__}")

        validate_trace_dict(record)

        line = json.dumps(record, cls=TraceJSONEncoder, ensure_ascii=False)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # Alias for explicit log_trace callers
    log_trace = log

    @classmethod
    def read_traces(cls, path: Union[str, Path]) -> List[Dict[str, Any]]:
        """Reads all valid traces from a JSONL file."""
        file_path = Path(path).resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Trace file does not exist: {file_path}")

        records: List[Dict[str, Any]] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                clean = line.strip()
                if not clean:
                    continue
                try:
                    item = json.loads(clean)
                    validate_trace_dict(item)
                    records.append(item)
                except Exception as e:
                    raise ValueError(f"Invalid trace JSON at line {line_no} in {file_path}: {e}")
        return records


def build_blank_round(t: int = 0) -> Dict[str, Any]:
    """Helper to build a blank valid round dictionary matching §17 schema."""
    return {
        "t": t,
        "state_summary": {},
        "valid_actions": [],
        "selected_action": "Stop",
        "target": "null",
        "evidence": {},
        "issue": "",
        "grounded_evidence": {},
        "novelty": {"D": 0.0, "chi": 1},
        "graph_delta": {"nodes_added": 0, "edges_added": 0},
        "beliefs_before": [],
        "beliefs_after": [],
        "progress": {"U": 0.0, "Delta": 0.0, "Gamma": 0.0, "IG": 0.0},
        "verification": {"candidate_scores": {}, "node_scores": {}, "failures": []},
        "reward_components": {},
        "reward": 0.0,
        "cost": 0.0,
        "remaining_budget": 10.0,
    }
