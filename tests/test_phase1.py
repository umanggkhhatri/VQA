"""
Unit tests for AMGoT-VQA Phase 1: Foundation.

Tests all deliverables and acceptance criteria:
1. core/types.py (All 10 runtime dataclasses)
2. core/config.py (YAML config loader & strict schema validation)
3. datasets/loaders.py (ScienceQA, OK-VQA, VQA-Introspect, MATH with 100+ samples)
4. datasets/scorers.py (Official scoring functions)
5. utils/trace_logger.py (Per-sample JSONL trace logger & §17 schema validation)
6. utils/text_norm.py (Answer normalization & math cleaning)
"""

import os
import tempfile
from pathlib import Path
import pytest
import numpy as np

from amgot_vqa.core.types import (
    RelationType,
    Sample,
    Candidate,
    Evidence,
    KnowledgeTuple,
    GoTNode,
    GoTEdge,
    Verification,
    FailureRecord,
    ControllerState,
    Trace,
)
from amgot_vqa.core.config import (
    AppConfig,
    load_config,
    validate_config_dict,
)
from amgot_vqa.datasets.loaders import (
    load_scienceqa,
    load_okvqa,
    load_vqa_introspect,
    load_math,
    load_benchmark,
)
from amgot_vqa.datasets.scorers import (
    compute_vqa_soft_score,
    compute_exact_match,
    compute_choice_accuracy,
    compute_symbolic_equivalence,
    score_prediction,
)
from amgot_vqa.utils.text_norm import (
    normalize_answer,
    soft_match,
    normalize_choice,
    normalize_math,
)
from amgot_vqa.utils.trace_logger import (
    TraceLogger,
    validate_trace_dict,
    build_blank_round,
)


# =========================================================================
# 1. Tests for core/types.py (All 10 Runtime Dataclasses)
# =========================================================================
class TestCoreTypes:
    def test_sample_instantiation(self):
        s1 = Sample()
        assert s1.id == "sample_0"
        assert s1.image is None

        s2 = Sample(
            id="test_1",
            dataset="scienceqa",
            question="What is photosynthesis?",
            choices=["A process", "A planet"],
            answers=["A process"],
            metadata={"grade": 5},
        )
        assert s2.dataset == "scienceqa"
        d = s2.to_dict()
        assert d["id"] == "test_1"
        assert d["choices"] == ["A process", "A planet"]

    def test_candidate_instantiation(self):
        c = Candidate(candidate_id="c1", text="blue", current_belief=0.8)
        assert c.candidate_id == "c1"
        assert c.current_belief == 0.8
        assert c.to_dict()["text"] == "blue"

    def test_evidence_instantiation(self):
        e = Evidence(
            round=1,
            action="Invoke",
            agent="A_vis",
            claim="Detected red apple in center",
            regions=[[10, 20, 50, 60]],
            confidence=0.95,
        )
        assert e.agent == "A_vis"
        assert e.confidence == 0.95
        assert len(e.regions) == 1

    def test_knowledge_tuple_instantiation(self):
        kt = KnowledgeTuple(
            round=1,
            action="Invoke",
            issue="color of apple",
            grounded_evidence={"bbox": [10, 20, 30, 40]},
            candidate="red",
            hypothesis="The apple is red",
            local_support=0.85,
        )
        assert kt.issue == "color of apple"
        assert kt.local_support == 0.85

    def test_got_node_instantiation(self):
        node = GoTNode(
            node_id="n1",
            candidate="red",
            hypothesis="The apple is red",
            evidence="Detected red hue",
            action="Invoke",
            issue="color of apple",
            local_support=0.8,
            embedding=[0.1, 0.2, 0.3],
            round=1,
            reliability=0.82,
        )
        assert node.node_id == "n1"
        assert node.reliability == 0.82

    def test_got_edge_instantiation(self):
        edge = GoTEdge(
            src="n1",
            dst="n2",
            relation=RelationType.CON.value,
            confidence=0.9,
            signed_weight=-1.0,
        )
        assert edge.relation == "CON"
        assert edge.signed_weight == -1.0

    def test_verification_instantiation(self):
        v = Verification(
            answer_consistency=0.9,
            node_visual_support={"n1": 0.85},
            contradiction={"n1": 0.05},
            faithfulness={"n1": 0.80},
            failures=[],
        )
        assert v.answer_consistency == 0.9
        assert v.faithfulness["n1"] == 0.80

    def test_failure_record_instantiation(self):
        fr = FailureRecord(
            action="Expand",
            issue="shadow reflection",
            novelty=0.82,
            admission=0,
            descriptors=[{"type": "redundant_issue"}],
        )
        assert fr.admission == 0
        assert len(fr.descriptors) == 1

    def test_controller_state_instantiation(self):
        cs = ControllerState(
            multimodal_summary=[0.1, 0.2],
            beliefs=[0.7, 0.3],
            progress={"U": 0.4, "Delta": 0.4, "Gamma": 0.1, "IG": 0.2},
            budget=8.5,
        )
        assert cs.budget == 8.5
        assert cs.progress["Delta"] == 0.4

    def test_trace_instantiation(self):
        tr = Trace(
            sample_id="sample_42",
            dataset="okvqa",
            question="What is this?",
            prediction="cat",
            ground_truth="cat",
            task_score=1.0,
        )
        assert tr.task_score == 1.0
        assert tr.sample_id == "sample_42"


# =========================================================================
# 2. Tests for core/config.py (YAML Config Loader & Validation)
# =========================================================================
class TestCoreConfig:
    def test_load_default_yaml(self):
        default_path = Path("configs/default.yaml")
        assert default_path.is_file(), "configs/default.yaml must exist"
        cfg = load_config(default_path)
        assert isinstance(cfg, AppConfig)
        assert cfg.reasoning.K == 5
        assert cfg.reasoning.T_max == 5
        assert cfg.novelty.tau_d == 0.75
        assert cfg.got.lambda_r == 0.5
        assert cfg.verifier.alpha == 0.6
        assert len(cfg.compute_hash()) == 16

    def test_strict_reject_invalid_top_level_key(self):
        invalid_dict = {
            "unknown_section": {"foo": "bar"},
            "reasoning": {"K": 4},
        }
        with pytest.raises(ValueError, match="Unknown top-level configuration section"):
            validate_config_dict(invalid_dict)

    def test_strict_reject_invalid_child_key(self):
        invalid_dict = {
            "reasoning": {"non_existent_key": 42},
        }
        with pytest.raises(ValueError, match="Unknown configuration key 'non_existent_key'"):
            validate_config_dict(invalid_dict)

    def test_bounds_validation(self):
        # K must be positive
        with pytest.raises(ValueError, match="reasoning.K must be positive"):
            validate_config_dict({"reasoning": {"K": 0}})

        # tau_d must be in [0, 1]
        with pytest.raises(ValueError, match="novelty.tau_d must be in"):
            validate_config_dict({"novelty": {"tau_d": 1.5}})

    def test_base_yaml_inheritance(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f_base:
            f_base.write("reasoning:\n  K: 7\n  T_max: 3\n")
            base_name = f_base.name

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f_child:
            f_child.write(f"_base_: {Path(base_name).name}\nreasoning:\n  K: 10\n")
            child_name = f_child.name

        try:
            cfg = load_config(child_name)
            assert cfg.reasoning.K == 10
            assert cfg.reasoning.T_max == 3
        finally:
            os.remove(base_name)
            os.remove(child_name)


# =========================================================================
# 3. Tests for datasets/loaders.py (All 4 Datasets, 100+ samples)
# =========================================================================
class TestDatasetLoaders:
    def test_load_scienceqa(self):
        samples = load_scienceqa(split="test", max_samples=120)
        assert isinstance(samples, list)
        assert len(samples) >= 100
        first = samples[0]
        assert isinstance(first, Sample)
        assert first.dataset == "scienceqa"
        assert first.question != ""
        assert first.choices is not None and len(first.choices) >= 2
        assert len(first.answers) >= 1

    def test_load_okvqa(self):
        samples = load_okvqa(split="val", max_samples=110)
        assert isinstance(samples, list)
        assert len(samples) >= 100
        first = samples[0]
        assert isinstance(first, Sample)
        assert first.dataset == "okvqa"
        assert first.choices is None
        assert len(first.answers) >= 1

    def test_load_vqa_introspect(self):
        samples = load_vqa_introspect(split="val", max_samples=105)
        assert isinstance(samples, list)
        assert len(samples) >= 100
        first = samples[0]
        assert isinstance(first, Sample)
        assert first.dataset == "vqa_introspect"
        assert "parent_question" in first.metadata

    def test_load_math(self):
        samples = load_math(split="test", max_samples=115)
        assert isinstance(samples, list)
        assert len(samples) >= 100
        first = samples[0]
        assert isinstance(first, Sample)
        assert first.dataset == "math"
        # Architecture Invariant 11: MATH is strictly text-only
        assert first.image is None
        assert first.metadata.get("is_text_only") is True

    def test_load_benchmark_dispatcher(self):
        s = load_benchmark("scienceqa", max_samples=10)
        assert len(s) == 10
        with pytest.raises(ValueError, match="Unsupported dataset"):
            load_benchmark("non_existent_dataset")


# =========================================================================
# 4. Tests for datasets/scorers.py (Official Scoring Functions)
# =========================================================================
class TestScorers:
    def test_vqa_soft_score(self):
        # 3 or more matching answers -> 1.0
        gt3 = ["cat", "cat", "cat", "dog", "kitten"]
        assert compute_vqa_soft_score("cat", gt3) == 1.0

        # 2 matching answers -> 2/3 ≈ 0.6667
        gt2 = ["cat", "cat", "dog", "puppy"]
        assert pytest.approx(compute_vqa_soft_score("cat", gt2), 0.01) == 2 / 3

        # 1 matching answer -> 1/3 ≈ 0.3333
        gt1 = ["cat", "dog", "fish"]
        assert pytest.approx(compute_vqa_soft_score("cat", gt1), 0.01) == 1 / 3

        # 0 matching answers -> 0.0
        assert compute_vqa_soft_score("elephant", gt1) == 0.0

        # Empty predictions
        assert compute_vqa_soft_score("", gt3) == 0.0

    def test_exact_match(self):
        assert compute_exact_match("apple", ["apple", "banana"]) == 1.0
        assert compute_exact_match("Apple ", ["apple"]) == 1.0  # normalized
        assert compute_exact_match("orange", ["apple", "banana"]) == 0.0
        assert compute_exact_match("", ["apple"]) == 0.0

    def test_choice_accuracy(self):
        choices = ["Photosynthesis", "Cellular Respiration", "Mitosis", "Meiosis"]
        # Match by text
        assert compute_choice_accuracy("photosynthesis", "Photosynthesis", choices) == 1.0
        # Match by letter
        assert compute_choice_accuracy("A", "Photosynthesis", choices) == 1.0
        assert compute_choice_accuracy("(B)", "Cellular Respiration", choices) == 1.0
        # Match by index
        assert compute_choice_accuracy("0", "Photosynthesis", choices) == 1.0
        # Incorrect choice
        assert compute_choice_accuracy("C", "Photosynthesis", choices) == 0.0

    def test_symbolic_equivalence(self):
        # Exact string match
        assert compute_symbolic_equivalence("4", "4") == 1.0
        # Float match
        assert compute_symbolic_equivalence("0.5", "0.500") == 1.0
        # Fraction match
        assert compute_symbolic_equivalence("1/2", "0.5") == 1.0
        # LaTeX boxed
        assert compute_symbolic_equivalence("\\boxed{42}", "42") == 1.0
        # LaTeX math constructs
        assert compute_symbolic_equivalence("$2x + 1$", "2x + 1") == 1.0
        # Algebraic equivalence
        assert compute_symbolic_equivalence("2*(x + 1)", "2*x + 2") == 1.0
        # Non-equivalence
        assert compute_symbolic_equivalence("x + 1", "x + 2") == 0.0

    def test_score_prediction_dispatcher(self):
        s_vqa = Sample(dataset="okvqa", answers=["cat", "cat", "cat"])
        assert score_prediction("cat", s_vqa) == 1.0

        s_sci = Sample(dataset="scienceqa", choices=["Red", "Blue"], answers=["Red"])
        assert score_prediction("A", s_sci) == 1.0

        s_math = Sample(dataset="math", answers=["1/4"])
        assert score_prediction("0.25", s_math) == 1.0


# =========================================================================
# 5. Tests for utils/text_norm.py (Answer Normalization)
# =========================================================================
class TestTextNorm:
    def test_normalize_answer(self):
        assert normalize_answer("The Apple!") == "apple"
        assert normalize_answer("a dog.") == "dog"
        assert normalize_answer("three cars") == "3 cars"
        assert normalize_answer("  Red   Blue  ") == "red blue"
        assert normalize_answer("can't") == "cant"


    def test_soft_match(self):
        assert soft_match("dog", "a dog") is True
        assert soft_match("blue color", "blue") is True
        assert soft_match("cat", "dog") is False

    def test_normalize_choice(self):
        choices = ["Earth", "Mars", "Jupiter"]
        assert normalize_choice("(A)", choices) == "Earth"
        assert normalize_choice("Choice B", choices) == "Mars"
        assert normalize_choice("jupiter", choices) == "Jupiter"

    def test_normalize_math(self):
        assert normalize_math("$x = 5$") == "x = 5"
        assert normalize_math("\\boxed{\\frac{1}{2}}") == "(1)/(2)"


# =========================================================================
# 6. Tests for utils/trace_logger.py (JSONL Trace Logger & §17 Schema)
# =========================================================================
class TestTraceLogger:
    def test_trace_logging_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_file = Path(tmp_dir) / "test_trace.jsonl"
            logger = TraceLogger(log_file)

            blank_round = build_blank_round(t=0)
            blank_round["state_summary"] = {"s0": [0.1, 0.2]}
            blank_round["progress"]["IG"] = 0.15

            trace_data = {
                "sample_id": "sample_101",
                "dataset": "scienceqa",
                "question": "What is water?",
                "prediction": "liquid",
                "ground_truth": "liquid",
                "task_score": 1.0,
                "candidates": [
                    {"text": "liquid", "p0": 0.6, "p_final": 0.95, "F_final": 0.9}
                ],
                "rounds": [blank_round],
                "termination_reason": "stop_action",
                "final_supporting_subgraph": {"nodes": ["n1"], "edges": []},
                "provenance_explanation": {"summary": "Grounded visual evidence"},
                "runtime": 1.25,
                "tokens": 150,
                "model_calls": 3,
                "seed": 42,
                "config_hash": "a1b2c3d4e5f6g7h8",
            }

            # Must log without raising
            logger.log(trace_data)

            # File must exist and have 1 line
            assert log_file.is_file()
            traces = TraceLogger.read_traces(log_file)
            assert len(traces) == 1
            read_t = traces[0]
            assert read_t["sample_id"] == "sample_101"
            assert read_t["task_score"] == 1.0
            assert len(read_t["rounds"]) == 1

    def test_reject_invalid_trace_schema(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_file = Path(tmp_dir) / "invalid.jsonl"
            logger = TraceLogger(log_file)

            # Missing required fields
            invalid_record = {
                "sample_id": "bad_sample",
                "dataset": "okvqa",
            }
            with pytest.raises(ValueError, match="missing required top-level fields"):
                logger.log(invalid_record)
