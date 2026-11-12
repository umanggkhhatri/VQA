"""
Cross-Phase Integration Test Suite: Phase 1 (Foundation) + Phase 2 (Backbones & Baselines).

Verifies seamless interoperability across:
1. Configuration loading (core/config.py) -> Dataset loaders (datasets/loaders.py)
2. Samples (core/types.py) -> Backbone inference (backbones/vlm.py, llm.py, embedder.py)
3. Inference outputs -> Text normalization (utils/text_norm.py) -> Scorers (datasets/scorers.py)
4. Full interaction pipeline -> §17 Atomic Trace Logging (utils/trace_logger.py)
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from PIL import Image

from amgot_vqa.core.config import AppConfig, load_config
from amgot_vqa.core.types import (
    Candidate,
    Evidence,
    GoTEdge,
    GoTNode,
    KnowledgeTuple,
    RelationType,
    Sample,
    Trace,
    Verification,
)
from amgot_vqa.datasets.loaders import load_benchmark
from amgot_vqa.datasets.scorers import score_prediction
from amgot_vqa.backbones.vlm import VLMClient, get_vlm_client, responder_verify, vlm_generate
from amgot_vqa.backbones.llm import LLMClient, get_llm_client, llm_complete
from amgot_vqa.backbones.embedder import SentenceEmbedder, cos, embed, get_embedder
from amgot_vqa.utils.text_norm import (
    normalize_answer,
    normalize_choice,
    normalize_math,
    soft_match,
)
from amgot_vqa.utils.trace_logger import TraceLogger


class TestConfigToDatasetIntegration:
    """Tests loading configs and passing them into dataset loaders."""

    @pytest.mark.parametrize(
        "bench_name,yaml_path",
        [
            ("scienceqa", "configs/benchmarks/scienceqa.yaml"),
            ("okvqa", "configs/benchmarks/okvqa.yaml"),
            ("vqa_introspect", "configs/benchmarks/vqa_introspect.yaml"),
            ("math", "configs/benchmarks/math.yaml"),
        ],
    )
    def test_benchmark_config_resolution_and_loading(self, bench_name: str, yaml_path: str):
        # 1. Load benchmark config with _base_ inheritance
        cfg = load_config(yaml_path)
        assert isinstance(cfg, AppConfig)
        assert cfg.dataset.name == bench_name

        # 2. Ingest samples using resolved configuration parameters
        max_samples = 5
        samples = load_benchmark(
            name=cfg.dataset.name,
            split=cfg.dataset.split,
            max_samples=max_samples,
        )

        assert isinstance(samples, list)
        assert len(samples) == max_samples
        for s in samples:
            assert isinstance(s, Sample)
            assert s.dataset == bench_name
            assert len(s.question) > 0

            # MATH benchmark invariant: strictly text-only
            if bench_name == "math":
                assert s.image is None
                assert s.metadata.get("is_text_only") is True

            # ScienceQA invariant: multiple choices present
            if bench_name == "scienceqa":
                assert isinstance(s.choices, list)
                assert len(s.choices) >= 2


class TestSampleToBackboneInferenceIntegration:
    """Tests feeding loaded dataset samples through VLM, LLM, and Embedder backbones."""

    def test_vlm_inference_on_multimodal_sample(self):
        # Create a realistic test image and sample
        img = Image.new("RGB", (64, 64), color="blue")
        sample = Sample(
            id="test_sqa_0",
            dataset="scienceqa",
            image=img,
            question="What color is the sky in this diagram?",
            choices=["red", "blue", "green"],
            answers=["blue"],
        )

        vlm = get_vlm_client(model_choice="blip2_3b", mock=True)
        # Test both instance method and top-level function
        out1 = vlm.generate(image=sample.image, prompt=sample.question, top_k=3)
        out2 = vlm_generate(image=sample.image, prompt=sample.question, top_k=3, mock=True)

        assert len(out1) == 3
        assert len(out2) == 3

        # Probability calibration check
        sum_p = sum(p for _, p in out1)
        assert sum_p == pytest.approx(1.0, abs=1e-5)

        # Test responder_verify
        top_cand = out1[0][0]
        v_score = responder_verify(candidate=top_cand, responder_outputs=out1)
        assert 0.0 <= v_score <= 1.0

    def test_llm_inference_on_text_only_math_sample(self):
        sample = Sample(
            id="test_math_0",
            dataset="math",
            image=None,  # MATH strictly text-only
            question="Solve for x: 2*x + 6 = 14",
            answers=["4"],
            metadata={"is_text_only": True},
        )

        llm = get_llm_client(model_choice="qwen2.5-3b", mock=True)
        ans1 = llm.complete(sample.question, max_tokens=50)
        ans2 = llm_complete(sample.question, max_tokens=50, mock=True)

        assert len(ans1) > 0
        assert len(ans2) > 0
        # Mock arithmetic heuristic solves 2*x + 6 = 14 -> 4
        assert "4" in ans1

    def test_embedder_semantic_representation_of_sample_and_candidates(self):
        embedder = get_embedder(mock=True)

        question = "Which organ pumps blood?"
        hypotheses = ["Heart pumps oxygenated blood", "Lungs perform gas exchange", "Kidneys filter blood"]

        # 1. Embed single and batch
        q_vec = embed(question, mock=True)
        h_vecs = embedder.embed(hypotheses)

        assert q_vec.shape == (1, 384)
        assert h_vecs.shape == (3, 384)

        # 2. Check L2 unit normalization
        assert np.linalg.norm(q_vec[0]) == pytest.approx(1.0, abs=1e-5)
        for i in range(3):
            assert np.linalg.norm(h_vecs[i]) == pytest.approx(1.0, abs=1e-5)

        # 3. Pairwise cosine similarities
        sim_heart = cos(q_vec[0], h_vecs[0])
        sim_lungs = cos(q_vec[0], h_vecs[1])
        assert -1.0 <= sim_heart <= 1.0
        assert -1.0 <= sim_lungs <= 1.0

        # 4. Multi-view embedding generation conforming to §7 MVKB
        mv = embedder.embed_multiview(
            visual_desc="Diagram of human circulatory system",
            textual_claim="The heart is a muscular organ",
            symbolic_rule="Pumps(Heart, Blood)",
        )
        assert set(mv.keys()) == {"visual", "textual", "symbolic"}
        for k, v in mv.items():
            assert v.shape == (384,)
            assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)


class TestInferenceToScorerAndNormalizationIntegration:
    """Tests piping model predictions through normalization and official scorers."""

    def test_scienceqa_choice_pipeline(self):
        sample = Sample(
            id="sqa_int_1",
            dataset="scienceqa",
            question="What state of matter is steam?",
            choices=["Solid", "Liquid", "Gas"],
            answers=["Gas"],
        )
        raw_pred = "  The answer is (C) Gas.  "
        norm_pred = normalize_choice(raw_pred)
        assert norm_pred == "C"

        score = score_prediction(prediction=raw_pred, sample=sample)
        assert score == 1.0

    def test_okvqa_soft_score_pipeline(self):
        sample = Sample(
            id="okvqa_int_1",
            dataset="okvqa",
            question="What is the animal standing in the grass?",
            answers=["dog", "dog", "dog", "puppy", "canine", "dog", "dog", "dog", "hound", "dog"],
        )
        pred = "a brown dog"
        cleaned = normalize_answer(pred)
        assert cleaned == "brown dog"

        # Soft matching allows 'dog' in 'brown dog' or soft_match
        score = score_prediction(prediction="dog", sample=sample)
        assert score == 1.0

    def test_math_symbolic_pipeline(self):
        sample = Sample(
            id="math_int_1",
            dataset="math",
            question="Solve 3*x = 15",
            answers=["5"],
            metadata={"is_text_only": True},
        )
        raw_pred = r"Therefore, the solution is \boxed{5}."
        norm_pred = normalize_math(raw_pred)
        assert norm_pred == "5"

        score = score_prediction(prediction=raw_pred, sample=sample)
        assert score == 1.0


class TestEndToEndTraceLoggingIntegration:
    """Tests complete integration cycle: Config -> Dataset -> Backbone -> Scorer -> §17 Trace."""

    def test_full_pipeline_round_trip_with_trace_logging(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            trace_path = Path(tmp_dir) / "integration_traces.jsonl"
            tracer = TraceLogger(trace_path)

            cfg = load_config("configs/default.yaml")
            vlm = get_vlm_client(model_choice=cfg.models.vlm_choice, mock=True)
            llm = get_llm_client(model_choice=cfg.models.llm_model, mock=True)
            embedder = get_embedder(mock=True)

            datasets = ["scienceqa", "okvqa", "vqa_introspect", "math"]
            recorded_traces = []

            for ds in datasets:
                samples = load_benchmark(ds, max_samples=2)
                for s in samples:
                    # 1. Direct answer generation
                    if s.dataset == "math":
                        pred = llm.complete(s.question)
                    else:
                        cands = vlm.generate(image=s.image, prompt=s.question, top_k=2)
                        pred = cands[0][0]

                    # 2. Score prediction
                    score = score_prediction(prediction=pred, sample=s)

                    # 3. Compute dense representations for candidate
                    cand_emb = embedder.encode(pred)[0]
                    assert cand_emb.shape == (384,)

                    # 4. Construct §17 Trace object
                    round_info = {
                        "t": 0,
                        "state_summary": {"budget": 10.0},
                        "valid_actions": ["Invoke", "Stop"],
                        "selected_action": "Stop",
                        "target": "null",
                        "evidence": {"claim": pred, "confidence": 1.0},
                        "issue": "initial_hypothesis",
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

                    tr = Trace(
                        sample_id=s.id,
                        dataset=s.dataset,
                        question=s.question,
                        prediction=pred,
                        ground_truth=s.answers[0] if s.answers else "",
                        task_score=float(score),
                        candidates=[{"text": pred, "p0": 1.0, "p_final": 1.0, "F_final": 1.0}],
                        rounds=[round_info],
                        termination_reason="direct_baseline",
                        final_supporting_subgraph={"nodes": [], "edges": []},
                        provenance_explanation={"strategy": "frozen_baseline"},
                        runtime=0.01,
                        tokens=10,
                        model_calls=1,
                        seed=cfg.general.seed,
                        config_hash=cfg.compute_hash(),
                    )
                    tracer.log_trace(tr)
                    recorded_traces.append(tr)

            # 5. Verify physical trace file on disk
            assert trace_path.is_file()
            read_back = TraceLogger.read_traces(trace_path)
            assert len(read_back) == 8  # 4 datasets * 2 samples

            # 6. Verify §17 fields are fully populated
            for item in read_back:
                assert "sample_id" in item
                assert "dataset" in item
                assert "question" in item
                assert "prediction" in item
                assert "task_score" in item
                assert "candidates" in item
                assert "rounds" in item
                assert "termination_reason" in item
                assert "config_hash" in item
                assert len(item["config_hash"]) == 16


class TestArchitecturalInvariantsAndEdgeCases:
    """Verifies strict adherence to architectural invariants defined in README.md."""

    def test_frozen_backbones_invariant(self):
        """Verifies backbones do not expose trainable parameters (frozen baseline)."""
        vlm = get_vlm_client(mock=True)
        llm = get_llm_client(mock=True)
        if vlm.model is not None and hasattr(vlm.model, "parameters"):
            for p in vlm.model.parameters():
                assert not p.requires_grad
        if llm.model is not None and hasattr(llm.model, "parameters"):
            for p in llm.model.parameters():
                assert not p.requires_grad

    def test_embedder_handles_empty_and_whitespace_inputs(self):
        """Embedder must produce valid (N, 384) unit-norm vectors even for empty strings."""
        embedder = get_embedder(mock=True)
        out = embedder.encode(["", "   ", "\n\t"])
        assert out.shape == (3, 384)
        for i in range(3):
            assert np.linalg.norm(out[i]) == pytest.approx(1.0, abs=1e-5)

    def test_cosine_similarity_numerical_bounds(self):
        """Cosine similarity must never return values outside [-1.0, 1.0]."""
        v1 = np.ones((384,), dtype=np.float32)
        v2 = np.ones((384,), dtype=np.float32)
        assert cos(v1, v2) == pytest.approx(1.0, abs=1e-5)
        assert cos(v1, -v2) == pytest.approx(-1.0, abs=1e-5)

    def test_strict_config_rejection_of_invalid_keys(self):
        """Strict schema validation must reject unknown hyperparameters."""
        invalid_yaml = """
        general:
          seed: 42
          non_existent_key: 123
        """
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            f.write(invalid_yaml)
            f.flush()
            with pytest.raises(ValueError, match="Unknown configuration key"):
                load_config(f.name)
