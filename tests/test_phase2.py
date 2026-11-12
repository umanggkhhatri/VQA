"""
Unit and smoke tests for AMGoT-VQA Phase 2: Backbone Wrappers + Frozen Baseline.

Tests all deliverables and acceptance criteria:
1. backbones/vlm.py (Unified VLM wrapper: BLIP-2, LLaVA, Qwen2-VL, vlm_generate smoke test)
2. backbones/llm.py (Unified LLM wrapper: Phi-3, Qwen2.5, OpenAI, llm_complete smoke test)
3. backbones/embedder.py (Sentence embedder (N, 384) unit norm & mathematical cosine similarity)
4. scripts/run_baseline.py (End-to-end frozen baseline run, per-sample §17 traces, tables saved)
"""

import os
import tempfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from amgot_vqa.backbones.embedder import (
    SentenceEmbedder,
    cos,
    embed,
    get_embedder,
    EMBEDDING_DIM,
)
from amgot_vqa.backbones.llm import (
    LLMClient,
    get_llm_client,
    llm_complete,
)
from amgot_vqa.backbones.vlm import (
    VLMClient,
    get_vlm_client,
    responder_verify,
    vlm_generate,
)
from amgot_vqa.utils.trace_logger import TraceLogger
from scripts.run_baseline import run_baseline_evaluation


# =========================================================================
# 1. Tests for backbones/vlm.py (Unified VLM Wrapper)
# =========================================================================
class TestVLMBackbone:
    def test_vlm_client_initialization_families(self):
        # Supports BLIP-2, LLaVA, and Qwen2-VL
        client_blip = VLMClient(model_name_or_choice="blip2_3b", mock=True)
        assert client_blip.model_family == "blip2"

        client_llava = VLMClient(model_name_or_choice="llava_7b", mock=True)
        assert client_llava.model_family == "llava"

        client_qwen = VLMClient(model_name_or_choice="qwen2_vl_7b", mock=True)
        assert client_qwen.model_family == "qwen2_vl"

    def test_vlm_generate_smoke_test(self):
        """
        Exact smoke test ported from reference notebook Cell 6:
        Steel-blue square -> 'What color is this image? short answer:'
        Must return non-empty list of answers, sum(scores) == 1.0.
        """
        steel_blue = Image.new("RGB", (336, 336), color=(70, 130, 180))
        outputs = vlm_generate(
            steel_blue,
            "What color is this image? short answer:",
            top_k=2,
            mock=True,
        )

        assert len(outputs) >= 1, "VLM returned empty list"
        assert outputs[0][0] not in ("", "unknown"), f"VLM returned bad string: {outputs}"
        assert "blue" in outputs[0][0].lower()
        total_score = sum(s for _, s in outputs)
        assert abs(total_score - 1.0) < 0.01, f"Scores do not sum to 1: {outputs}"

    def test_vlm_generate_none_image(self):
        # Text-only query should not crash
        out = vlm_generate(
            None,
            "What is the capital of France?",
            top_k=1,
            mock=True,
        )
        assert len(out) == 1
        assert out[0][0] != ""
        assert abs(out[0][1] - 1.0) < 1e-4

    def test_vlm_top_k_candidates(self):
        img = Image.new("RGB", (100, 100), color=(255, 0, 0))
        for k in (1, 3, 5):
            res = vlm_generate(img, "What color?", top_k=k, mock=True)
            assert len(res) == k
            assert abs(sum(s for _, s in res) - 1.0) < 0.01

    def test_responder_verify(self):
        responder_outputs = [("cat", 0.8), ("small kitten", 0.2)]
        # Exact soft match
        assert responder_verify("cat", responder_outputs) == 0.8
        # Soft match
        assert responder_verify("small kitten", responder_outputs) == 0.2
        assert responder_verify("kitten", responder_outputs) == 0.2
        # Non-matching candidate
        assert responder_verify("elephant", responder_outputs) == 0.0



# =========================================================================
# 2. Tests for backbones/llm.py (Unified LLM Wrapper)
# =========================================================================
class TestLLMBackbone:
    def test_llm_client_initialization_families(self):
        # Supports Phi-3, Qwen2.5, and OpenAI
        client_phi = LLMClient(model_name_or_choice="phi3-mini", mock=True)
        assert client_phi.is_openai is False

        client_qwen = LLMClient(model_name_or_choice="qwen2.5-3b", mock=True)
        assert client_qwen.is_openai is False

        client_openai = LLMClient(model_name_or_choice="gpt-4o-mini", mock=True)
        assert client_openai.is_openai is True

    def test_llm_complete_smoke_test(self):
        """
        Exact smoke test ported from reference notebook Cell 7:
        'Reply with exactly one word: hello' -> 'hello'
        """
        resp = llm_complete(
            "Reply with exactly one word: hello",
            max_tokens=5,
            mock=True,
        )
        assert resp != "", "LLM returned empty string"
        assert resp.lower() == "hello"

    def test_llm_complete_math_smoke(self):
        resp = llm_complete(
            "Solve for x: 2*x + 6 = 14",
            max_tokens=10,
            mock=True,
        )
        assert resp == "4"


# =========================================================================
# 3. Tests for backbones/embedder.py (Embedder & Cosine Similarity)
# =========================================================================
class TestEmbedder:
    def test_embed_shape_and_dtype(self):
        texts = ["apple", "banana", "orange"]
        embs = embed(texts, mock=True)
        assert isinstance(embs, np.ndarray)
        assert embs.shape == (3, EMBEDDING_DIM)
        assert embs.dtype == np.float32

    def test_embed_single_string(self):
        emb = embed("single sentence", mock=True)
        assert emb.shape == (1, EMBEDDING_DIM)

    def test_embed_empty_list(self):
        embs = embed([], mock=True)
        assert embs.shape == (0, EMBEDDING_DIM)

    def test_embed_unit_l2_norm(self):
        """Embeddings must be unit L2-normalized: sum(v^2) == 1.0"""
        texts = ["hello world", "visual question answering", "reasoning graph"]
        embs = embed(texts, mock=True)
        norms = np.linalg.norm(embs, axis=1)
        for norm in norms:
            assert pytest.approx(norm, abs=1e-5) == 1.0

    def test_cosine_similarity_properties(self):
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        v3 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

        # Self-similarity cos(v, v) = 1.0
        assert cos(v1, v1) == pytest.approx(1.0, abs=1e-6)

        # Opposite vectors cos(v, -v) = -1.0
        assert cos(v1, v3) == pytest.approx(-1.0, abs=1e-6)

        # Orthogonal vectors cos(v, v_perp) = 0.0
        assert cos(v1, v2) == pytest.approx(0.0, abs=1e-6)

        # Arbitrary scaled vectors (scale invariant)
        assert cos(2.0 * v1, 5.0 * v1) == pytest.approx(1.0, abs=1e-6)

    def test_cosine_similarity_shape_mismatch(self):
        v1 = np.zeros((3,))
        v2 = np.zeros((4,))
        with pytest.raises(ValueError, match="Shape mismatch"):
            cos(v1, v2)


# =========================================================================
# 4. Tests for scripts/run_baseline.py (Frozen-Backbone Baseline)
# =========================================================================
class TestFrozenBaselineScript:
    def test_run_baseline_pipeline_across_all_datasets(self):
        """
        Executes baseline evaluation across all 4 datasets with max_samples=2,
        verifying trace generation, results table, and markdown summary.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            res = run_baseline_evaluation(
                config_path="configs/default.yaml",
                datasets=["scienceqa", "okvqa", "vqa_introspect", "math"],
                max_samples=2,
                output_dir=tmp_dir,
                mock=True,
            )

            # 1. Structure of overall result dictionary
            assert "datasets" in res
            assert len(res["datasets"]) == 4
            for ds in ["scienceqa", "okvqa", "vqa_introspect", "math"]:
                assert ds in res["datasets"]
                assert res["datasets"][ds]["samples"] == 2
                assert 0.0 <= res["datasets"][ds]["accuracy"] <= 100.0

            # 2. Check saved JSON
            json_file = Path(tmp_dir) / "baseline_results.json"
            assert json_file.is_file()

            # 3. Check saved Markdown summary
            md_file = Path(tmp_dir) / "baseline_summary.md"
            assert md_file.is_file()
            md_text = md_file.read_text()
            assert "Frozen-Backbone Baseline Results" in md_text
            assert "SCIENCEQA" in md_text
            assert "MATH" in md_text

            # 4. Check per-sample §17 traces for each dataset
            traces_dir = Path(tmp_dir) / "traces"
            assert traces_dir.is_dir()
            for ds in ["scienceqa", "okvqa", "vqa_introspect", "math"]:
                trace_file = traces_dir / f"{ds}_baseline.jsonl"
                assert trace_file.is_file()
                traces = TraceLogger.read_traces(trace_file)
                assert len(traces) == 2
                for tr in traces:
                    assert tr["dataset"] == ds
                    assert tr["termination_reason"] == "direct_baseline"
                    assert "task_score" in tr
                    assert len(tr["candidates"]) >= 1
