"""
Tests verifying that NO false/silent mock, synthetic, or heuristic fallbacks exist
when real models or datasets fail or are unavailable.
"""

from __future__ import annotations

import builtins
import os
import sys
import types
from pathlib import Path
import pytest
from PIL import Image

from amgot_vqa.agents.specialized import CommonsenseAgent, VisualAgent, get_agent
from amgot_vqa.backbones.embedder import SentenceEmbedder, get_embedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.controller.action_space import OperationType, ReasoningAction
from amgot_vqa.controller.progress import ProgressState
from amgot_vqa.controller.state_encoder import StateEncoder
from amgot_vqa.core.types import GoTNode, Sample
from amgot_vqa.datasets.loaders import (
    load_math,
    load_okvqa,
    load_scienceqa,
    load_vqa_introspect,
)
from amgot_vqa.env.amgot_env import AMGoTEnv
from amgot_vqa.got.graph import ReasoningGraph
from amgot_vqa.got.relation_estimator import RelationEstimator
from amgot_vqa.pipeline.grounding import f_issue, f_select, f_sup
from amgot_vqa.pipeline.initialize import initialize_deliberation
from amgot_vqa.pipeline.reasoning_step import ReasoningStepDispatcher
from amgot_vqa.verifier.cross_modal import CrossModalVisualJudge


class _FailingVLM:
    def __init__(self):
        self.mock = False

    def generate(self, *args, **kwargs):
        raise RuntimeError("Simulated VLM failure")

    def responder_verify(self, *args, **kwargs):
        raise RuntimeError("Simulated VLM verify failure")


class _FailingLLM:
    def __init__(self):
        self.mock = False

    def complete(self, *args, **kwargs):
        raise RuntimeError("Simulated LLM failure")


class _FailingEmbedder:
    def __init__(self):
        self.mock = False

    def embed(self, *args, **kwargs):
        raise RuntimeError("Simulated Embedder failure")


class TestBackbonesThrowWithoutMockFallback:
    def test_vlm_init_failure_throws(self, monkeypatch):
        fake_tf = types.ModuleType("transformers")

        class _BoomProc:
            @classmethod
            def from_pretrained(cls, *a, **kw):
                raise OSError("BLIP-2 weights missing")

        fake_tf.AutoProcessor = _BoomProc
        fake_tf.Blip2Processor = _BoomProc
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)

        vlm = VLMClient(model_name_or_choice="blip2_3b", device="cpu", mock=False)
        with pytest.raises(OSError, match="BLIP-2 weights missing"):
            vlm.generate(Image.new("RGB", (16, 16)), "What color?")
        assert vlm.mock is False

    def test_vlm_inference_failure_throws(self):
        vlm = VLMClient(model_name_or_choice="blip2_3b", device="cpu", mock=False)
        vlm._initialized = True
        vlm.processor = object()

        class _BoomModel:
            def generate(self, **kwargs):
                raise RuntimeError("CUDA OOM")

        vlm.model = _BoomModel()
        with pytest.raises(Exception):
            vlm.generate(Image.new("RGB", (16, 16)), "What color?")

    def test_llm_openai_missing_key_throws(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        llm = LLMClient(model_name_or_choice="gpt-4o-mini", api_key="", mock=False)
        with pytest.raises(ValueError, match="OpenAI API key"):
            llm.complete("Hello")
        assert llm.mock is False

    def test_llm_local_init_failure_throws(self, monkeypatch):
        fake_tf = types.ModuleType("transformers")

        class _BoomTok:
            @classmethod
            def from_pretrained(cls, *a, **kw):
                raise OSError("LLM weights missing")

        fake_tf.AutoTokenizer = _BoomTok
        fake_tf.AutoModelForCausalLM = _BoomTok
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)

        llm = LLMClient(model_name_or_choice="qwen2.5-3b", device="cpu", mock=False)
        with pytest.raises(OSError, match="LLM weights missing"):
            llm.complete("Hello")
        assert llm.mock is False

    def test_embedder_init_and_encode_failure_throw(self, monkeypatch):
        fake_st = types.ModuleType("sentence_transformers")

        class _BoomST:
            def __init__(self, *a, **kw):
                raise OSError("Embedder weights missing")

        fake_st.SentenceTransformer = _BoomST
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

        emb = SentenceEmbedder(model_name="all-MiniLM-L6-v2", mock=False)
        with pytest.raises(OSError, match="Embedder weights missing"):
            emb.embed(["hello"])

        # Singleton must distinguish mock=True vs mock=False
        mock_emb = get_embedder(mock=True)
        real_emb = get_embedder(mock=False)
        assert mock_emb is not real_emb
        assert real_emb.mock is False


class TestDatasetLoadersThrowWithoutSyntheticFallback:
    @pytest.mark.parametrize(
        "loader_fn",
        [load_scienceqa, load_okvqa, load_vqa_introspect, load_math],
    )
    def test_loaders_throw_when_hub_and_disk_fail(self, monkeypatch, loader_fn):
        monkeypatch.delenv("AMGOT_OFFLINE_SYNTHETIC", raising=False)
        monkeypatch.delenv("AMGOT_DATA_DIR", raising=False)

        fake_ds = types.ModuleType("datasets")

        def _boom_load(*args, **kwargs):
            raise ConnectionError("Hub unreachable")

        fake_ds.load_dataset = _boom_load
        monkeypatch.setitem(sys.modules, "datasets", fake_ds)

        with pytest.raises(RuntimeError, match="Failed to load dataset"):
            loader_fn(max_samples=5)

    def test_corrupt_local_json_throws(self, monkeypatch, tmp_path: Path):
        monkeypatch.delenv("AMGOT_OFFLINE_SYNTHETIC", raising=False)
        bad_json = tmp_path / "scienceqa_test.json"
        bad_json.write_text("{not valid json", encoding="utf-8")

        with pytest.raises(Exception):
            load_scienceqa(split="test", max_samples=5, data_dir=tmp_path)


class TestPipelineAndAgentsThrowWithoutFallback:
    def test_agents_throw_on_backbone_error_and_missing_clients(self):
        vis = VisualAgent(vlm_client=_FailingVLM(), llm_client=_FailingLLM())
        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            vis.act(Image.new("RGB", (16, 16)), "What color?")

        com = CommonsenseAgent(llm_client=_FailingLLM())
        with pytest.raises(RuntimeError, match="Simulated LLM failure"):
            com.act(None, "Why?")

        unconfigured = VisualAgent(vlm_client=None, llm_client=None)
        with pytest.raises(RuntimeError, match="neither vlm_client nor llm_client"):
            unconfigured.act(None, "What?")

        with pytest.raises(ValueError, match="Unknown agent"):
            get_agent("nonexistent_agent")

    def test_initialize_throws_on_vlm_failure(self):
        mc_sample = Sample(
            id="s1",
            dataset="scienceqa",
            question="Pick one",
            choices=["a", "b"],
            answers=["a"],
        )
        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            initialize_deliberation(sample=mc_sample, vlm_client=_FailingVLM())

        oe_sample = Sample(id="s2", dataset="okvqa", question="What?", answers=["x"])
        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            initialize_deliberation(sample=oe_sample, vlm_client=_FailingVLM())

        with pytest.raises(ValueError, match="vlm_client is required"):
            initialize_deliberation(sample=oe_sample, vlm_client=None)

    def test_grounding_throws_on_llm_failure(self):
        llm = _FailingLLM()
        with pytest.raises(RuntimeError, match="Simulated LLM failure"):
            f_issue("What?", ["a", "b"], llm_client=llm)

        from amgot_vqa.core.types import Evidence

        ev = Evidence(claim="It is red.")
        with pytest.raises(RuntimeError, match="Simulated LLM failure"):
            f_select(ev, ["a", "b", "c"], llm_client=llm)

        with pytest.raises(RuntimeError, match="Simulated LLM failure"):
            f_sup(ev, None, "a", client=llm)

    def test_reasoning_step_dispatcher_throws_on_failure_or_empty_graph(self):
        dispatcher = ReasoningStepDispatcher(vlm_client=_FailingVLM(), llm_client=_FailingLLM())
        sample = Sample(
            id="s1",
            dataset="scienceqa",
            image=Image.new("RGB", (16, 16)),
            question="What?",
            choices=["a", "b"],
            answers=["a"],
        )
        graph = ReasoningGraph()

        with pytest.raises(RuntimeError, match="GoT graph has no nodes"):
            dispatcher.dispatch(
                ReasoningAction(OperationType.EXPAND, target="node_0", target_idx=0),
                sample,
                ["a", "b"],
                graph,
            )

        graph.add_node(GoTNode(node_id="n0", candidate="a", evidence="claim"))
        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            dispatcher.dispatch(
                ReasoningAction(OperationType.EXPAND, target="node_0", target_idx=0),
                sample,
                ["a", "b"],
                graph,
            )
        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            dispatcher.dispatch(
                ReasoningAction(OperationType.COMPARE, target="pair_0", target_idx=0),
                sample,
                ["a", "b"],
                graph,
            )
        with pytest.raises(RuntimeError, match="Simulated LLM failure"):
            dispatcher.dispatch(
                ReasoningAction(OperationType.REVISE, target="node_0", target_idx=0),
                sample,
                ["a", "b"],
                graph,
            )
        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            dispatcher.dispatch(
                ReasoningAction(OperationType.VERIFY, target="node_0", target_idx=0),
                sample,
                ["a", "b"],
                graph,
            )

    def test_relation_estimator_throws_on_llm_failure(self):
        est = RelationEstimator(llm_client=_FailingLLM())
        n1 = GoTNode(node_id="n1", candidate="a", evidence="claim 1")
        n2 = GoTNode(node_id="n2", candidate="b", evidence="claim 2")
        with pytest.raises(RuntimeError, match="Simulated LLM failure"):
            est.estimate_relation(n1, n2)

    def test_cross_modal_judge_throws_on_real_vlm_failure(self):
        judge = CrossModalVisualJudge(vlm_client=_FailingVLM())
        node = GoTNode(node_id="n1", candidate="a", evidence="red square")
        img = Image.new("RGB", (16, 16), color="red")

        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            judge.judge_node(node, image=img, question="What?")

        with pytest.raises(RuntimeError, match="Simulated VLM failure"):
            judge.compute_answer_consistency("a", "What?", image=img)

    def test_state_encoder_throws_on_embedder_failure(self):
        enc = StateEncoder(embedder=_FailingEmbedder())
        sample = Sample(id="s1", dataset="math", question="2+2?", answers=["4"])
        with pytest.raises(RuntimeError, match="Simulated Embedder failure"):
            enc.encode(
                sample=sample,
                current_beliefs=[1.0],
                progress=ProgressState(),
                graph=ReasoningGraph(),
            )

    def test_amgot_env_requires_sample_with_real_models_and_wires_real_clients(self):
        env = AMGoTEnv(
            vlm_client=_FailingVLM(),
            llm_client=_FailingLLM(),
            embedder=_FailingEmbedder(),
            use_real_models=True,
        )
        assert env.estimator.llm_client is not None
        with pytest.raises(ValueError, match="sample must be provided"):
            env.reset(sample=None)
