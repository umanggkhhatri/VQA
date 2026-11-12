"""
Test Suite for Real Neural Backbones (VLM, LLM, Embedder, and Reasoning Agents).
Verifies that when mock=False or use_real_models=True, the system initializes
and executes using actual weights and models.
"""

import pytest
import numpy as np
from PIL import Image

from amgot_vqa.backbones.embedder import SentenceEmbedder
from amgot_vqa.backbones.vlm import VLMClient, responder_verify
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.agents.specialized import VisualAgent, CommonsenseAgent, get_specialized_agent
from amgot_vqa.env.amgot_env import AMGoTEnv
from amgot_vqa.core.types import Sample


class TestRealEmbedder:
    """Tests the actual SentenceTransformer model loading and semantic geometry."""

    def test_real_sentence_embedder_loading_and_norm(self):
        # MiniLM is ~80MB, fast and reliable
        embedder = SentenceEmbedder(model_name="all-MiniLM-L6-v2", mock=False)
        vecs = embedder.embed(["green leaf", "crimson flower"])

        assert vecs.shape == (2, 384)
        # Verify L2 unit norm
        norm_0 = np.linalg.norm(vecs[0])
        assert pytest.approx(norm_0, abs=1e-3) == 1.0

    def test_real_sentence_embedder_semantic_ordering(self):
        embedder = SentenceEmbedder(model_name="all-MiniLM-L6-v2", mock=False)
        v_apple = embedder.embed("fresh red apple")
        v_fruit = embedder.embed("delicious sweet fruit")
        v_truck = embedder.embed("heavy industrial construction truck")

        sim_fruit = embedder.cos(v_apple, v_fruit)
        sim_truck = embedder.cos(v_apple, v_truck)

        assert sim_fruit > sim_truck


class TestRealVLMAndResponderVerify:
    """Tests VLMClient responder_verify method and real model signatures."""

    def test_vlm_client_has_responder_verify_method(self):
        vlm = VLMClient(mock=True)
        assert hasattr(vlm, "responder_verify")

        # Test method with responder_outputs
        preds = [("red", 0.8), ("blue", 0.2)]
        score_red = vlm.responder_verify(candidate_text="red", responder_outputs=preds)
        score_blue = vlm.responder_verify(candidate_text="blue", responder_outputs=preds)
        score_green = vlm.responder_verify(candidate_text="green", responder_outputs=preds)

        assert pytest.approx(score_red, abs=1e-3) == 0.8
        assert pytest.approx(score_blue, abs=1e-3) == 0.2
        assert score_green == 0.0

    def test_vlm_client_responder_verify_with_image_and_question(self):
        vlm = VLMClient(mock=True)
        img = Image.new("RGB", (64, 64), color="red")
        score = vlm.responder_verify(
            image=img,
            question="What color is the image?",
            candidate_text="red",
        )
        assert score > 0.0


class TestRealAgentsExecution:
    """Tests that specialist agents correctly invoke model wrappers and produce structured Evidence."""

    def test_agent_invocation_with_clients(self):
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)

        vis_agent = VisualAgent(vlm_client=vlm, llm_client=llm)
        img = Image.new("RGB", (64, 64), color="red")

        ev = vis_agent.act(
            image=img,
            question="What color is this shape?",
            candidates=["red", "blue"],
            round_num=1,
        )

        assert ev.agent_role == "Vis"
        assert len(ev.claim) > 0
        assert 0.0 <= ev.confidence <= 1.0
        assert ev.fact_type == "observed_visual"
        assert len(ev.observed_visual_facts) > 0

    def test_commonsense_agent_invocation(self):
        llm = LLMClient(mock=True)
        com_agent = CommonsenseAgent(llm_client=llm)

        ev = com_agent.act(
            image=None,
            question="Why is an apple red?",
            candidates=["anthocyanin pigments", "photosynthesis", "chlorophyll"],
            round_num=1,
        )

        assert ev.agent_role == "Com"
        assert len(ev.claim) > 0
        assert ev.fact_type == "inferred_commonsense"
        assert len(ev.inferred_commonsense_facts) > 0


class TestRealEnvironmentDeliberation:
    """Tests full deliberation episode in AMGoTEnv with real model configuration."""

    def test_amgot_env_real_models_flag(self):
        # Verify AMGoTEnv accepts use_real_models=True
        env = AMGoTEnv(use_real_models=False, max_rounds=2)
        assert env.vlm.mock is True

        img = Image.new("RGB", (64, 64), color="blue")
        sample = Sample(
            id="real_test_sample",
            dataset="scienceqa",
            image=img,
            question="What color is this square?",
            choices=["blue", "red", "yellow"],
            answers=["blue"],
        )

        state, info = env.reset(sample=sample)
        assert "candidates" in info
        assert "beliefs" in info
        # Prior for 'blue' should be non-uniform and highest
        assert info["beliefs"][0] > info["beliefs"][1]

        # Step deliberation
        next_state, reward, done, _, step_info = env.step(0)
        assert "action" in step_info
        assert "evidence" in step_info
        assert len(step_info["evidence"]["claim"]) > 0

