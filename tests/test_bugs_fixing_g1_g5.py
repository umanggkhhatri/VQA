"""
Unit & integration tests verifying fixes for G1-G5 and real-model audit bugs.
"""

from __future__ import annotations

import pytest
from PIL import Image

from amgot_vqa.agents.prompts import extract_json_or_fallback
from amgot_vqa.agents.specialized import (
    CountingAgent,
    SemanticAgent,
    SpatialAgent,
    VisualAgent,
)
from amgot_vqa.memory.failure_memory import FailureMemory
from amgot_vqa.memory.mvkb import MVKB
from amgot_vqa.backbones.embedder import get_embedder
from amgot_vqa.backbones.llm import LLMClient
from amgot_vqa.backbones.vlm import VLMClient
from amgot_vqa.controller.action_space import OperationType, ReasoningAction
from amgot_vqa.core.types import Evidence, GoTNode, Sample
from amgot_vqa.env.amgot_env import AMGoTEnv
from amgot_vqa.got.graph import ReasoningGraph
from amgot_vqa.got.relation_estimator import RelationEstimator
from amgot_vqa.pipeline.grounding import f_ground, f_issue, f_sup
from amgot_vqa.pipeline.initialize import initialize_deliberation
from amgot_vqa.pipeline.reasoning_step import ReasoningStepDispatcher
from amgot_vqa.verifier.cross_modal import CrossModalVisualJudge


class _RecordingVLM:
    def __init__(self, responses):
        self.mock = False
        self.prompts = []
        self._responses = list(responses)
        self._idx = 0

    def generate(self, image, prompt, top_k=1, max_new_tokens=20):
        self.prompts.append(prompt)
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


class _RecordingLLM:
    def __init__(self, responses):
        self.mock = False
        self.prompts = []
        self._responses = list(responses)
        self._idx = 0

    def complete(self, prompt, max_tokens=200, temperature=0.0):
        self.prompts.append(prompt)
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


class TestG1TextOnlyHandling:
    def test_text_only_open_ended_uses_llm_not_vlm(self):
        vlm = _RecordingVLM([[("garbage", 1.0)]])
        llm = _RecordingLLM(['["2", "1", "0"]'])
        sample = Sample(
            id="math_0",
            dataset="math",
            image=None,
            question="How many vertical asymptotes does y = 2/(x^2+x-6) have?",
            answers=["2"],
        )

        init_state = initialize_deliberation(
            sample=sample,
            vlm_client=vlm,
            llm_client=llm,
            K=3,
        )
        assert len(vlm.prompts) == 0  # VLM must NOT be called for text-only open-ended
        assert len(llm.prompts) == 1
        assert [c.text for c in init_state.candidates] == ["2", "1", "0"]

    def test_dispatcher_marks_text_only_and_avoids_observed_visual(self):
        llm = _RecordingLLM(['{"claim": "x^2+x-6 factors into (x+3)(x-2)", "confidence": 0.9}'])
        dispatcher = ReasoningStepDispatcher(vlm_client=_RecordingVLM([]), llm_client=llm)
        sample = Sample(id="math_1", dataset="math", image=None, question="Solve", answers=["2"])

        ev = dispatcher.dispatch(
            ReasoningAction(OperationType.INVOKE, target="Sem", target_idx=3),
            sample,
            ["2", "1"],
            ReasoningGraph(),
            round_num=1,
        )
        assert ev.fact_type == "inferred_commonsense"
        assert ev.observed_visual_facts == []
        assert "factors" in ev.claim


class TestG2GroundingAndFsup:
    def test_f_issue_conditions_on_history_and_evidence(self):
        llm = _RecordingLLM(["First distinct issue?", "Second distinct issue?"])
        ev = Evidence(action="Invoke", agent_role="Vis", claim="Observed motorcycle tires")
        act = ReasoningAction(OperationType.INVOKE, target="Sem", target_idx=3)

        iss1 = f_issue("What sport is this?", ["racing", "cycling"], llm_client=llm)
        iss2 = f_issue(
            "What sport is this?",
            ["racing", "cycling"],
            llm_client=llm,
            issue_history=[iss1],
            evidence=ev,
            action=act,
        )
        assert iss1 != iss2
        assert iss1 in llm.prompts[1]
        assert "Observed motorcycle tires" in llm.prompts[1]

        # Deterministic mode also avoids exact duplicates
        det1 = f_issue("Q?", ["a", "b"])
        det2 = f_issue("Q?", ["a", "b"], issue_history=[det1], action=act)
        assert det1 != det2

    def test_f_ground_queries_real_vlm_for_location(self):
        vlm = _RecordingVLM([[("top left", 0.9)]])
        ev = Evidence(claim="A red helmet", visual_entities=["helmet"], confidence=0.85)
        img = Image.new("RGB", (64, 64), color="red")

        region = f_ground(img, ev, vlm_client=vlm)
        assert len(vlm.prompts) == 1
        assert region.metadata.get("grounding_source") == "vlm"
        assert region.box_2d == [0.05, 0.05, 0.5, 0.5]

    def test_f_sup_extracts_last_score_cleanly(self):
        llm = _RecordingLLM(["Scale 0.0 to 1.0 -> 0.92"])
        ev = Evidence(claim="motorcycling")
        score = f_sup(
            ev,
            None,
            "motorcycling",
            client=llm,
            question="What sport can you use this for?",
        )
        assert score == pytest.approx(0.92, abs=1e-4)
        assert "What sport can you use this for?" in llm.prompts[0]

    def test_relation_estimator_handles_latex_braces_single_quotes_and_bare_tags(self):
        n1 = GoTNode(node_id="n1", candidate="2", evidence="Since {2} is a root")
        n2 = GoTNode(node_id="n2", candidate="2", evidence="Asymptotes at x=2")

        llm_latex = _RecordingLLM(['For {2} and {x^2}: {"relation": "SUP", "confidence": 0.9}'])
        res1 = RelationEstimator(llm_client=llm_latex).estimate_relation(n1, n2)
        assert res1.relation == "SUP"
        assert res1.confidence == pytest.approx(0.9)

        llm_single = _RecordingLLM(["{'relation': 'REF', 'confidence': 0.85}"])
        res2 = RelationEstimator(llm_client=llm_single).estimate_relation(n1, n2)
        assert res2.relation == "REF"

        llm_bare = _RecordingLLM(["The relation is CON with confidence: 0.8"])
        res3 = RelationEstimator(llm_client=llm_bare).estimate_relation(n1, n2)
        assert res3.relation == "CON"
        assert res3.signed_weight == -1.0


class TestG3PairComparisonCap:
    def test_amgot_env_uses_select_comparison_pairs_cap(self):
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)
        env = AMGoTEnv(vlm_client=vlm, llm_client=llm, embedder=embedder, max_rounds=4)

        calls = []
        orig_select = env.estimator.select_comparison_pairs

        def spy_select(new_node, existing_nodes):
            pairs = orig_select(new_node, existing_nodes)
            calls.append((new_node.node_id, len(existing_nodes), len(pairs)))
            return pairs

        env.estimator.max_comparison_pairs = 2
        env.estimator.select_comparison_pairs = spy_select

        sample = Sample(
            id="cap_test",
            dataset="scienceqa",
            image=Image.new("RGB", (32, 32), color="red"),
            question="Color?",
            choices=["red", "blue"],
            answers=["red"],
        )
        env.reset(sample=sample)
        # Seed 4 existing nodes before step
        for i in range(4):
            env.graph.add_node(GoTNode(node_id=f"seed_{i}", candidate="red" if i % 2 == 0 else "blue", evidence=f"e{i}"))

        env.step(0)
        assert len(calls) > 0
        assert all(num_pairs <= 2 for _, _, num_pairs in calls)


class TestG4StateDim483AndRewardEngine:
    def test_amgot_env_483_dim_and_reward_engine_text_masking(self):
        vlm = VLMClient(mock=True)
        llm = LLMClient(mock=True)
        embedder = get_embedder(mock=True)
        env = AMGoTEnv(
            vlm_client=vlm,
            llm_client=llm,
            embedder=embedder,
            state_dim=483,
            max_rounds=3,
        )
        sample = Sample(
            id="math_env",
            dataset="math",
            image=None,
            question="Solve 2x=4",
            choices=["2", "4"],
            answers=["2"],
        )
        s0, info0 = env.reset(sample=sample)
        assert s0.shape == (483,)

        s1, r1, term1, _, info1 = env.step(5)  # Invoke(Log)
        assert s1.shape == (483,)
        rc = info1["reward_components"]
        assert "potential_shaping" in rc
        assert "graph_reliability_gain" in rc
        assert "action_cost" in rc
        # Text-only sample must have visual faithfulness reward masked to 0.0
        assert rc["faithfulness_improvement"] == 0.0


class TestG5Blip2PromptsAndLatexJsonParser:
    def test_blip2_collapses_multiline_instructions_without_truncation(self):
        vlm = VLMClient(model_name_or_choice="blip2_3b", device="cpu", mock=False)
        vlm._initialized = True

        captured_texts = []

        class _FakeTensor:
            def __init__(self):
                self.dtype = None

            def to(self, dev):
                return self

            def half(self):
                return self

        class _FakeProc:
            def __call__(self, images=None, text=None, **kwargs):
                captured_texts.append(text)
                return {"input_ids": _FakeTensor()}

            def batch_decode(self, seqs, skip_special_tokens=True):
                return ["yes"]

        class _FakeOut:
            sequences = [[1]]
            sequences_scores = None

        class _FakeModel:
            device = "cpu"

            def generate(self, **kwargs):
                return _FakeOut()

        vlm.processor = _FakeProc()
        vlm.model = _FakeModel()

        judge = CrossModalVisualJudge(vlm_client=vlm)
        node = GoTNode(node_id="n1", candidate="cat", evidence="a cat on a sofa")
        res = judge.judge_node(node, image=Image.new("RGB", (16, 16)), question="What animal?")

        assert len(captured_texts) == 2
        assert "yes or no" in captured_texts[0].lower()
        assert "yes or no" in captured_texts[1].lower()
        assert res.V_u > 0.5

    def test_extract_json_handles_latex_backslashes(self):
        raw = """{
  "claim": "The graph of \\( y = \\frac{2}{x^2 + x - 6} \\) has two vertical asymptotes.",
  "fact_type": "inferred_commonsense",
  "observed_visual_facts": [],
  "inferred_commonsense_facts": [
    "The denominator \\( x^2 + x - 6 \\) factors into \\( (x + 3)(x - 2) \\)."
  ],
  "visual_entities": [],
  "confidence": 0.95
}"""
        parsed = extract_json_or_fallback(raw, agent_name="A_log")
        assert parsed["claim"] != "{"
        assert "two vertical asymptotes" in parsed["claim"]
        assert parsed["confidence"] == pytest.approx(0.95)


class TestRoleConditionedVLMPromptsAndFullContext:
    def test_visual_agents_send_distinct_role_conditioned_vlm_prompts_and_log_metadata(self):
        img = Image.new("RGB", (32, 32), color="blue")
        question = "How many blue cars are left of the bus?"
        vlm_prompts = []

        class _RoleVLM(_RecordingVLM):
            model_family = "blip2"
            model_path = "Salesforce/blip2-flan-t5-xl"

        vlm = _RoleVLM([[("two blue cars", 0.9)]])
        evidences = []
        for cls in (VisualAgent, SpatialAgent, CountingAgent, SemanticAgent):
            ag = cls(vlm_client=vlm, llm_client=_RecordingLLM([]))
            ev = ag.act(image=img, question=question, candidates=["1", "2"], round_num=1)
            evidences.append(ev)
            vlm_prompts.append(vlm.prompts[-1])

        # All 4 visual roles must send distinct role-conditioned prompts (never identical Question: ... Answer:)
        assert len(set(vlm_prompts)) == 4
        assert all(question in p for p in vlm_prompts)
        assert "colors" in vlm_prompts[0].lower()
        assert "spatial" in vlm_prompts[1].lower()
        assert "count" in vlm_prompts[2].lower()
        assert "categories" in vlm_prompts[3].lower()

        # Metadata compliance (Stage C)
        for ev in evidences:
            assert ev.metadata["model_id"] == "Salesforce/blip2-flan-t5-xl"
            assert ev.metadata["prompt_version"]
            assert "token_budget" in ev.metadata
            assert ev.metadata["prompt_mode"] == "vlm_role_focused"

        # Instruction-capable VLM receives full JSON-schema prompt
        class _QwenVLM(_RecordingVLM):
            model_family = "qwen2_vl"
            model_path = "Qwen/Qwen2-VL-2B-Instruct"

        qvlm = _QwenVLM([['{"claim": "2 blue cars", "confidence": 0.9}']])
        ev_q = CountingAgent(vlm_client=qvlm, llm_client=_RecordingLLM([])).act(
            image=img, question=question, candidates=["1", "2"], round_num=1
        )
        assert "ROLE: Counting" in qvlm.prompts[0]
        assert ev_q.metadata["prompt_mode"] == "vlm_full_json"

    def test_dispatcher_passes_full_ct_context_to_invoke_and_operators(self):
        from amgot_vqa.core.types import KnowledgeTuple

        vlm = _RecordingVLM([[("red bicycle near curb", 0.85)]])
        llm = _RecordingLLM(['{"claim": "Bicycles require helmets", "confidence": 0.9}'])
        dispatcher = ReasoningStepDispatcher(vlm_client=vlm, llm_client=llm)

        sample = Sample(
            id="ctx_sample",
            dataset="okvqa",
            image=Image.new("RGB", (32, 32), color="red"),
            question="What safety gear is needed?",
            answers=["helmet"],
        )
        graph = ReasoningGraph()
        graph.add_node(
            GoTNode(
                node_id="n_0",
                candidate="helmet",
                evidence="A person is riding a red bicycle",
                local_support=0.88,
                reliability=0.88,
            )
        )
        mvkb = MVKB()
        mvkb.add(
            KnowledgeTuple(
                round=1,
                action="Invoke",
                agent_role="Vis",
                issue="Identify the vehicle",
                grounded_evidence={"claim": "red bicycle observed"},
                candidate="helmet",
                local_support=0.88,
            )
        )
        fmem = FailureMemory()
        fmem.maybe_record(action="Invoke", issue="repeat vehicle issue", novelty_distance=0.95, chi=0, failures=[])

        dispatcher.dispatch(
            ReasoningAction(OperationType.INVOKE, target="Com", target_idx=4),
            sample=sample,
            candidates=["helmet", "gloves"],
            graph=graph,
            round_num=2,
            beliefs=[0.75, 0.25],
            mvkb=mvkb,
            failure_memory=fmem,
        )
        llm_prompt = llm.prompts[-1]
        assert "helmet (0.75)" in llm_prompt
        assert "red bicycle observed" in llm_prompt
        assert "n_0(helmet" in llm_prompt
        assert "redundant(Invoke)" in llm_prompt

        # Visual invoke also receives compact C_t context hints
        dispatcher.dispatch(
            ReasoningAction(OperationType.INVOKE, target="Spa", target_idx=1),
            sample=sample,
            candidates=["helmet", "gloves"],
            graph=graph,
            round_num=2,
            beliefs=[0.75, 0.25],
            mvkb=mvkb,
            failure_memory=fmem,
        )
        assert "Prior clues:" in vlm.prompts[-1]
        assert "Avoid:" in vlm.prompts[-1]


class TestAuditBugFixesPhase6And7:
    def test_hierarchical_policy_gradients_flow_through_op_and_target_heads(self):
        import torch
        from amgot_vqa.controller.policy import HierarchicalActorCritic

        torch.manual_seed(0)
        policy = HierarchicalActorCritic(state_dim=483)
        states = torch.randn(4, 483)
        masks = torch.ones(4, 47, dtype=torch.bool)
        actions = torch.tensor([0, 7, 17, 46], dtype=torch.long)

        values, log_probs, entropy = policy.evaluate_actions(states, actions, masks=masks)
        loss = -(log_probs.mean()) + 0.5 * (values ** 2).mean() - 0.01 * entropy
        loss.backward()

        for param_name in (
            "op_head.weight",
            "op_embeddings.weight",
            "target_embeddings.weight",
            "W_s.weight",
            "W_z.weight",
            "W_e.weight",
            "v_score.weight",
        ):
            param = dict(policy.named_parameters())[param_name]
            assert param.grad is not None, f"Missing grad for {param_name}"
            assert torch.abs(param.grad).sum().item() > 0.0, f"Zero grad for {param_name}"

    def test_text_only_multiple_choice_uses_llm_not_vlm(self):
        vlm = _RecordingVLM([[("Brain", 0.9)]])
        llm = _RecordingLLM(['{"0": 0.1, "1": 0.9, "2": 0.05}'])
        sample = Sample(
            id="sqa_text",
            dataset="scienceqa",
            image=None,
            question="Which organ pumps blood?",
            choices=["Brain", "Heart", "Lungs"],
            answers=["Heart"],
        )
        init_state = initialize_deliberation(sample=sample, vlm_client=vlm, llm_client=llm, tau=0.3)
        assert len(vlm.prompts) == 0
        assert len(llm.prompts) == 1
        assert [c.text for c in init_state.candidates] == ["Brain", "Heart", "Lungs"]
        assert init_state.p0[1] > init_state.p0[0]

    def test_stage_j_batches_vlm_answer_consistency_and_uses_llm_on_text_only(self):
        from amgot_vqa.verifier.faithfulness import FaithfulnessEvaluator

        vlm = _RecordingVLM([[("red apple", 0.9)]])
        judge = CrossModalVisualJudge(vlm_client=vlm)
        evaluator = FaithfulnessEvaluator(visual_judge=judge)

        img = Image.new("RGB", (32, 32), color="red")
        cands = ["red apple", "green apple", "banana", "pear", "orange"]
        evaluator.verify_round(graph=ReasoningGraph(), candidates=cands, image=img, question="What fruit?")
        assert len(vlm.prompts) == 1  # Batched once for all 5 candidates

        llm = _RecordingLLM(['{"0": 0.9, "1": 0.1}'])
        text_judge = CrossModalVisualJudge(llm_client=llm)
        text_eval = FaithfulnessEvaluator(visual_judge=text_judge)
        g = ReasoningGraph()
        g.add_node(GoTNode(node_id="n0", candidate="2", evidence="factors give x=2", local_support=0.9))
        res_t = text_eval.verify_round(graph=g, candidates=["2", "4"], image=None, question="Solve?")
        assert len(llm.prompts) == 1
        assert res_t.candidate_faithfulness["2"] != res_t.candidate_faithfulness["4"]

    def test_state_encoder_483_encodes_visual_stats_and_got_failure_semantics(self):
        from amgot_vqa.controller.progress import ProgressState
        from amgot_vqa.controller.state_encoder import StateEncoder

        embedder = get_embedder(mock=True)
        enc = StateEncoder(embedder=embedder, fixed_dim=483)
        img_red = Image.new("RGB", (32, 32), color=(255, 0, 0))
        img_blue = Image.new("RGB", (32, 32), color=(0, 0, 255))

        s_red, _ = enc.encode(
            sample=Sample(id="r", dataset="okvqa", image=img_red, question="Color?", answers=["red"]),
            current_beliefs=[0.5, 0.5],
            progress=ProgressState(),
            graph=ReasoningGraph(),
        )
        s_blue, _ = enc.encode(
            sample=Sample(id="b", dataset="okvqa", image=img_blue, question="Color?", answers=["blue"]),
            current_beliefs=[0.5, 0.5],
            progress=ProgressState(),
            graph=ReasoningGraph(),
        )
        assert not pytest.approx(s_red[:256].tolist(), abs=1e-5) == s_blue[:256].tolist()

        g = ReasoningGraph()
        g.add_node(GoTNode(node_id="n0", candidate="red", evidence="bright red surface", reliability=0.9))
        fmem = FailureMemory()
        fmem.maybe_record(action="Invoke", issue="repeated color check", novelty_distance=0.9, chi=0, failures=[])
        s_rich, _ = enc.encode(
            sample=Sample(id="r", dataset="okvqa", image=img_red, question="Color?", answers=["red"]),
            current_beliefs=[0.8, 0.2],
            progress=ProgressState(),
            graph=g,
            failure_memory=fmem,
        )
        # GoT slice is [264:392] (node semantics fill > index 10); Failure slice is [400:464]
        assert sum(abs(v) for v in s_rich[280:392]) > 0.0
        assert sum(abs(v) for v in s_rich[408:464]) > 0.0

    def test_reward_redundancy_for_expand_and_env_provenance_node_faithfulness(self):
        from amgot_vqa.controller.reward import RewardEngine

        engine = RewardEngine(lambda_d=0.02)
        sample = Sample(
            id="s",
            dataset="okvqa",
            image=Image.new("RGB", (16, 16), color="red"),
            question="What color is this object in the scene?",
            answers=["red"],
        )
        _, rb = engine.compute_step_reward(
            beliefs_curr=[0.5, 0.5],
            beliefs_prev=[0.5, 0.5],
            candidates=["a", "b"],
            sample=sample,
            faithfulness_curr={"a": 0.5, "b": 0.5},
            chi=0,
            action=ReasoningAction(OperationType.EXPAND, target="node_0", target_idx=0, discrete_index=6),
        )
        assert rb.redundancy_penalty == pytest.approx(-0.02)

        env = AMGoTEnv(vlm_client=VLMClient(mock=True), llm_client=LLMClient(mock=True), embedder=get_embedder(mock=True), max_rounds=3)
        env.reset(sample=sample)
        env.step(0)  # Invoke(Vis) -> adds n_0 and runs Verify
        _, _, _, _, info_stop = env.step(env.action_space_size - 1)  # Stop
        prov = info_stop["provenance_explanation"]
        assert "n_0" in prov["node_faithfulness"]

    def test_train_controller_cli_with_dataset_and_config(self, tmp_path, monkeypatch):
        from amgot_vqa.controller.train_controller import main as ppo_main

        monkeypatch.setenv("AMGOT_OFFLINE_SYNTHETIC", "1")
        out_dir = tmp_path / "ppo_out"
        ppo_main(
            [
                "--config",
                "configs/ppo.yaml",
                "--dataset",
                "scienceqa",
                "--max-samples",
                "2",
                "--episodes",
                "2",
                "--out-dir",
                str(out_dir),
                "--device",
                "cpu",
            ]
        )
        assert (out_dir / "checkpoint_final.pt").exists()
        assert (out_dir / "training_curves.json").exists()
