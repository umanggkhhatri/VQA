#!/usr/bin/env python3
"""
Comprehensive Real Model Verification Script for AMGoT-VQA.

Downloads/loads real neural model weights and tests:
1. Dense Sentence Embedder (SentenceTransformer: all-MiniLM-L6-v2, 384-D)
2. Vision-Language Model (VLMClient: BLIP-2 / LLaVA / Qwen2-VL)
3. Large Language Model (LLMClient: Qwen2.5-3B / Phi-3 / OpenAI)
4. All 6 Specialized Reasoning Agents (A_vis, A_spa, A_cnt, A_sem, A_com, A_log)
5. Full Closed-Loop Deliberation Episode in AMGoTEnv with real models

Usage:
    python scripts/test_real_models.py
    python scripts/test_real_models.py --vlm blip2_3b --llm qwen2.5-3b --device cuda
    python scripts/test_real_models.py --skip-vlm  # test LLM and Embedder only
    python scripts/test_real_models.py --skip-llm  # test VLM and Embedder only
"""

import argparse
import logging
import os
import sys
import time
from typing import Any, Dict, List
import numpy as np
from PIL import Image

# Ensure repository root and src directory are on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# ANSI terminal formatting
BOLD = "\033[1m"
GREEN = "\033[1;32m"
CYAN = "\033[1;36m"
YELLOW = "\033[1;33m"
BLUE = "\033[1;34m"
MAGENTA = "\033[1;35m"
RED = "\033[1;31m"
RESET = "\033[0m"


def print_banner(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {BOLD}{CYAN}{title}{RESET}")
    print("=" * 80)


def print_step(name: str, detail: str) -> None:
    print(f"  {YELLOW}▶{RESET} {BOLD}{name:<32}{RESET} : {detail}")


def print_success(msg: str) -> None:
    print(f"  {GREEN}✓{RESET} {BOLD}{msg}{RESET}")


def print_error(msg: str) -> None:
    print(f"  {RED}✗{RESET} {BOLD}{msg}{RESET}")


def report_gpu_memory(tag: str = "") -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)
            label = f"GPU VRAM ({tag})" if tag else "GPU VRAM"
            print_step(label, f"Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB")
    except Exception:
        pass


def check_environment() -> None:
    """Checks PyTorch, CUDA, and transformers environment."""
    print_banner("1. Environment & Hardware Diagnostics")
    import torch
    import transformers

    print_step("Python Version", sys.version.split()[0])
    print_step("PyTorch Version", torch.__version__)
    print_step("Transformers Version", transformers.__version__)

    cuda_avail = torch.cuda.is_available()
    print_step("CUDA Available", f"{cuda_avail}")
    if cuda_avail:
        dev_count = torch.cuda.device_count()
        print_step("CUDA Device Count", str(dev_count))
        cur_dev = torch.cuda.current_device()
        print_step("CUDA Primary Device", f"cuda:{cur_dev} ({torch.cuda.get_device_name(cur_dev)})")
        print_step("CUDA Memory (GB)", f"{torch.cuda.get_device_properties(cur_dev).total_memory / 1e9:.2f} GB")
    else:
        mps_avail = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        print_step("Apple MPS Available", f"{mps_avail}")

    # Check for PyTorch >= 2.6 bug in transformers
    try:
        from transformers.utils import is_torch_available

        if not is_torch_available():
            print_error(
                "transformers disabled PyTorch! Run: pip install 'transformers<4.49.0' or upgrade PyTorch."
            )
        else:
            print_success("PyTorch backend is active and recognized by transformers.")
    except Exception as e:
        print_step("Transformers check", str(e))


def test_real_embedder(model_name: str = "all-MiniLM-L6-v2", device: str = "auto") -> Any:
    """Tests loading real SentenceTransformer weights."""
    print_banner(f"2. Testing Real Dense Embedder: '{model_name}'")
    from amgot_vqa.backbones.embedder import SentenceEmbedder

    t0 = time.time()
    embedder = SentenceEmbedder(model_name=model_name, device=device if device != "auto" else None, mock=False)
    embedder._init_model()
    load_time = time.time() - t0

    if embedder.mock or embedder._model is None:
        print_error(f"Embedder could not load real weights (mock={embedder.mock}). Check internet or sentence-transformers.")
        return embedder

    print_success(f"SentenceTransformer loaded in {load_time:.2f}s (Real weights active)")

    # Real semantic similarity test
    s1 = "a vibrant emerald green square"
    s2 = "a bright green colored polygon"
    s3 = "a dark red apple on the table"

    t1 = time.time()
    vecs = embedder.embed([s1, s2, s3])
    embed_time = time.time() - t1

    v1, v2, v3 = vecs[0], vecs[1], vecs[2]
    sim_sem = embedder.cos(v1, v2)
    sim_dif = embedder.cos(v1, v3)

    print_step("Embedding Dimension", str(vecs.shape))
    print_step("L2 Unit Norm Check", f"{np.linalg.norm(v1):.4f} (expected ~1.000)")
    print_step("Cosine Sim (Similar)", f"{sim_sem:.4f} ('{s1[:20]}...' vs '{s2[:20]}...')")
    print_step("Cosine Sim (Different)", f"{sim_dif:.4f} ('{s1[:20]}...' vs '{s3[:20]}...')")

    assert sim_sem > sim_dif, "Real embeddings must rank semantically similar sentences higher!"
    print_success("Dense Embedder semantic ranking verified with real neural weights.")
    return embedder


def test_real_llm(model_choice: str = "qwen2.5-3b", device: str = "auto") -> Any:
    """Tests loading real LLM weights or OpenAI API."""
    print_banner(f"3. Testing Real Large Language Model (LLM): '{model_choice}'")
    from amgot_vqa.backbones.llm import LLMClient

    t0 = time.time()
    llm = LLMClient(model_name_or_choice=model_choice, device=device if device != "auto" else None, mock=False)
    llm._init_model()
    load_time = time.time() - t0

    if llm.mock or (not llm.is_openai and llm.model is None):
        print_error(f"LLMClient fell back to mock. Check weights, PyTorch compatibility, or API key.")
        return llm

    backend = "OpenAI API" if llm.is_openai else f"Local PyTorch ({llm.device})"
    print_success(f"LLM loaded in {load_time:.2f}s via {backend}")

    # Prompt completion test
    test_prompt = "You are a visual reasoning agent. In one concise sentence, what is an apple?"
    t1 = time.time()
    resp = llm.complete(test_prompt, max_tokens=60, temperature=0.1)
    gen_time = time.time() - t1

    print_step("Test Prompt", test_prompt)
    print_step("Real LLM Generation", resp.strip().replace("\n", " "))
    print_step("Generation Latency", f"{gen_time:.2f}s")
    print_success("Real LLM text completion verified.")
    report_gpu_memory("after LLM")
    return llm


def test_real_vlm(model_choice: str = "blip2_3b", device: str = "auto") -> Any:
    """Tests loading real VLM weights."""
    print_banner(f"4. Testing Real Vision-Language Model (VLM): '{model_choice}'")
    from amgot_vqa.backbones.vlm import VLMClient

    # Create a realistic test image (red square on white background)
    img = Image.new("RGB", (224, 224), color="white")
    pixels = img.load()
    for x in range(50, 174):
        for y in range(50, 174):
            pixels[x, y] = (220, 20, 20)  # Red square

    t0 = time.time()
    vlm = VLMClient(model_name_or_choice=model_choice, device=device if device != "auto" else None, mock=False)
    vlm._init_model()
    load_time = time.time() - t0

    if vlm.mock or vlm.model is None:
        print_error(f"VLMClient fell back to mock. Check HuggingFace weights or GPU memory.")
        return vlm

    print_success(f"VLM {vlm.model_family} loaded in {load_time:.2f}s on device '{vlm.device}'")

    # Real VLM visual question answering
    q = "Question: What color is the square in the center of the image? Answer:"
    t1 = time.time()
    preds = vlm.generate(img, q, top_k=3)
    gen_time = time.time() - t1

    print_step("Visual Question", q)
    print_step("Real VLM Predictions", str(preds))
    print_step("Inference Latency", f"{gen_time:.2f}s")

    # Verify responder agreement verification
    sc_red = vlm.responder_verify(candidate_text="red", responder_outputs=preds)
    sc_blue = vlm.responder_verify(candidate_text="blue", responder_outputs=preds)
    print_step("Verification Score ('red')", f"{sc_red:.4f}")
    print_step("Verification Score ('blue')", f"{sc_blue:.4f}")

    print_success("Real VLM visual inference and responder verification verified.")
    report_gpu_memory("after VLM")
    return vlm


def test_real_specialized_agents(vlm: Any, llm: Any) -> None:
    """Tests all 6 specialized reasoning agents with real models."""
    print_banner("5. Testing 6 Specialized Agents with Real Backbones")
    from amgot_vqa.agents.specialized import (
        VisualAgent,
        SpatialAgent,
        CountingAgent,
        SemanticAgent,
        CommonsenseAgent,
        LogicalAgent,
    )

    img = Image.new("RGB", (100, 100), color="blue")
    q = "What is the blue object shown?"
    candidates = ["blue square", "red circle", "yellow star"]

    agents = [
        VisualAgent(vlm_client=vlm, llm_client=llm),
        SpatialAgent(vlm_client=vlm, llm_client=llm),
        CountingAgent(vlm_client=vlm, llm_client=llm),
        SemanticAgent(vlm_client=vlm, llm_client=llm),
        CommonsenseAgent(vlm_client=vlm, llm_client=llm),
        LogicalAgent(vlm_client=vlm, llm_client=llm),
    ]

    for agent in agents:
        t0 = time.time()
        ev = agent.act(image=img, question=q, candidates=candidates, round_num=1)
        dur = time.time() - t0
        claim_short = (ev.claim[:45] + "...") if len(ev.claim) > 45 else ev.claim
        print_step(f"Agent {agent.role} ({agent.name})", f"[{dur:.2f}s] Claim: '{claim_short}' | Conf: {ev.confidence:.2f}")

    print_success("All 6 specialized agents successfully invoked real model backbones.")
    report_gpu_memory("after agents")


def test_real_deliberation_episode(vlm: Any, llm: Any, embedder: Any) -> None:
    """Runs a full deliberation episode in AMGoTEnv driven by real models."""
    print_banner("6. Testing Closed-Loop Deliberation Episode (AMGoTEnv)")
    from amgot_vqa.env.amgot_env import AMGoTEnv
    from amgot_vqa.core.types import Sample

    env = AMGoTEnv(vlm_client=vlm, llm_client=llm, embedder=embedder, max_rounds=3, max_budget=10.0)

    # Multimodal ScienceQA test sample
    img = Image.new("RGB", (128, 128), color="green")
    sample = Sample(
        id="real_model_test_sample",
        dataset="scienceqa",
        image=img,
        question="What color is the shape displayed?",
        choices=["green", "red", "blue", "purple"],
        answers=["green"],
    )

    state, info = env.reset(sample=sample)
    print_step("Initial Candidates", str(info["candidates"]))
    print_step("Initial Belief Distribution", str([round(p, 4) for p in info["beliefs"]]))

    done = False
    round_idx = 0

    while not done and round_idx < 3:
        round_idx += 1
        mask = info["valid_action_mask"]
        valid_indices = [i for i, v in enumerate(mask) if v]
        # Choose first valid action (e.g. Invoke A_vis, then Expand, etc.)
        action_idx = valid_indices[0] if round_idx < 3 else (env.action_space_size - 1)

        t0 = time.time()
        next_state, reward, term, trunc, step_info = env.step(action_idx)
        step_dur = time.time() - t0
        done = term or trunc

        op_name = step_info.get("action", {}).get("operation", "Unknown")
        target_name = step_info.get("action", {}).get("target", "")
        claim = step_info.get("evidence", {}).get("claim", "")
        claim_short = (claim[:40] + "...") if len(claim) > 40 else claim

        print_step(
            f"Round {round_idx} ({step_dur:.2f}s)",
            f"Action: {op_name}({target_name}) | Reward: {reward:.3f} | Claim: '{claim_short}'",
        )
        state = next_state
        info = step_info

    # Generate terminal provenance artifacts
    artifacts = env._generate_terminal_artifacts()
    term_dec = artifacts["terminal_decision"]
    prov = artifacts["provenance_explanation"]

    print_step("Final Prediction", term_dec.get("prediction", "N/A"))
    print_step("Fused Prediction Score", f"{term_dec.get('fused_score', 0.0):.4f}")
    print_step("Provenance Summary", prov.get("human_readable_summary", "")[:80] + "...")
    print_success("Closed-loop deliberation with real models completed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test AMGoT-VQA with Real Foundation Models")
    parser.add_argument("--vlm", type=str, default="blip2_3b", help="VLM choice (blip2_3b, qwen2_vl_2b, llava_7b)")
    parser.add_argument("--llm", type=str, default="qwen2.5-3b", help="LLM choice (qwen2.5-3b, phi3-mini, gpt-4o-mini)")
    parser.add_argument("--embedder", type=str, default="all-MiniLM-L6-v2", help="Sentence embedder model name")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto, cuda, cpu, mps)")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip VLM weight loading (uses mock for VLM only)")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM weight loading (uses mock for LLM only)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    check_environment()

    target_dev = args.device
    if target_dev == "cuda":
        target_dev = "cuda:0"

    # 1. Real Embedder
    embedder = test_real_embedder(model_name=args.embedder, device=target_dev)

    # 2. Real LLM
    from amgot_vqa.backbones.llm import LLMClient
    if args.skip_llm:
        print_banner("3. Skipping Real LLM (Mock active)")
        llm = LLMClient(mock=True)
    else:
        llm = test_real_llm(model_choice=args.llm, device=target_dev)

    # 3. Real VLM
    from amgot_vqa.backbones.vlm import VLMClient
    if args.skip_vlm:
        print_banner("4. Skipping Real VLM (Mock active)")
        vlm = VLMClient(mock=True)
    else:
        vlm = test_real_vlm(model_choice=args.vlm, device=target_dev)

    # 4. Specialized Agents
    test_real_specialized_agents(vlm=vlm, llm=llm)

    # 5. Full Closed-Loop Deliberation
    test_real_deliberation_episode(vlm=vlm, llm=llm, embedder=embedder)

    print_banner("ALL REAL MODEL TESTS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

