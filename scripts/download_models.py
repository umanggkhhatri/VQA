#!/usr/bin/env python3
"""
Pre-download all required model weights to a local HF cache directory.
Run this on your laptop (which has internet access), then upload the
cache directory to PARAM-Rudra scratch storage.

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --cache-dir /tmp/hf_model_cache
    python scripts/download_models.py --skip-llm      # only embedder + VLM
    python scripts/download_models.py --skip-vlm      # only embedder + LLM
    python scripts/download_models.py --skip-embedder # only LLM + VLM
"""

import argparse
import os
import sys
import logging

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_models")

# ─── Model IDs ────────────────────────────────────────────────────────────────
EMBEDDER_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL       = "Qwen/Qwen2.5-3B-Instruct"
VLM_MODEL       = "Salesforce/blip2-flan-t5-xl"


def set_cache(cache_dir: str):
    # Disable hf_xet to prevent transient CAS reconstruction / middleware failures
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir
    os.environ["TRANSFORMERS_CACHE"] = cache_dir
    logger.info(f"HF cache set to: {cache_dir} (HF_HUB_DISABLE_XET=1)")


def download_embedder(cache_dir: str):
    logger.info(f"Downloading SentenceTransformer: {EMBEDDER_MODEL} ...")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDER_MODEL, cache_folder=cache_dir)
        test = model.encode(["hello world"], normalize_embeddings=True)
        assert test.shape == (1, 384), f"Unexpected embedding shape: {test.shape}"
        logger.info(f"✓ Embedder downloaded and verified — shape: {test.shape}")
    except Exception as e:
        logger.error(f"✗ Embedder download failed: {e}")
        raise


def download_llm(cache_dir: str):
    logger.info(f"Downloading LLM tokenizer + weights: {LLM_MODEL} ...")
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True, cache_dir=cache_dir)
        logger.info(f"  Tokenizer downloaded (vocab size: {tok.vocab_size})")
        import torch
        model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            cache_dir=cache_dir,
        )
        logger.info(f"  ✓ LLM weights downloaded — {sum(p.numel() for p in model.parameters())/1e9:.2f}B params")
        del model
    except Exception as e:
        logger.error(f"✗ LLM download failed: {e}")
        raise


def download_vlm(cache_dir: str):
    logger.info(f"Downloading VLM processor + weights: {VLM_MODEL} ...")
    try:
        from transformers import Blip2Processor, Blip2ForConditionalGeneration
        import torch
        proc = Blip2Processor.from_pretrained(VLM_MODEL, cache_dir=cache_dir)
        logger.info(f"  Processor downloaded")
        model = Blip2ForConditionalGeneration.from_pretrained(
            VLM_MODEL,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            cache_dir=cache_dir,
        )
        logger.info(f"  ✓ VLM weights downloaded — {sum(p.numel() for p in model.parameters())/1e9:.2f}B params")
        del model
    except Exception as e:
        logger.error(f"✗ VLM download failed: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Download model weights for PARAM-Rudra offline use")
    parser.add_argument("--cache-dir",      default=os.path.expanduser("~/hf_model_cache"), help="Local directory to store downloaded weights")
    parser.add_argument("--skip-llm",       action="store_true", help="Skip LLM (Qwen2.5-3B)")
    parser.add_argument("--skip-vlm",       action="store_true", help="Skip VLM (BLIP-2)")
    parser.add_argument("--skip-embedder",  action="store_true", help="Skip SentenceTransformer")
    args = parser.parse_args()

    cache_dir = os.path.abspath(args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    set_cache(cache_dir)

    logger.info("=" * 60)
    logger.info("AMGoT-VQA — Offline Model Pre-Downloader")
    logger.info(f"Saving to: {cache_dir}")
    logger.info("=" * 60)

    if not args.skip_embedder:
        download_embedder(cache_dir)
    else:
        logger.info("Skipping embedder download.")

    if not args.skip_llm:
        download_llm(cache_dir)
    else:
        logger.info("Skipping LLM download.")

    if not args.skip_vlm:
        download_vlm(cache_dir)
    else:
        logger.info("Skipping VLM download.")

    logger.info("=" * 60)
    logger.info("✓ All downloads complete!")
    logger.info(f"Upload cache to PARAM-Rudra with:")
    logger.info(f"  rsync -avz --progress {cache_dir}/ paramrudra:/scratch/shivangk_iitp/hf_cache/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
