"""Pytest configuration for AMGoT-VQA unit and integration suites."""

import os

# Keep unit/integration dataset loader tests fast & deterministic offline
# without triggering multi-hundred-MB HuggingFace dataset downloads.
# Note: does not affect SentenceEmbedder / VLM / LLM in test_real_models.py.
os.environ.setdefault("AMGOT_OFFLINE_SYNTHETIC", "1")
