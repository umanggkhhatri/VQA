"""
Sentence Embedder wrapper and cosine similarity utilities for AMGoT-VQA.

Provides normalized (N, 384) sentence embeddings and mathematically verified
cosine similarity operations for novelty admission, memory filtering, and graph nodes.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger("AMGoT-VQA.Embedder")

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


class SentenceEmbedder:
    """
    Sentence embedding client supporting SentenceTransformers with deterministic
    normalized projection fallback for offline or air-gapped environments.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        device: Optional[str] = None,
        mock: bool = False,
    ):
        self.model_name = model_name
        self.device = device
        self.mock = mock
        self._model = None
        self._initialized = False

    def _init_model(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        if self.mock:
            logger.info("SentenceEmbedder initialized in mock/offline mode.")
            return

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            kw = {}
            if self.device:
                kw["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kw)
            logger.info(f"Loaded SentenceTransformer: {self.model_name}")
        except Exception as e:
            logger.info(
                f"SentenceTransformer not loaded ({e}). Using deterministic offline embedder."
            )
            self._model = None

    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Encodes one or more strings into normalized embeddings of shape (N, 384).
        Guaranteed to return float32 array with unit L2 norm for each row.
        """
        if isinstance(texts, str):
            text_list = [texts]
        else:
            text_list = list(texts)

        if len(text_list) == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        self._init_model()

        # 1. Use real SentenceTransformer if available
        if self._model is not None:
            try:
                embeddings = self._model.encode(
                    text_list,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                if isinstance(embeddings, np.ndarray) and embeddings.shape[1] == EMBEDDING_DIM:
                    return embeddings.astype(np.float32)
            except Exception as e:
                logger.warning(f"Error during model.encode ({e}). Falling back to deterministic projection.")

        # 2. Deterministic normalized projection fallback (for offline CI / test environments)
        return _deterministic_fallback_embed(text_list, dim=EMBEDDING_DIM)

    # Method alias for explicit embed caller patterns
    embed = encode

    def embed_multiview(
        self,
        visual_desc: str = "",
        textual_claim: str = "",
        symbolic_rule: str = "",
    ) -> dict[str, np.ndarray]:
        """Embeds all three views conforming to §7 MVKB specification."""
        views = {
            "visual": visual_desc,
            "textual": textual_claim,
            "symbolic": symbolic_rule,
        }
        res: dict[str, np.ndarray] = {}
        for k, v in views.items():
            if v:
                res[k] = self.encode(v)[0]
            else:
                res[k] = np.zeros((EMBEDDING_DIM,), dtype=np.float32)
        return res


def _deterministic_fallback_embed(texts: List[str], dim: int = EMBEDDING_DIM) -> np.ndarray:
    """
    Produces deterministic, non-trivial, unit L2-normalized embeddings of shape (N, dim)
    based on word token hashes and semantic token composition.
    """
    n = len(texts)
    matrix = np.zeros((n, dim), dtype=np.float32)

    for i, t in enumerate(texts):
        norm_t = str(t).strip().lower()
        if not norm_t:
            matrix[i, 0] = 1.0
            continue

        words = [w for w in re.sub(r"[^\w\s]", "", norm_t).split() if len(w) > 1]
        if not words:
            words = norm_t.split()

        vec = np.zeros(dim, dtype=np.float32)
        for w in words:
            w_seed = int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16)
            w_rng = np.random.RandomState(w_seed)
            w_vec = w_rng.randn(dim).astype(np.float32)
            vec += w_vec

        # Small text-level nuance component
        sent_seed = int(hashlib.sha256(norm_t.encode("utf-8")).hexdigest()[:8], 16)
        sent_rng = np.random.RandomState(sent_seed)
        vec += 0.05 * sent_rng.randn(dim).astype(np.float32)

        # L2-normalize
        norm = np.linalg.norm(vec)
        if norm > 1e-12:
            matrix[i] = vec / norm
        else:
            matrix[i, 0] = 1.0

    return matrix


# Global default embedder singleton
_DEFAULT_EMBEDDER: Optional[SentenceEmbedder] = None


def get_embedder(model_name: str = DEFAULT_EMBED_MODEL, mock: bool = False) -> SentenceEmbedder:
    """Returns singleton embedder or initializes new one if parameters differ."""
    global _DEFAULT_EMBEDDER
    if _DEFAULT_EMBEDDER is None or _DEFAULT_EMBEDDER.model_name != model_name:
        _DEFAULT_EMBEDDER = SentenceEmbedder(model_name=model_name, mock=mock)
    return _DEFAULT_EMBEDDER


def embed(
    texts: Union[str, List[str]],
    model_name: str = DEFAULT_EMBED_MODEL,
    mock: bool = False,
) -> np.ndarray:
    """
    Encodes one or more texts into (N, 384) unit-normalized embeddings.
    Accepts a single string or a list of strings.
    """
    embedder = get_embedder(model_name=model_name, mock=mock)
    return embedder.encode(texts)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    """
    Computes mathematically rigorous cosine similarity between two vectors:
        cos(a, b) = (a . b) / (||a|| * ||b||)
    Bounded in [-1.0, 1.0].
    """
    a_flat = np.asarray(a, dtype=np.float32).flatten()
    b_flat = np.asarray(b, dtype=np.float32).flatten()

    if a_flat.shape[0] != b_flat.shape[0]:
        raise ValueError(
            f"Shape mismatch for cosine similarity: {a_flat.shape} vs {b_flat.shape}"
        )

    norm_a = float(np.linalg.norm(a_flat))
    norm_b = float(np.linalg.norm(b_flat))

    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0

    dot = float(np.dot(a_flat, b_flat))
    sim = dot / (norm_a * norm_b)
    return float(np.clip(sim, -1.0, 1.0))


SentenceEmbedder.cos = staticmethod(cos)
