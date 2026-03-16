"""
SceneSense — Embedding Utilities
Pure-numpy helpers used by the CLIP module.
"""

from __future__ import annotations

import math
import numpy as np
from typing import List


def normalise(x: np.ndarray) -> np.ndarray:
    """
    L2-normalise along the last axis.
    Works for both 1-D vectors (512,) and 2-D matrices (N, 512).
    """
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1e-9, norm)
    return x / norm


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D normalised vectors."""
    return float(np.dot(a, b))


def top_k(scores: List[float], labels: List[str], k: int = 3):
    """
    Return the top-k (label, score) pairs sorted by score descending.
    """
    ranked = sorted(zip(labels, scores), key=lambda x: x[1], reverse=True)
    return ranked[:k]


def softmax_pair(pos: float, neg: float) -> float:
    """
    Compute softmax probability for the positive score against one negative.
    Returns a float in [0, 1].
    """
    e_pos = math.exp(pos)
    e_neg = math.exp(neg)
    return e_pos / (e_pos + e_neg)


def cosine_matrix(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """
    Compute a (Q, K) cosine similarity matrix.
    Both inputs should already be L2-normalised.
    """
    return queries @ keys.T


def average_embeddings(embeddings: List[np.ndarray]) -> np.ndarray:
    """Average a list of embedding vectors, then re-normalise."""
    stacked = np.stack(embeddings, axis=0)
    return normalise(stacked.mean(axis=0))


def text_similarity(a: str, b: str) -> float:
    """
    Very lightweight lexical similarity (Jaccard on word sets).
    Used as a fallback when CLIP is not available.
    """
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)
