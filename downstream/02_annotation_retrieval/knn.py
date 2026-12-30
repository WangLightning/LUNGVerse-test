# -*- coding: utf-8 -*-
"""Cosine nearest neighbors and similarity-weighted votes.

The vote weight is (cosine + 1) / 2, clipped at zero. That is the weighting
used to produce the annotation benchmark.
"""
from __future__ import annotations

import numpy as np
import torch


def topk_cosine(reference: np.ndarray, query: np.ndarray, k: int, batch_size: int = 2048, device: str = "cpu"):
    """Return neighbor indices and cosine similarities, both shaped (n_query, k)."""
    reference = np.asarray(reference, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32)
    if reference.ndim != 2 or query.ndim != 2:
        raise ValueError("reference and query embeddings must be 2D")
    if reference.shape[1] != query.shape[1]:
        raise ValueError(f"embedding dimensions differ: reference={reference.shape[1]} query={query.shape[1]}")
    k_use = min(int(k), reference.shape[0])
    if k_use < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    ref = torch.from_numpy(reference).to(device)
    ref = torch.nn.functional.normalize(ref, p=2, dim=1)
    indices = np.empty((query.shape[0], k_use), dtype=np.int64)
    similarities = np.empty((query.shape[0], k_use), dtype=np.float32)
    for start in range(0, query.shape[0], batch_size):
        stop = min(start + batch_size, query.shape[0])
        block = torch.from_numpy(query[start:stop]).to(device)
        block = torch.nn.functional.normalize(block, p=2, dim=1)
        scores = block @ ref.T
        top_scores, top_idx = torch.topk(scores, k=k_use, dim=1, largest=True, sorted=True)
        indices[start:stop] = top_idx.cpu().numpy()
        similarities[start:stop] = top_scores.cpu().numpy()
    return indices, similarities


def vote(indices: np.ndarray, similarities: np.ndarray, labels: np.ndarray, weighting: str = "similarity"):
    """Vote over the k neighbors. Returns labels, confidence, and mean similarity."""
    if weighting not in {"similarity", "uniform"}:
        raise ValueError(f"unknown weighting {weighting!r}")
    labels = np.asarray(labels).astype(str)
    n_query, k = indices.shape
    predicted = np.empty(n_query, dtype=object)
    confidence = np.empty(n_query, dtype=np.float32)
    mean_similarity = similarities.mean(axis=1).astype(np.float32)
    for row in range(n_query):
        neighbor_labels = labels[indices[row]]
        sims = similarities[row]
        if weighting == "uniform":
            weights = np.ones(k, dtype=np.float64)
        else:
            weights = np.clip((sims.astype(np.float64) + 1.0) / 2.0, 0.0, None)
        score: dict[str, float] = {}
        for label, weight in zip(neighbor_labels, weights):
            score[label] = score.get(label, 0.0) + float(weight)
        best = max(score, key=score.get)
        total = sum(score.values())
        predicted[row] = best
        confidence[row] = float(score[best] / total) if total > 0 else 0.0
    return predicted.astype(str), confidence, mean_similarity
