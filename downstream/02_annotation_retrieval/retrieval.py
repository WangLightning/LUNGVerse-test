# -*- coding: utf-8 -*-
"""Retrieve target cells that are repeatedly selected by query cells.

Each query cell votes for its k cosine neighbors. A target cell is kept when
at least min_support query cells select it. Cross-study retrieval uses
min_support=3. The multi-disease epithelial states use min_support=4.
"""
from __future__ import annotations

import numpy as np

from knn import topk_cosine


def support_counts(neighbor_idx: np.ndarray, n_target: int) -> np.ndarray:
    flat = np.asarray(neighbor_idx).reshape(-1)
    flat = flat[flat >= 0]
    return np.bincount(flat, minlength=n_target).astype(np.int32)


def retrieve(query: np.ndarray, target: np.ndarray, k: int = 15, min_support: int = 3, batch_size: int = 2048) -> np.ndarray:
    indices, _similarities = topk_cosine(target, query, k, batch_size=batch_size)
    counts = support_counts(indices, target.shape[0])
    return np.flatnonzero(counts >= int(min_support))
