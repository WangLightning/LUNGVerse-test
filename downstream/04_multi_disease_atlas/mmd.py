# -*- coding: utf-8 -*-
"""Unbiased Gaussian-kernel MMD for cells grouped into sample units.

Vectors are L2-normalized first. The kernel is exp(-||x-y||^2 / (2 sigma^2)).
sigma is the median Euclidean distance over random pairs
(estimate_sigma, n_pairs=100000, rng seed 0). Pair sums use blocks of 4096.
"""
from __future__ import annotations

import numpy as np


def symmetrize(distance: np.ndarray) -> np.ndarray:
    distance = np.asarray(distance, dtype=np.float64)
    distance = 0.5 * (distance + distance.T)
    np.fill_diagonal(distance, 0.0)
    return distance


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.maximum(norm, 1e-8, out=norm)
    matrix = matrix / norm
    return np.ascontiguousarray(matrix)


def estimate_sigma(matrix: np.ndarray, n_pairs: int = 100_000, rng: np.random.Generator | None = None) -> float:
    """Median Euclidean distance between random pairs of L2-normalized rows."""
    if rng is None:
        rng = np.random.default_rng(0)
    n = matrix.shape[0]
    if n < 2:
        return 1.0
    draws = min(int(n_pairs), n * (n - 1) // 2)
    left = rng.integers(0, n, size=draws)
    right = rng.integers(0, n, size=draws)
    same = left == right
    if same.any():
        right = np.where(same, (right + 1) % n, right)
    squared = np.maximum(0.0, 2.0 - 2.0 * np.sum(matrix[left] * matrix[right], axis=1))
    distance = np.sqrt(squared)
    distance = distance[distance > 1e-8]
    if distance.size == 0:
        return 1.0
    return float(np.median(distance))


def subsample_indices(unit_ids: np.ndarray, n_min: int, n_max: int, rng: np.random.Generator):
    """Keep between n_min and n_max rows for each unit."""
    chosen = []
    counts = {}
    for unit in np.unique(unit_ids):
        rows = np.flatnonzero(unit_ids == unit)
        if rows.size < n_min:
            continue
        if rows.size > n_max:
            rows = rng.choice(rows, size=n_max, replace=False)
        chosen.append(np.sort(rows))
        counts[int(unit)] = int(rows.size)
    if not chosen:
        return None, {}
    return np.concatenate(chosen), counts


def _accum_groups(kernel: np.ndarray, rows: np.ndarray, cols: np.ndarray, acc: np.ndarray) -> None:
    row_ids, row_inv = np.unique(rows, return_inverse=True)
    col_ids, col_inv = np.unique(cols, return_inverse=True)
    row_w = np.zeros((rows.shape[0], row_ids.shape[0]), dtype=np.float32)
    col_w = np.zeros((cols.shape[0], col_ids.shape[0]), dtype=np.float32)
    row_w[np.arange(rows.shape[0]), row_inv] = 1.0
    col_w[np.arange(cols.shape[0]), col_inv] = 1.0
    local = row_w.T @ kernel @ col_w
    acc[np.ix_(row_ids, col_ids)] += local


def mmd_unbiased(matrix: np.ndarray, unit_index: np.ndarray, sigma: float, block: int = 4096) -> np.ndarray:
    """Unbiased squared MMD. Shape is (n_units, n_units). Diagonal is 0."""
    n = matrix.shape[0]
    n_units = int(unit_index.max()) + 1
    order = np.argsort(unit_index, kind="mergesort")
    matrix = np.ascontiguousarray(matrix[order])
    unit_index = np.ascontiguousarray(unit_index[order], dtype=np.int64)
    acc = np.zeros((n_units, n_units), dtype=np.float64)
    denom = 2.0 * float(sigma) * float(sigma)
    for start in range(0, n, block):
        stop = min(start + block, n)
        block_x = matrix[start:stop]
        block_units = unit_index[start:stop]
        for other in range(0, n, block):
            other_stop = min(other + block, n)
            gram = block_x @ matrix[other:other_stop].T
            squared = np.maximum(0.0, 2.0 - 2.0 * gram)
            kernel = np.exp(-squared / denom).astype(np.float32, copy=False)
            _accum_groups(kernel, block_units, unit_index[other:other_stop], acc)
    counts = np.bincount(unit_index, minlength=n_units).astype(np.float64)
    pair_n = counts[:, None] * counts[None, :]
    mean_k = acc / np.maximum(pair_n, 1.0)
    within = (np.diag(acc) - counts) / np.maximum(counts * (counts - 1.0), 1.0)
    mmd = within[:, None] + within[None, :] - 2.0 * mean_k
    np.maximum(mmd, 0.0, out=mmd)
    np.fill_diagonal(mmd, 0.0)
    return symmetrize(mmd)
