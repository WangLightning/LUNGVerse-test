# -*- coding: utf-8 -*-
"""Donor-equalized gene vectors and clustered association slopes.

donor_mean uses sample_min_tokens=5. to_W uses pair_min_donors=3.
Both defaults come from the donor-network configuration. The functions are
pure NumPy and do not read files.
"""
from __future__ import annotations

import numpy as np


def donor_mean(sum_s, n_s, min_tokens: int = 5):
    """Mean vector per gene. Samples with fewer than min_tokens tokens are dropped."""
    _n_sample, _n_genes, dim = sum_s.shape
    means = np.full(sum_s.shape, np.nan, dtype=np.float64)
    enough = n_s >= min_tokens
    np.divide(sum_s, n_s[:, :, None], out=means, where=enough[:, :, None])
    with np.errstate(all="ignore"):
        mean = np.nanmean(means, axis=0)
    any_token = n_s.sum(axis=0) > 0
    missing = ~np.isfinite(mean).all(axis=1) & any_token
    if missing.any():
        src = sum_s[:, missing, :]
        cnt = n_s[:, missing]
        broad = np.full((sum_s.shape[0], int(missing.sum()), dim), np.nan, dtype=np.float64)
        np.divide(src, cnt[:, :, None], out=broad, where=(cnt >= 1)[:, :, None])
        with np.errstate(all="ignore"):
            mean[missing] = np.nanmean(broad, axis=0)
    finite = np.isfinite(mean).all(axis=1)
    norms = np.linalg.norm(mean, axis=1)
    valid = finite & (norms > 0) & any_token
    return mean, valid, missing & valid


def to_W(sum_cos, n_support, min_donors: int = 3):
    """Average donor-level cosines. Pairs seen in fewer than min_donors donors are missing."""
    weights = np.full(sum_cos.shape, np.nan, dtype=np.float32)
    mask = n_support >= int(min_donors)
    np.divide(sum_cos, n_support, out=weights, where=mask)
    np.fill_diagonal(weights, np.nan)
    both = np.isfinite(weights) & np.isfinite(weights.T)
    asymmetry = float(np.max(np.abs(weights[both] - weights.T[both]))) if both.any() else 0.0
    if asymmetry > 1e-5:
        weights = ((weights + weights.T) / 2).astype(np.float32)
        np.fill_diagonal(weights, np.nan)
    return weights, asymmetry


def demean(values, groups):
    sums = np.bincount(groups, weights=values)
    counts = np.bincount(groups)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return values - means[groups]


def ols_cluster(y, x, groups):
    """No-intercept OLS. The standard error is clustered by groups. Returns the first coefficient."""
    import scipy.stats

    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if len(y) <= x.shape[1] or len(np.unique(groups)) < 2:
        return np.nan, np.nan, np.nan
    xtx = x.T @ x
    try:
        beta = np.linalg.solve(xtx, x.T @ y)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan
    if not np.isfinite(beta).all():
        return np.nan, np.nan, np.nan
    resid = y - x @ beta
    k = x.shape[1]
    meat = np.zeros((k, k), dtype=np.float64)
    uniq = np.unique(groups)
    for group in uniq:
        mask = groups == group
        score = x[mask].T @ resid[mask]
        meat += np.outer(score, score)
    n_groups = len(uniq)
    try:
        bread = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return float(beta[0]), np.nan, np.nan
    cov = (n_groups / (n_groups - 1.0)) * (bread @ meat @ bread)
    se = float(np.sqrt(cov[0, 0])) if cov[0, 0] > 0 else np.nan
    coef = float(beta[0])
    if not np.isfinite(se) or se == 0:
        return coef, se, np.nan
    p_value = float(2 * scipy.stats.t.sf(abs(coef / se), n_groups - 1))
    return coef, se, p_value


def pooled_beta(sxy, sxx, mask):
    num = np.where(mask, sxy, 0.0).sum(axis=0)
    den = np.where(mask, sxx, 0.0).sum(axis=0)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
