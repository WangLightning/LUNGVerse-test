# -*- coding: utf-8 -*-
"""Rank fusion of compartment distances, disease trees, and separation.

fuse_matrices defaults match the published run: norm="rank", weight="uniform",
s_min=0. Equation 8 is separation: between-group distance minus half the sum
of the two within-group distances, after same-donor pairs are removed.
disease_group_distance is a different summary (mean of fine-disease distances
between broad groups) and is kept separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from mmd import symmetrize


def to_linkage_distance(distance: np.ndarray) -> np.ndarray:
    distance = symmetrize(distance)
    lowest = float(distance.min())
    if lowest < 0:
        distance = distance - lowest
        np.fill_diagonal(distance, 0.0)
    return distance


def normalize_offdiag(distance: np.ndarray, method: str) -> np.ndarray:
    distance = symmetrize(distance)
    n = distance.shape[0]
    out = np.zeros((n, n), dtype=np.float64)
    if n < 2:
        return out
    upper = np.triu_indices(n, 1)
    values = distance[upper]
    if method == "none":
        scaled = values
    elif method == "rank":
        scaled = rankdata(values, method="average") / values.size
    elif method == "robust_z":
        center = float(np.median(values))
        mad = float(np.median(np.abs(values - center)))
        scale = mad if mad > 1e-12 else 1.0
        scaled = (values - center) / scale
    else:
        raise ValueError(method)
    out[upper] = scaled
    out[(upper[1], upper[0])] = scaled
    return out


def fuse_matrices(
    matrices: list[dict],
    unit_order: list[str],
    norm: str = "rank",
    weight: str = "uniform",
    s_min: int = 0,
    n_min: int = 1,
) -> dict:
    """Average distances over compartments shared by both units."""
    index = {unit: i for i, unit in enumerate(unit_order)}
    n = len(unit_order)
    acc = np.zeros((n, n), dtype=np.float64)
    wacc = np.zeros((n, n), dtype=np.float64)
    support = np.zeros((n, n), dtype=np.int16)
    cover = np.zeros(n, dtype=np.int32)
    used_clusters = 0
    for mat in matrices:
        keep_local = np.asarray(mat["n_cells"]) >= n_min
        if int(keep_local.sum()) < 2:
            continue
        ids = [str(unit) for unit, keep in zip(mat["unit_ids"], keep_local) if keep]
        missing = [unit for unit in ids if unit not in index]
        if missing:
            raise KeyError(f"distance matrix has units outside the table, for example {missing[:3]}")
        loc = np.array([index[unit] for unit in ids], dtype=np.int64)
        distance = normalize_offdiag(np.asarray(mat["D"])[np.ix_(keep_local, keep_local)], norm)
        counts = np.asarray(mat["n_cells"], dtype=np.float64)[keep_local]
        if weight == "uniform":
            weights = np.ones((len(ids), len(ids)), dtype=np.float64)
        elif weight == "sqrt_n":
            weights = np.sqrt(np.minimum(counts[:, None], counts[None, :]))
        else:
            raise ValueError(weight)
        np.fill_diagonal(weights, 0.0)
        acc[np.ix_(loc, loc)] += distance * weights
        wacc[np.ix_(loc, loc)] += weights
        support[np.ix_(loc, loc)] += 1
        cover[loc] += 1
        used_clusters += 1

    present = cover > 0
    fused = np.zeros((n, n), dtype=np.float64)
    ok = wacc > 0
    fused[ok] = acc[ok] / wacc[ok]
    np.fill_diagonal(fused, 0.0)
    np.fill_diagonal(support, 0)

    keep = present.copy()
    excluded = []
    while True:
        active = np.flatnonzero(keep)
        if active.size <= 1:
            break
        shared = support[np.ix_(active, active)]
        eye = np.eye(active.size, dtype=bool)
        low = (shared < s_min) & ~eye
        n_low = low.sum(axis=1)
        if n_low.max() == 0:
            break
        total = shared.sum(axis=1)
        score = n_low * 10_000 - total
        drop_local = int(np.argmax(score))
        drop = int(active[drop_local])
        keep[drop] = False
        excluded.append(
            {
                "unit_id": unit_order[drop],
                "reason": f"remaining pairs with shared clusters < {s_min}",
                "n_low_pairs": int(n_low[drop_local]),
                "support_sum": int(total[drop_local]),
            }
        )

    chosen = np.flatnonzero(keep)
    ids = [unit_order[i] for i in chosen]
    return {
        "D": symmetrize(fused[np.ix_(chosen, chosen)]),
        "S": support[np.ix_(chosen, chosen)].astype(np.int16),
        "unit_ids": np.array(ids, dtype=object),
        "n_neighborhoods": cover[chosen].astype(np.int32),
        "excluded": pd.DataFrame(excluded),
        "n_clusters_used": used_clusters,
    }


def donor_units(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per donor and fine disease."""
    rows = []
    for (donor, disease), sub in meta.groupby(["donor_id_global", "disease_fine"], sort=False):
        datasets = sub["dataset_show"].astype(str)
        rows.append(
            {
                "donor_id_global": str(donor),
                "disease_fine": str(disease),
                "disease_group": str(sub["disease_group"].iloc[0]),
                "dataset_show": str(datasets.mode().iloc[0]),
                "n_samples": int(len(sub)),
                "unit_ids": sub["unit_id"].astype(str).tolist(),
                "label_status": str(sub["label_status"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def _mean_block(distance: np.ndarray, left: np.ndarray, right: np.ndarray, same: bool) -> float:
    if left.size == 0 or right.size == 0:
        return float("nan")
    block = distance[np.ix_(left, right)]
    if same:
        if left.size < 2:
            return float("nan")
        mask = ~np.eye(left.size, dtype=bool)
        if not np.array_equal(left, right):
            mask = np.ones(block.shape, dtype=bool)
        return float(block[mask].mean()) if mask.any() else float("nan")
    return float(block.mean())


def disease_distance_matrix(
    unit_distance: np.ndarray,
    unit_ids: list[str],
    meta: pd.DataFrame,
    diseases: list[str],
    exclude_same_donor: bool = True,
) -> np.ndarray:
    """Mean distance between donor-condition units of two fine diseases."""
    id_index = {unit: i for i, unit in enumerate(unit_ids)}
    units = donor_units(meta)
    units = units[units["disease_fine"].isin(diseases)].reset_index(drop=True)
    groups = []
    for rec in units.itertuples(index=False):
        rows = np.array([id_index[unit] for unit in rec.unit_ids if unit in id_index], dtype=np.int64)
        groups.append(rows)
    m = len(groups)
    between_units = np.full((m, m), np.nan)
    for a in range(m):
        if groups[a].size == 0:
            continue
        for b in range(a, m):
            if groups[b].size == 0:
                continue
            if exclude_same_donor and a != b and units.loc[a, "donor_id_global"] == units.loc[b, "donor_id_global"]:
                continue
            value = _mean_block(unit_distance, groups[a], groups[b], same=(a == b))
            between_units[a, b] = between_units[b, a] = value
    disease_to_units = {disease: [] for disease in diseases}
    for i, disease in enumerate(units["disease_fine"]):
        disease_to_units[disease].append(i)
    n = len(diseases)
    out = np.zeros((n, n), dtype=np.float64)
    for a, left_name in enumerate(diseases):
        left = np.array(disease_to_units[left_name], dtype=np.int64)
        for b, right_name in enumerate(diseases):
            right = np.array(disease_to_units[right_name], dtype=np.int64)
            if a == b:
                if left.size < 2:
                    out[a, b] = np.nan
                    continue
                block = between_units[np.ix_(left, left)]
                values = block[~np.eye(left.size, dtype=bool)]
                values = values[np.isfinite(values)]
                out[a, b] = float(values.mean()) if values.size else np.nan
            else:
                block = between_units[np.ix_(left, right)]
                values = block[np.isfinite(block)]
                out[a, b] = float(values.mean()) if values.size else np.nan
    return out


def finite_diseases(distance: np.ndarray, names: list[str]):
    keep = list(range(len(names)))
    while keep:
        sub = distance[np.ix_(keep, keep)]
        if np.isfinite(sub).all():
            return sub, [names[i] for i in keep]
        bad = np.array([(~np.isfinite(sub[i])).sum() for i in range(len(keep))])
        keep.pop(int(np.argmax(bad)))
    raise RuntimeError("every disease distance is missing")


def linkage_average(distance: np.ndarray):
    distance = to_linkage_distance(distance)
    np.fill_diagonal(distance, 0.0)
    if distance.shape[0] < 2:
        raise RuntimeError("a tree needs at least two leaves")
    return linkage(squareform(distance, checks=False), method="average")


def disease_group_distance(distance: np.ndarray, names: list[str], groups: dict[str, str]):
    """Mean fine-disease distance between broad groups. This is not equation 8."""
    labels: list[str] = []
    for name in names:
        group = str(groups[name])
        if group not in labels:
            labels.append(group)
    index = {group: i for i, group in enumerate(labels)}
    k = len(labels)
    acc = np.zeros((k, k), dtype=np.float64)
    cnt = np.zeros((k, k), dtype=np.float64)
    for a, left in enumerate(names):
        ia = index[str(groups[left])]
        for b in range(a + 1, len(names)):
            ib = index[str(groups[names[b]])]
            if ia == ib:
                continue
            acc[ia, ib] += distance[a, b]
            acc[ib, ia] += distance[a, b]
            cnt[ia, ib] += 1.0
            cnt[ib, ia] += 1.0
    out = np.zeros((k, k), dtype=np.float64)
    observed = cnt > 0
    out[observed] = acc[observed] / cnt[observed]
    if not observed.any():
        raise RuntimeError("no distance remains between disease groups")
    return out, labels


def separation(distance: pd.DataFrame, donor: pd.Series, group: pd.Series, disease: str) -> float:
    """Equation 8. Same-donor pairs are excluded."""
    units = distance.index
    if not distance.index.equals(distance.columns):
        raise ValueError("distance matrix must be square and labeled")
    donor = donor.reindex(units)
    group = group.reindex(units)
    disease_mask = group.eq(disease).to_numpy()
    healthy_mask = group.eq("Healthy").to_numpy()
    values = distance.to_numpy(dtype=float)
    same = donor.to_numpy()[:, None] == donor.to_numpy()[None, :]

    def mean_block(row_mask: np.ndarray, col_mask: np.ndarray, within: bool) -> float:
        keep = row_mask[:, None] & col_mask[None, :] & ~same
        if within:
            keep = np.triu(keep, k=1)
        chosen = values[keep]
        chosen = chosen[np.isfinite(chosen)]
        if chosen.size == 0:
            raise ValueError(f"no valid pairs for {disease}")
        return float(chosen.mean())

    between = mean_block(disease_mask, healthy_mask, within=False)
    within_disease = mean_block(disease_mask, disease_mask, within=True)
    within_healthy = mean_block(healthy_mask, healthy_mask, within=True)
    return between - 0.5 * (within_disease + within_healthy)
