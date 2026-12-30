# -*- coding: utf-8 -*-
"""Fate bias from absorption probabilities.

The probabilities are produced by CellRank and are not estimated here.
For each cell:

    b = P(NE) + P(secretory) + P(ciliated) - P(distal)

Positive values are airway-biased.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FATES = ("distal", "secretory", "ciliated", "NE")


def terminal_cells(obs: pd.DataFrame, cluster: str, frac: float) -> pd.Index:
    """Cells in one terminal cluster at or above the upper quantile of dpt_pct."""
    sub = obs[obs["cluster"].astype(str) == str(cluster)]
    if sub.empty:
        raise ValueError(f"terminal cluster {cluster} has no cells")
    threshold = sub["dpt_pct"].quantile(1 - frac)
    picked = sub.index[sub["dpt_pct"] >= threshold]
    if len(picked) == 0:
        raise ValueError(f"terminal cluster {cluster} selected no cells")
    return picked


def fate_table(probabilities: pd.DataFrame) -> pd.DataFrame:
    """Row-normalize four fate probabilities and add the bias score."""
    table = probabilities.clip(lower=0)
    table = table.div(table.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    missing = [name for name in FATES if name not in table.columns]
    if missing:
        raise KeyError(f"probability table is missing {missing}")
    table = table.loc[:, list(FATES)].copy()
    table["P_airway"] = table[[name for name in FATES if name != "distal"]].sum(axis=1)
    table["P_distal"] = table["distal"]
    table["bias"] = table["P_airway"] - table["P_distal"]
    arr = np.clip(table.loc[:, list(FATES)].to_numpy(), 1e-12, None)
    table["fate_entropy"] = -(arr * np.log(arr)).sum(axis=1) / np.log(len(FATES))
    table["max_p"] = table.loc[:, list(FATES)].max(axis=1).to_numpy()
    table["committed_0.5"] = table["max_p"] > 0.5
    table["committed_0.6"] = table["max_p"] > 0.6
    table["committed_0.7"] = table["max_p"] > 0.7
    return table
