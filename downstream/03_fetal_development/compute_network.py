# -*- coding: utf-8 -*-
"""Donor-equalized gene cosine from a gene-embedding store.

Opens a GeneEmbeddingStore from the local lungverse package, sums token vectors
within each donor, and calls donor_mean. The donor-averaged cosine is written
under root, not under results/. embed_genes is the function that creates the
store; this script only reads one.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from donor_network import donor_mean, to_W

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def root_of(cfg: dict, override: Path | None) -> Path:
    """Require an absolute --root. config does not store a filesystem path."""
    del cfg
    if override is None:
        raise ValueError("--root is required")
    root = Path(override)
    if not root.is_absolute():
        raise ValueError(f"root must be absolute, got {root}")
    return root


def require_lungverse() -> None:
    import lungverse
    from lungverse import GeneEmbeddingStore  # noqa: F401

    parts = tuple(int(piece) for piece in lungverse.__version__.split(".")[:3])
    if parts < (0, 2, 0):
        raise RuntimeError(
            "The installed lungverse package is older than this repository. "
            "Reinstall it from the LUNGVerse directory with: pip install -e ."
        )


def donor_cosine(store, assignment: pd.DataFrame, min_tokens: int, min_donors: int) -> pd.DataFrame:
    """Average within-donor gene cosines. assignment has donor and cell_row."""
    missing = {"donor", "cell_row"} - set(assignment.columns)
    if missing:
        raise KeyError(f"assignment is missing {sorted(missing)}")
    donors = assignment["donor"].astype(str).to_numpy()
    rows = assignment["cell_row"].to_numpy(dtype=np.int64)
    names = pd.unique(donors)
    code = {name: index for index, name in enumerate(names)}
    wanted = {int(row): code[donor] for row, donor in zip(rows.tolist(), donors.tolist())}
    max_gene = 0
    for cell_rows, indptr, gene_ids, _positions, _values in store.iter_shards():
        for local, cell in enumerate(cell_rows.tolist()):
            if int(cell) not in wanted or len(gene_ids) == 0:
                continue
            start, stop = int(indptr[local]), int(indptr[local + 1])
            if stop > start:
                max_gene = max(max_gene, int(gene_ids[start:stop].max()))
    n_genes = max_gene + 1
    dim = int(store.manifest["hidden_size"])
    sum_s = np.zeros((len(names), n_genes, dim), dtype=np.float64)
    n_s = np.zeros((len(names), n_genes), dtype=np.float64)
    for cell_rows, indptr, gene_ids, _positions, values in store.iter_shards():
        for local, cell in enumerate(cell_rows.tolist()):
            donor_index = wanted.get(int(cell))
            if donor_index is None:
                continue
            start, stop = int(indptr[local]), int(indptr[local + 1])
            genes = gene_ids[start:stop].astype(np.int64)
            vectors = values[start:stop].astype(np.float64)
            np.add.at(sum_s[donor_index], genes, vectors)
            np.add.at(n_s[donor_index], genes, 1)
    _mean, valid, _fallback = donor_mean(sum_s, n_s, min_tokens=min_tokens)
    sum_cos = np.zeros((n_genes, n_genes), dtype=np.float64)
    support = np.zeros((n_genes, n_genes), dtype=np.float64)
    for donor_index in range(len(names)):
        counts = n_s[donor_index]
        keep = counts >= min_tokens
        if keep.sum() < 2:
            continue
        vectors = sum_s[donor_index, keep] / counts[keep, None]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = np.nan
        scaled = vectors / norms
        cosine = scaled @ scaled.T
        idx = np.flatnonzero(keep)
        sum_cos[np.ix_(idx, idx)] += np.nan_to_num(cosine)
        support[np.ix_(idx, idx)] += np.isfinite(cosine)
    weights, _asymmetry = to_W(sum_cos, support, min_donors=min_donors)
    weights[~valid, :] = np.nan
    weights[:, ~valid] = np.nan
    return pd.DataFrame(weights)


def main() -> None:
    parser = argparse.ArgumentParser(description="Donor-averaged gene cosine from a gene-embedding store")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root.")
    parser.add_argument("--store", type=Path, required=True, help="Gene-embedding asset directory")
    parser.add_argument("--assignment", type=Path, required=True, help="CSV under root with donor and cell_row")
    args = parser.parse_args()
    require_lungverse()
    from lungverse import GeneEmbeddingStore

    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    assignment = pd.read_csv(resolve(root, str(args.assignment)))
    store = GeneEmbeddingStore.open(args.store, verify="none")
    frame = donor_cosine(
        store,
        assignment,
        int(cfg["network"]["min_tokens"]),
        int(cfg["network"]["min_donors"]),
    )
    destination = resolve(root, cfg["network"]["cosine_out"])
    if destination.resolve().is_relative_to(HERE):
        raise ValueError("the cosine matrix is written under root, not next to the scripts")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination)
    print(f"wrote {destination} {frame.shape}")


if __name__ == "__main__":
    main()
