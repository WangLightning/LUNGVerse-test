# -*- coding: utf-8 -*-
"""Compute UMAP coordinates for each embedding listed in config.yaml.

Writes Umap_<file_id>.npy under the cohort umap_dir from the config.
Those files are cell coordinates and are not copied into results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import yaml
from scipy import sparse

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


def compute_one(root: Path, cohort: dict, item: dict, force: bool) -> None:
    model_id = item["id"]
    stem = item.get("file_id", model_id)
    embeddings_dir = resolve(root, cohort["embeddings_dir"])
    umap_dir = resolve(root, cohort["umap_dir"])
    source = embeddings_dir / f"Embeddings_{stem}.npy"
    destination = umap_dir / f"Umap_{stem}.npy"
    if destination.is_file() and not force:
        print(f"keep {destination}")
        return
    if not source.is_file():
        raise FileNotFoundError(source)
    embedding = np.load(source)
    data = ad.AnnData(X=sparse.csr_matrix((embedding.shape[0], 1), dtype=np.float32))
    data.obsm["X"] = embedding
    sc.pp.neighbors(data, use_rep="X")
    sc.tl.umap(data, random_state=0)
    umap_dir.mkdir(parents=True, exist_ok=True)
    np.save(destination, np.asarray(data.obsm["X_umap"]))
    print(f"wrote {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute UMAP coordinates from config.yaml")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    parser.add_argument("--cohort", choices=["healthy", "disease", "both"], default="both")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    names = ["healthy", "disease"] if args.cohort == "both" else [args.cohort]
    for name in names:
        cohort = cfg["cohorts"][name]
        for item in cfg["models"]:
            compute_one(root, cohort, item, args.force)


if __name__ == "__main__":
    main()
