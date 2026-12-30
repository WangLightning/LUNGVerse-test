# -*- coding: utf-8 -*-
"""Neighbors, UMAP, diffusion pseudotime, and Leiden for the fetal atlas.

UMAP coordinates are written under the atlas umap directory from the config.
Pseudotime and Leiden labels are written under root, next to the epithelial
embedding. None of these files are copied into results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import yaml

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


def sample_positions(root: Path, atlas: dict) -> np.ndarray | None:
    path = resolve(root, atlas["sample_positions"])
    if not path.is_file():
        return None
    return np.load(path)


def compute_umap(root: Path, cfg: dict, force: bool) -> None:
    """UMAP each model on the configured sample, or on every cell if no sample file exists."""
    atlas = cfg["atlas"]
    positions = sample_positions(root, atlas)
    out_dir = resolve(root, atlas["umap_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir = resolve(root, atlas["embeddings_dir"])
    for item in cfg["models"]:
        model_id = item["id"]
        stem = item.get("file_id", model_id)
        destination = out_dir / f"Umap_{stem}.npy"
        if destination.is_file() and not force:
            print(f"skip {model_id}: {destination} exists")
            continue
        embedding_path = embeddings_dir / f"Embeddings_{stem}.npy"
        if not embedding_path.is_file():
            print(f"skip {model_id}: missing {embedding_path}")
            continue
        embedding = np.load(embedding_path, mmap_mode="r")
        rows = embedding if positions is None else np.ascontiguousarray(embedding[positions])
        data = ad.AnnData(obs=pd.DataFrame(index=np.arange(len(rows))))
        data.obsm["X_emb"] = np.asarray(rows, dtype=np.float32)
        sc.pp.neighbors(
            data,
            use_rep="X_emb",
            n_neighbors=int(atlas["n_neighbors"]),
            metric=atlas["metric"],
            random_state=int(atlas["random_state"]),
        )
        sc.tl.umap(data, min_dist=float(atlas["min_dist"]), random_state=int(atlas["random_state"]))
        np.save(destination, np.asarray(data.obsm["X_umap"], dtype=np.float64))
        print(f"wrote {destination}")


def compute_trajectory(root: Path, cfg: dict) -> None:
    """Diffusion pseudotime and Leiden on the epithelial embedding."""
    epi = cfg["epithelium"]
    path = resolve(root, epi["embedding"])
    if not path.is_file():
        raise FileNotFoundError(path)
    root_path = resolve(root, epi["root_index"])
    if not root_path.is_file():
        raise FileNotFoundError(f"missing pseudotime root index: {root_path}")
    root_index = int(root_path.read_text(encoding="utf-8").strip())
    embedding = np.load(path)
    data = ad.AnnData(obs=pd.DataFrame(index=np.arange(len(embedding))))
    data.obsm["X_emb"] = np.asarray(embedding, dtype=np.float32)
    sc.pp.neighbors(
        data,
        use_rep="X_emb",
        n_neighbors=int(epi["n_neighbors"]),
        metric=cfg["atlas"]["metric"],
        random_state=int(cfg["atlas"]["random_state"]),
    )
    sc.tl.umap(data, min_dist=float(cfg["atlas"]["min_dist"]), random_state=int(cfg["atlas"]["random_state"]))
    sc.tl.diffmap(data)
    data.uns["iroot"] = root_index
    sc.tl.dpt(data)
    sc.tl.leiden(
        data,
        resolution=float(epi["leiden_resolution"]),
        random_state=int(cfg["atlas"]["random_state"]),
        key_added="state",
    )
    out_dir = path.parent
    np.save(out_dir / "Umap_epithelial.npy", np.asarray(data.obsm["X_umap"], dtype=np.float64))
    np.save(out_dir / "dpt.npy", np.asarray(data.obs["dpt_pseudotime"], dtype=np.float64))
    data.obs[["state"]].to_csv(out_dir / "leiden_states.csv")
    print(f"wrote epithelial UMAP, pseudotime, and Leiden labels under {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute fetal UMAP coordinates and epithelial pseudotime")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    parser.add_argument("--part", choices=["umap", "trajectory", "both"], default="both")
    parser.add_argument("--force", action="store_true", help="Overwrite existing UMAP files under root")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    if args.part in {"umap", "both"}:
        compute_umap(root, cfg, args.force)
    if args.part in {"trajectory", "both"}:
        compute_trajectory(root, cfg)


if __name__ == "__main__":
    main()
