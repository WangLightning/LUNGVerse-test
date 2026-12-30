# -*- coding: utf-8 -*-
"""Compute scIB metrics for the embeddings listed in config.yaml.

Reads cell labels from the cohort AnnData and one Embeddings_<file_id>.npy per model.
Writes results/tables/metrics_<cohort>.csv with the eight metrics used in the paper.
Does not compute a UMAP and does not write cell coordinates.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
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


def load_obs_and_embeddings(root: Path, cohort: dict, models: list[dict]):
    """Build a lightweight AnnData with obs and embeddings only."""
    backed = ad.read_h5ad(resolve(root, cohort["adata"]), backed="r")
    obs = backed.obs.copy()
    backed.file.close()
    data = ad.AnnData(X=sparse.csr_matrix((len(obs), 1), dtype=np.float32), obs=obs)
    loaded = []
    embeddings_dir = resolve(root, cohort["embeddings_dir"])
    for item in models:
        model_id = item["id"]
        path = embeddings_dir / f"Embeddings_{item.get('file_id', model_id)}.npy"
        if not path.is_file():
            print(f"skip {model_id}: missing {path}")
            continue
        embedding = np.load(path)
        if embedding.shape[0] != data.n_obs:
            raise ValueError(f"{path} has {embedding.shape[0]} rows, obs has {data.n_obs}")
        data.obsm[model_id] = embedding
        loaded.append(model_id)
    if "pca" in data.obsm and "X_pca" not in data.obsm:
        data.obsm["X_pca"] = data.obsm["pca"].copy()
    if "X_pca" not in data.obsm:
        raise FileNotFoundError("Embeddings_pca.npy is required as the unintegrated reference")
    return data, loaded


def compute_cohort(cfg: dict, root: Path, name: str, cohort: dict) -> pd.DataFrame:
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

    data, loaded = load_obs_and_embeddings(root, cohort, cfg["models"])
    print(f"{name}: {data.n_obs} cells, embeddings {loaded}")
    benchmark = Benchmarker(
        data,
        batch_key=cohort["batch_key"],
        label_key=cohort["celltype_key"],
        embedding_obsm_keys=loaded,
        pre_integrated_embedding_obsm_key="X_pca",
        n_jobs=4,
        bio_conservation_metrics=BioConservation(
            isolated_labels=False,
            nmi_ari_cluster_labels_leiden=True,
            nmi_ari_cluster_labels_kmeans=False,
            silhouette_label=True,
            clisi_knn=True,
        ),
        batch_correction_metrics=BatchCorrection(
            bras=True,
            ilisi_knn=True,
            kbet_per_label=True,
            graph_connectivity=True,
            pcr_comparison=False,
        ),
    )
    benchmark.benchmark()
    table = benchmark.get_results(min_max_scale=False)
    table = table.drop(index="Metric Type", errors="ignore")
    missing = [column for column in cfg["metrics"] if column not in table.columns]
    if missing:
        raise KeyError(f"scIB result is missing columns {missing}; got {list(table.columns)}")
    out = table.loc[[model_id for model_id in loaded if model_id in table.index], cfg["metrics"]]
    out.index.name = "model"
    destination = HERE / "results" / "tables" / f"metrics_{name}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destination)
    print(f"wrote {destination}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute scIB metrics from config.yaml")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    parser.add_argument("--cohort", choices=["healthy", "disease", "both"], default="both")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    names = ["healthy", "disease"] if args.cohort == "both" else [args.cohort]
    for name in names:
        compute_cohort(cfg, root, name, cfg["cohorts"][name])


if __name__ == "__main__":
    main()
