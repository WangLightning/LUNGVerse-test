# -*- coding: utf-8 -*-
"""Similarity-weighted kNN annotation and balanced hierarchical F1.

For each query cell, the score of a Cell Ontology term is the sum of cosine
similarities of the k nearest reference cells that carry that term. The
prediction is the term with the highest score. Hierarchical F1 is then averaged
over cell-type-balanced subsamples.

CellTypist and Azimuth are external tools. Their published scores are already
in the summary table and are not recomputed here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import yaml

from knn import topk_cosine, vote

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


def balanced_indices(truth: np.ndarray, cap: int, min_class_size: int, seed: int) -> np.ndarray:
    """Cap each cell type. Drop types smaller than min_class_size."""
    rng = np.random.default_rng(seed)
    parts = []
    for label in pd.unique(truth):
        chosen = np.flatnonzero(truth == label)
        if len(chosen) < min_class_size:
            continue
        if len(chosen) > cap:
            chosen = rng.choice(chosen, size=cap, replace=False)
        parts.append(chosen)
    if not parts:
        raise ValueError("no cell type passed min_class_size")
    return np.sort(np.concatenate(parts))


def load_labels(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    if "label" not in frame.columns:
        raise KeyError(f"{path} needs a label column")
    return frame["label"].astype(str)


def embedding_path(folder: Path, name: str) -> Path:
    return folder / f"Embeddings_{name}.npy"


def score_method(cfg: dict, root: Path, dataset: str, method: dict) -> float:
    from lib.hierarchical_eval.evaluator import evaluate_cell_types

    spec = cfg["annotation"]
    reference = spec["references"][method["reference"]]
    query_dir = resolve(root, spec["queries"]) / dataset
    reference_dir = resolve(root, reference["embeddings"])
    query = np.load(embedding_path(query_dir, method["embedding"]))
    reference_emb = np.load(embedding_path(reference_dir, method["embedding"]))
    truth = load_labels(query_dir / "labels.csv").to_numpy()
    reference_labels = load_labels(resolve(root, reference["labels"])).to_numpy()
    if len(truth) != query.shape[0]:
        raise ValueError(f"{dataset} labels and embeddings have different lengths")
    if len(reference_labels) != reference_emb.shape[0]:
        raise ValueError(f"{method['reference']} labels and embeddings have different lengths")

    indices, similarities = topk_cosine(reference_emb, query, int(spec["k"]))
    predicted = vote(indices, similarities, reference_labels)[0]
    scores = []
    for repeat in range(int(spec["n_repeats"])):
        chosen = balanced_indices(
            truth,
            int(spec["cap"]),
            int(spec["min_class_size"]),
            int(spec["seed"]) + repeat,
        )
        metrics = evaluate_cell_types(
            predicted[chosen],
            truth[chosen],
            resolve(root, spec["owl"]),
        )
        scores.append(float(metrics["hierarchical_f"]["h_f1"]))
    return float(np.mean(scores))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute balanced hierarchical F1")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    rows = []
    for dataset in cfg["annotation"]["datasets"]:
        for method in cfg["annotation"]["methods"]:
            score = score_method(cfg, root, dataset, method)
            rows.append({"method": method["label"], "dataset": dataset, "h_f1": score})
            print(dataset, method["label"], f"{score:.3f}", flush=True)
    frame = pd.DataFrame(rows)
    wide = frame.pivot(index="method", columns="dataset", values="h_f1")
    wide = wide[cfg["annotation"]["datasets"]]
    wide["Mean"] = wide.mean(axis=1)
    wide = wide.sort_values("Mean", ascending=False)
    wide.index.name = "Method"
    destination = HERE / "results" / "tables" / "metrics_annotation.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(destination)
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
