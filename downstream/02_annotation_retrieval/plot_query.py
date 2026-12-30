# -*- coding: utf-8 -*-
"""Draw the triple-positive retrieval figures.

Fig. 3f-g come from the summary tables in results/tables.
Supplementary Fig. S6 reads coordinates and per-cell scores from root.
Those coordinates are not written into results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54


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


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def plot_markers(path: Path, destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path)
    groups = list(dict.fromkeys(frame["group"].astype(str)))
    genes = list(dict.fromkeys(frame["gene"].astype(str)))
    lookup = {(str(row.group), str(row.gene)): row for row in frame.itertuples(index=False)}
    fig, ax = plt.subplots(figsize=(8.8 * CM, 6.4 * CM))
    norm = Normalize(vmin=0, vmax=1)
    for row_index, group in enumerate(groups):
        for col_index, gene in enumerate(genes):
            item = lookup[(group, gene)]
            color = mpl.cm.Reds(float(norm(float(item.scaled))))
            ax.scatter(col_index, len(groups) - 1 - row_index, s=12 + 70 * float(item.frac), c=[color], linewidths=0)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=45, ha="right")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(list(reversed(groups)))
    ax.set_xlim(-0.6, len(genes) - 0.4)
    ax.set_ylim(-0.6, len(groups) - 0.4)
    save(fig, destination, dpi)


def plot_composition(path: Path, destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path).sort_values(["study", "order"])
    studies = list(dict.fromkeys(frame["study"].astype(str)))
    labels = list(dict.fromkeys(frame["label"].astype(str)))
    colors = dict(zip(labels, [mpl.cm.tab20(i) for i in range(len(labels))]))
    fig, ax = plt.subplots(figsize=(8.2 * CM, 4.8 * CM))
    for index, study in enumerate(studies):
        left = 0.0
        part = frame.loc[frame["study"].eq(study)]
        for row in part.itertuples(index=False):
            width = float(row.pct)
            ax.barh(index, width, left=left, color=colors[str(row.label)], height=0.62)
            left += width
    ax.set_yticks(range(len(studies)))
    ax.set_yticklabels(studies)
    ax.set_xlabel("Retrieved cells (%)")
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=colors[label], markersize=5)
        for label in labels
    ]
    ax.legend(handles, labels, frameon=False, fontsize=5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, destination, dpi)


def plot_counts(path: Path, destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path)
    methods = list(dict.fromkeys(frame["method"].astype(str)))
    datasets = list(dict.fromkeys(frame["dataset"].astype(str)))
    labels = {row.dataset: row.dataset_label for row in frame.itertuples(index=False)}
    fig, ax = plt.subplots(figsize=(12.5 * CM, 4.6 * CM))
    x = np.arange(len(methods))
    width = 0.38
    palette = ["#4C78A8", "#F58518"]
    for offset, dataset, color in zip((-width / 2, width / 2), datasets, palette):
        heights = frame.loc[frame["dataset"].eq(dataset)].set_index("method").loc[methods, "n_retrieved"]
        ax.bar(x + offset, heights.to_numpy(dtype=float), width=width, color=color, label=labels[dataset])
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_ylabel("Retrieved epithelial cells")
    ax.legend(frameon=False, fontsize=6)
    save(fig, destination, dpi)


def plain(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_umap(path: Path, methods: list[str], destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path)
    missing = [method for method in methods if method not in frame.columns]
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    panels = ["Program"] + methods
    columns = 4
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(14 * CM, 3.3 * rows * CM * 2.2), squeeze=False)
    xy = frame[["umap_1", "umap_2"]].to_numpy()
    score = frame["scanpy_score"].to_numpy(dtype=float)
    order = np.argsort(score)
    for ax, panel in zip(axes.ravel(), panels):
        if panel == "Program":
            ax.scatter(xy[order, 0], xy[order, 1], c=score[order], cmap="viridis", s=0.2, linewidths=0, rasterized=True)
        else:
            ax.scatter(xy[:, 0], xy[:, 1], c="#D9D9D9", s=0.15, linewidths=0, rasterized=True)
            selected = frame[panel].astype(str).isin(["True", "true", "1"]) | (frame[panel] == True)
            ax.scatter(xy[selected, 0], xy[selected, 1], c="#E31A1C", s=0.35, linewidths=0, rasterized=True)
        ax.set_title(panel, fontsize=6)
        plain(ax)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    save(fig, destination, dpi)


def plot_program(path: Path, destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path)
    datasets = list(dict.fromkeys(frame["dataset"].astype(str)))
    methods = list(dict.fromkeys(frame["method"].astype(str)))
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2 * len(datasets) * CM, 6.5 * CM), sharey=True)
    for ax, dataset in zip(np.atleast_1d(axes), datasets):
        part = frame.loc[frame["dataset"].eq(dataset)]
        values = [part.loc[part["method"].eq(method), "scanpy_score"].to_numpy() for method in methods]
        ax.boxplot(values, showfliers=False, widths=0.6)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_title(dataset, fontsize=7)
        ax.set_ylabel("Six-gene program score")
    save(fig, destination, dpi)


def plot_bottom(path: Path, destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path, usecols=["group", "gene", "expression"])
    genes = list(dict.fromkeys(frame["gene"].astype(str)))
    groups = list(dict.fromkeys(frame["group"].astype(str)))
    fig, axes = plt.subplots(len(groups), 1, figsize=(12 * CM, 2.3 * len(groups) * CM), sharex=True)
    for ax, group in zip(axes, groups):
        part = frame.loc[frame["group"].eq(group)]
        values = [part.loc[part["gene"].eq(gene), "expression"].to_numpy() for gene in genes]
        ax.boxplot(values, showfliers=False, widths=0.55)
        ax.set_ylabel(group, fontsize=6)
    axes[-1].set_xticks(range(1, len(genes) + 1))
    axes[-1].set_xticklabels(genes, rotation=45, ha="right")
    save(fig, destination, dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot triple-positive retrieval figures")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    dpi = int(cfg["figures"]["dpi"])
    scatter = int(cfg["figures"]["scatter_dpi"])
    out = HERE / "results" / "figures"
    tables = HERE / "results" / "tables"
    spec = cfg["query"]
    plot_markers(tables / "dotplot_markers.csv", out / "query_markers.png", dpi)
    plot_composition(tables / "retrieved_composition.csv", out / "query_composition.png", dpi)
    plot_counts(tables / "hit_counts.csv", out / "query_hit_counts.png", dpi)
    for target in spec["targets"]:
        plot_umap(resolve(root, target["umap"]), spec["umap_methods"], out / f"query_umap_{target['id']}.png", scatter)
    plot_program(resolve(root, spec["program_scores"]), out / "query_program.png", dpi)
    plot_bottom(resolve(root, spec["bottom_expression"]), out / "query_bottom.png", dpi)


if __name__ == "__main__":
    main()
