# -*- coding: utf-8 -*-
"""Epithelial-state figures for Fig. 6b-h and Supplementary Figs. S14-S15.

Cell coordinates stay under root. Public tables are compositions, markers,
enrichment terms, and gene fold changes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
PATHWAY_COLOR = {
    "shared up": "#1b9e77",
    "shared down": "#7570b3",
    "cancer up": "#e41a1c",
    "cancer down": "#ff7f00",
    "ILD up": "#377eb8",
    "ILD down": "#a65628",
}
PATHWAY_LABEL = {
    "shared up": "Shared up",
    "shared down": "Shared down",
    "cancer up": "Cancer-specific up",
    "cancer down": "Cancer-specific down",
    "ILD up": "ILD-specific up",
    "ILD down": "ILD-specific down",
}


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def root_of(cfg: dict, override: Path | None) -> Path:
    """Require an absolute --root. config does not store a filesystem path."""
    del cfg
    if override is None:
        raise ValueError("--root is required")
    root = Path(override)
    if not root.is_absolute():
        raise ValueError(f"root must be absolute, got {root}")
    return root


def resolve(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })


def save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def legend_from(fig, labels, colors, ncol, anchor=(0.5, -0.02)):
    pairs = pd.DataFrame({"label": labels, "color": colors}).drop_duplicates("label")
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=row.color,
                   markeredgecolor="none", markersize=4, label=row.label)
        for row in pairs.itertuples(index=False)
    ]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=ncol,
               fontsize=5.5, bbox_to_anchor=anchor)


def scatter_umap(frame: pd.DataFrame, path: Path, dpi: int, size: float, ncol: int) -> None:
    drawn = frame.sort_values("draw_order") if "draw_order" in frame.columns else frame
    fig, ax = plt.subplots(figsize=(7.6 * CM, 7.2 * CM))
    ax.scatter(drawn["x"], drawn["y"], c=drawn["color_hex"], s=size, linewidths=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend_from(fig, frame["label"], frame["color_hex"], ncol)
    save(fig, path, dpi)


def plot_query(frame: pd.DataFrame, path: Path, dpi: int) -> None:
    order = ["background"] + [name for name in frame["panel"].drop_duplicates() if name != "background"]
    fig, ax = plt.subplots(figsize=(7.6 * CM, 7.2 * CM))
    for name in order:
        block = frame.loc[frame["panel"].eq(name)]
        if "draw_order" in block.columns:
            block = block.sort_values("draw_order")
        size = 0.03 if name == "background" else 0.6
        color = "#d9d9d9" if name == "background" else block["color_hex"]
        ax.scatter(block["x"], block["y"], c=color, s=size, linewidths=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    shown = frame.loc[~frame["panel"].eq("background")]
    legend_from(fig, shown["panel"], shown["color_hex"], 2)
    save(fig, path, dpi)


def plot_bars(frame: pd.DataFrame, path: Path, table_path: Path, dpi: int) -> None:
    rows = frame.sort_values("order_row")["row_label"].drop_duplicates().tolist()
    cols = frame.sort_values("order_col")["col_label"].drop_duplicates().tolist()
    colors = frame.groupby("col_label", sort=False)["color_hex"].first()
    fig, ax = plt.subplots(figsize=(7.8 * CM, 5.2 * CM))
    width = 0.8 / max(len(cols), 1)
    for index, col in enumerate(cols):
        block = frame.loc[frame["col_label"].eq(col)].set_index("row_label").reindex(rows)
        ax.bar(
            np.arange(len(rows)) + index * width, block["value"].fillna(0),
            width=width * 0.92, color=colors.get(col, "#333333"), label=col,
        )
    ax.set_xticks(np.arange(len(rows)) + width * (len(cols) - 1) / 2)
    ax.set_xticklabels(rows, rotation=25, ha="right", fontsize=5.5)
    ax.set_ylabel("Fraction")
    ax.legend(frameon=False, fontsize=5, loc="upper right")
    frame[["row_label", "col_label", "value", "n_cells"]].to_csv(table_path, index=False)
    save(fig, path, dpi)


def plot_markers(frame: pd.DataFrame, path: Path, table_path: Path, dpi: int) -> None:
    genes = frame.drop_duplicates("gene")["gene"].tolist()
    groups = frame.drop_duplicates("group")["group"].tolist()
    mean = frame.pivot(index="group", columns="gene", values="mean").reindex(index=groups, columns=genes)
    fraction = frame.pivot(index="group", columns="gene", values="fraction").reindex(index=groups, columns=genes)
    scaled = mean.copy()
    for gene in genes:
        row = scaled[gene].astype(float)
        lo, hi = row.min(), row.max()
        scaled[gene] = 0 if hi <= lo else (row - lo) / (hi - lo)
    fig, ax = plt.subplots(figsize=(12.4 * CM, 5.4 * CM))
    for i, group in enumerate(groups):
        for j, gene in enumerate(genes):
            ax.scatter(
                j, i, s=8 + 36 * float(fraction.loc[group, gene]),
                c=[float(scaled.loc[group, gene])], cmap="Reds", vmin=0, vmax=1,
                linewidths=0.2, edgecolors="black",
            )
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=60, ha="right", fontsize=5, fontstyle="italic")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups, fontsize=5.5)
    ax.set_xlim(-0.6, len(genes) - 0.4)
    ax.set_ylim(len(groups) - 0.4, -0.6)
    frame[["gene", "program", "group", "mean", "fraction"]].to_csv(table_path, index=False)
    save(fig, path, dpi)


def plot_horizontal(terms, values, colors, path: Path, table: pd.DataFrame, table_path: Path, xlabel: str, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(8.6 * CM, 7.2 * CM))
    ax.barh(np.arange(len(terms)), values, color=colors, height=0.72)
    ax.set_yticks(np.arange(len(terms)))
    ax.set_yticklabels(terms, fontsize=5.5)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.6, len(terms) - 0.4)
    table.to_csv(table_path, index=False)
    save(fig, path, dpi)


def plot_go(frame: pd.DataFrame, path: Path, table_path: Path, dpi: int) -> None:
    ordered = frame.sort_values("order", ascending=False)
    plot_horizontal(
        ordered["term"], ordered["value"], ordered["color_hex"], path,
        frame[["term", "value", "NES", "fdr"]], table_path,
        "Normalized enrichment score", dpi,
    )


def plot_quadrant(frame: pd.DataFrame, path: Path, table_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7.4 * CM, 6.6 * CM))
    drawn = frame.sort_values("draw_order") if "draw_order" in frame.columns else frame
    ax.scatter(drawn["x"], drawn["y"], c=drawn["color_hex"], s=4, linewidths=0)
    ax.axhline(0, color="#bdbdbd", lw=0.4)
    ax.axvline(0, color="#bdbdbd", lw=0.4)
    extremes = []
    for label, block in frame.groupby("label"):
        if str(label).lower() in {"not significant", "ns", "other"}:
            continue
        score = block["x"].abs() + block["y"].abs()
        extremes.append(block.loc[score.nlargest(2).index])
    if extremes:
        picked = pd.concat(extremes)
        for row in picked.itertuples(index=False):
            ax.text(row.x, row.y, row.gene, fontsize=4.5, fontstyle="italic")
    ax.set_xlabel("ILD vs healthy (log2 fold change)")
    ax.set_ylabel("LUAD vs healthy (log2 fold change)")
    pairs = pd.DataFrame({"label": frame["label"], "color": frame["color_hex"]}).drop_duplicates("label")
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=row.color,
                   markeredgecolor="none", markersize=4, label=row.label)
        for row in pairs.itertuples(index=False)
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    frame[["gene", "x", "y", "label"]].rename(columns={"x": "log2_ild", "y": "log2_cancer"}).to_csv(table_path, index=False)
    save(fig, path, dpi)


def plot_volcano(frame: pd.DataFrame, path: Path, table_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7.2 * CM, 6.4 * CM))
    drawn = frame.sort_values("draw_order") if "draw_order" in frame.columns else frame
    ax.scatter(drawn["x"], drawn["y"], c=drawn["color_hex"], s=3, linewidths=0, rasterized=True)
    top = frame.nlargest(12, "y")
    for row in top.itertuples(index=False):
        ax.text(row.x, row.y, row.gene, fontsize=4.5, fontstyle="italic")
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("|z|")
    legend_from(fig, frame["label"], frame["color_hex"], 2)
    frame[["gene", "x", "y", "fdr", "label"]].rename(columns={"x": "log2_fold_change", "y": "significance"}).to_csv(
        table_path, index=False
    )
    save(fig, path, dpi)


def plot_stack(frame: pd.DataFrame, path: Path, table_path: Path, dpi: int, legend_title: str) -> None:
    states = frame["state"].drop_duplicates().tolist()
    groups = frame["group"].drop_duplicates().tolist()
    counts = frame.pivot(index="state", columns="group", values="n").reindex(index=states, columns=groups).fillna(0)
    share = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    colors = frame.groupby("group", sort=False)["color_hex"].first()
    fig, ax = plt.subplots(figsize=(7.2 * CM, 4.8 * CM))
    left = np.zeros(len(states))
    for group in groups:
        ax.barh(states, share[group], left=left, color=colors.get(group, "#333333"), label=group, height=0.62)
        left = left + share[group].to_numpy()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction")
    ax.legend(title=legend_title, frameon=False, fontsize=4.5, title_fontsize=5, loc="center left",
              bbox_to_anchor=(1.02, 0.5))
    frame[["state", "group", "n"]].to_csv(table_path, index=False)
    save(fig, path, dpi)


def plot_disease_umap(frame: pd.DataFrame, path: Path, dpi: int) -> None:
    diseases = frame["disease"].drop_duplicates().tolist()
    ncol = 3
    nrow = int(np.ceil(len(diseases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12.6 * CM, 3.6 * nrow * CM))
    axes = np.atleast_1d(axes).ravel()
    for ax, disease in zip(axes, diseases):
        block = frame.loc[frame["disease"].eq(disease)]
        if "draw_order" in block.columns:
            block = block.sort_values("draw_order")
        ax.scatter(block["x"], block["y"], c=block["color_hex"], s=0.05, linewidths=0, rasterized=True)
        ax.set_title(disease, fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes[len(diseases):]:
        ax.axis("off")
    legend_from(fig, frame["label"], frame["color_hex"], 4, anchor=(0.5, -0.01))
    save(fig, path, dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot transitional and aberrant epithelial states")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    epi = cfg["epithelium"]
    figures = HERE / "results" / "figures"
    supp = figures / "supplement"
    tables = HERE / "results" / "tables"
    dpi = cfg["figures"]["dpi"]
    scatter_dpi = cfg["figures"]["scatter_dpi"]
    scatter_umap(pd.read_csv(resolve(root, epi["umap"])), figures / "umap_epithelium.png", scatter_dpi, 0.08, 3)
    plot_query(pd.read_csv(resolve(root, epi["query"])), figures / "umap_query.png", scatter_dpi)
    scatter_umap(pd.read_csv(resolve(root, epi["states"])), figures / "umap_states.png", scatter_dpi, 0.08, 3)
    plot_bars(
        pd.read_csv(resolve(root, epi["composition_query"])),
        figures / "composition_query.png", tables / "composition_query.csv", dpi,
    )
    plot_markers(
        pd.read_csv(resolve(root, epi["markers"])),
        figures / "markers.png", tables / "markers.csv", dpi,
    )
    plot_markers(
        pd.read_csv(resolve(root, epi["markers_supp"])),
        supp / "markers.png", tables / "markers_supp.csv", dpi,
    )
    plot_go(pd.read_csv(resolve(root, epi["go"])), figures / "go_krt17.png", tables / "go_krt17.csv", dpi)
    plot_quadrant(
        pd.read_csv(resolve(root, epi["quadrant"])),
        figures / "gene_quadrant.png", tables / "gene_quadrant.csv", dpi,
    )
    plot_volcano(pd.read_csv(resolve(root, epi["volcano"])), supp / "volcano.png", tables / "volcano.csv", dpi)
    pathway = pd.read_csv(resolve(root, epi["pathway"]))
    # Draw the pathway legend on the same figure.
    terms = pathway["term"].tolist()
    values = pathway["score"].to_numpy(float)
    colors = pathway["cls"].map(PATHWAY_COLOR)
    fig, ax = plt.subplots(figsize=(8.8 * CM, 7.4 * CM))
    ax.barh(np.arange(len(terms)), values, color=colors, height=0.72)
    ax.set_yticks(np.arange(len(terms)))
    ax.set_yticklabels(terms, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized enrichment score")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PATHWAY_COLOR[key], label=PATHWAY_LABEL[key])
        for key in PATHWAY_COLOR if key in set(pathway["cls"])
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5, loc="lower right")
    pathway[["term", "cls", "score"]].to_csv(tables / "pathway.csv", index=False)
    save(fig, supp / "pathway.png", dpi)
    plot_stack(
        pd.read_csv(resolve(root, epi["composition_disease"])),
        supp / "composition_disease.png", tables / "composition_disease.csv", dpi, "Disease",
    )
    plot_stack(
        pd.read_csv(resolve(root, epi["composition_dataset"])),
        supp / "composition_dataset.png", tables / "composition_dataset.csv", dpi, "Dataset",
    )
    plot_stack(
        pd.read_csv(resolve(root, epi["hits_dataset"])),
        supp / "hits_dataset.png", tables / "hits_dataset.csv", dpi, "Dataset",
    )
    plot_stack(
        pd.read_csv(resolve(root, epi["hits_author"])),
        supp / "hits_author.png", tables / "hits_author.csv", dpi, "Author label",
    )
    plot_disease_umap(
        pd.read_csv(resolve(root, epi["umap_disease"])),
        supp / "umap_by_disease.png", scatter_dpi,
    )


if __name__ == "__main__":
    main()
