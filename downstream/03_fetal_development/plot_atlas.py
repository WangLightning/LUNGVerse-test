# -*- coding: utf-8 -*-
"""Draw the fetal integration figures.

Fig. 4b is the LUNGVerse atlas colored by cell group, dataset, and stage.
Supplementary Fig. S7a is the 13-representation UMAP grid.
Supplementary Fig. S7b is the eight-metric scIB table.

Coordinates are read from root. The score table is the only table written here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.plots import bar

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
TITLES = {
    "Leiden NMI": "NMI",
    "Leiden ARI": "ARI",
    "Silhouette label": "ASW",
    "KBET": "kBET",
    "Graph connectivity": "GC",
    "Bio conservation": "Bio",
    "Batch correction": "Batch",
}
NEUTRAL = {"cLISI"}
NEUTRAL_FILL = "#EDEDED"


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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def labels(cfg: dict) -> dict[str, str]:
    return {item["id"]: item["label"] for item in cfg["models"]}


def scored_table(cfg: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per published model, sorted by total score."""
    name = labels(cfg)
    missing = [model_id for model_id in name if model_id not in frame.index]
    if missing:
        raise KeyError(f"metrics table is missing {missing}")
    use = frame.loc[list(name), cfg["metrics"]].astype(float).copy()
    use["Bio conservation"] = use[cfg["bio_metrics"]].mean(axis=1)
    use["Batch correction"] = use[cfg["batch_metrics"]].mean(axis=1)
    use["Total"] = cfg["bio_weight"] * use["Bio conservation"] + cfg["batch_weight"] * use["Batch correction"]
    use.index = [name[model_id] for model_id in use.index]
    return use.sort_values("Total", ascending=False)


def plot_table(cfg: dict, scored: pd.DataFrame, path: Path) -> None:
    width, height = cfg["figures"]["table_cm"]
    metric_groups = {column: "Bio conservation" for column in cfg["bio_metrics"]}
    metric_groups.update({column: "Batch correction" for column in cfg["batch_metrics"]})
    for column in ("Bio conservation", "Batch correction", "Total"):
        metric_groups[column] = "Aggregate score"
    shown = scored[list(metric_groups)].copy()
    shown.insert(0, "Method", shown.index)

    def column_color(column, values):
        if column in NEUTRAL:
            return lambda _value: NEUTRAL_FILL
        return normed_cmap(values, cmap=mpl.cm.PRGn, num_stds=2.5)

    def bar_text(ax, value, textprops=None, **kwargs):
        props = dict(textprops or {})
        if float(value) > 0.5:
            props["color"] = "white"
        return bar(ax, value, textprops=props, **kwargs)

    definitions = [
        ColumnDefinition(
            "Method",
            width=2.6,
            textprops={"ha": "left", "weight": "bold", "fontsize": 5.5},
        )
    ]
    for column in cfg["metrics"]:
        definitions.append(
            ColumnDefinition(
                column,
                title=TITLES.get(column, column),
                width=1,
                textprops={"ha": "center", "fontsize": 4.5, "bbox": {"boxstyle": "circle", "pad": 0.12}},
                cmap=column_color(column, shown[column]),
                group=metric_groups[column],
                formatter="{:.2f}",
            )
        )
    for index, column in enumerate(("Bio conservation", "Batch correction", "Total")):
        definitions.append(
            ColumnDefinition(
                column,
                title=TITLES.get(column, column),
                width=1.25,
                textprops={"ha": "center", "fontsize": 4.5},
                plot_fn=bar_text,
                plot_kw={
                    "cmap": mpl.cm.YlGnBu,
                    "plot_bg_bar": False,
                    "annotate": True,
                    "height": 0.9,
                    "formatter": "{:.2f}",
                    "textprops": {"fontsize": 4.5},
                },
                group="Aggregate score",
                border="left" if index == 0 else None,
            )
        )
    fig, ax = plt.subplots(figsize=(width * CM, height * CM))
    Table(
        shown,
        cell_kw={"linewidth": 0, "edgecolor": "k"},
        column_definitions=definitions,
        ax=ax,
        row_dividers=True,
        footer_divider=True,
        textprops={"fontsize": 5.0, "ha": "center"},
        row_divider_kw={"linewidth": 0.75, "linestyle": (0, (1, 5))},
        col_label_divider_kw={"linewidth": 0.75, "linestyle": "-"},
        column_border_kw={"linewidth": 0.75, "linestyle": "-"},
        footer_divider_kw={"linewidth": 0.75, "linestyle": "-"},
        index_col="Method",
    ).autoset_fontcolors(colnames=shown.columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg["figures"]["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def legend_handles(names: list[str], colors: dict[str, str], title: str):
    handles = [
        mpl.lines.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=colors[name],
            markeredgecolor="none", markersize=4, label=name,
        )
        for name in names if name in colors
    ]
    return handles, title


def plot_global(cfg: dict, root: Path, path: Path) -> None:
    """Three LUNGVerse panels: cell group, dataset, and developmental stage."""
    atlas = cfg["atlas"]
    panels = [
        ("Cell group", resolve(root, atlas["global_lineage"]), True),
        ("Dataset", resolve(root, atlas["global_dataset"]), False),
        ("Stage (pcw)", resolve(root, atlas["global_stage"]), False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5 * CM, 6.4 * CM))
    for ax, (title, source, capitalize) in zip(axes, panels):
        frame = pd.read_csv(source)
        frame = frame.sort_values("draw_order")
        ax.scatter(frame["x"], frame["y"], c=frame["color_hex"], s=0.05, linewidths=0, rasterized=True)
        bare(ax)
        ax.set_title(title, fontsize=7, pad=2)
        if title.startswith("Stage"):
            values = pd.to_numeric(frame["label"], errors="coerce")
            norm = Normalize(vmin=float(np.nanmin(values)), vmax=float(np.nanmax(values)))
            mappable = ScalarMappable(norm=norm, cmap="viridis")
            cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.02)
            cbar.set_ticks([4, 8, 12, 16, 20])
            cbar.ax.tick_params(labelsize=6)
        else:
            colors = frame.groupby(frame["label"].astype(str), sort=False)["color_hex"].first().to_dict()
            order = [name.capitalize() if capitalize else name for name in colors]
            mapped = {name.capitalize() if capitalize else name: color for name, color in colors.items()}
            handles, _ = legend_handles(order, mapped, title)
            ax.legend(handles=handles, frameon=False, fontsize=5, loc="lower center",
                      bbox_to_anchor=(0.5, -0.18), ncol=3 if capitalize else 2)
    fig.savefig(path, dpi=cfg["figures"]["scatter_dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def rgba_for(values: pd.Series, order: list[str], palette: dict[str, str]) -> np.ndarray:
    codes = pd.Categorical(values.astype(str), categories=order).codes
    if (codes < 0).any():
        unknown = sorted(set(values.astype(str)) - set(order))
        raise ValueError(f"sample has labels outside the config palette: {unknown}")
    return np.asarray(mpl.colors.to_rgba_array([palette[name] for name in order]))[codes]


def plot_models(cfg: dict, root: Path, path: Path) -> None:
    """Thirteen representations, three rows: cell group, dataset, stage."""
    atlas = cfg["atlas"]
    sample = pd.read_csv(resolve(root, atlas["sample"]))
    umap_dir = resolve(root, atlas["umap_dir"])
    coords = {}
    for item in cfg["models"]:
        umap_path = umap_dir / f"Umap_{item['id']}.npy"
        xy = np.load(umap_path)
        if len(xy) != len(sample):
            raise ValueError(f"{umap_path} has {len(xy)} rows, sample has {len(sample)}")
        coords[item["label"]] = xy
    groups = sample["cell_group"].astype(str)
    datasets = sample["dataset"].astype(str)
    stage = pd.to_numeric(sample["stage_pcw"], errors="coerce").to_numpy(dtype=np.float64)
    group_rgba = rgba_for(groups, cfg["cell_groups"], cfg["cell_group_colors"])
    dataset_rgba = rgba_for(datasets, cfg["datasets"], cfg["dataset_colors"])
    n = len(sample)
    group_order = np.concatenate([
        np.flatnonzero(groups.to_numpy() == name) for name in cfg["cell_group_draw"]
    ])
    dataset_order = np.random.default_rng(0).permutation(n)
    stage_order = np.argsort(stage, kind="mergesort")
    norm = Normalize(vmin=float(np.nanmin(stage)), vmax=float(np.nanmax(stage)))
    rows = [
        ("Cell group", group_rgba, group_order, False),
        ("Dataset", dataset_rgba, dataset_order, False),
        ("Stage (pcw)", stage, stage_order, True),
    ]
    per_row = 7
    blocks = [cfg["models"][start:start + per_row] for start in range(0, len(cfg["models"]), per_row)]
    height_ratios = []
    for block_index in range(len(blocks)):
        if block_index:
            height_ratios.append(0.18)
        height_ratios.append(0.16)
        height_ratios.extend([1.0, 1.0, 1.0])
    fig = plt.figure(figsize=(18.0 * CM, 17.2 * CM))
    grid = fig.add_gridspec(
        len(height_ratios), per_row + 1,
        height_ratios=height_ratios,
        width_ratios=[0.28] + [1.0] * per_row,
        wspace=0.03, hspace=0.02,
        left=0.04, right=0.995, top=0.985, bottom=0.13,
    )
    grid_row = 0
    limits = {}
    for label, xy in coords.items():
        pad_x = 0.04 * (xy[:, 0].max() - xy[:, 0].min() + 1e-6)
        pad_y = 0.04 * (xy[:, 1].max() - xy[:, 1].min() + 1e-6)
        limits[label] = (
            (xy[:, 0].min() - pad_x, xy[:, 0].max() + pad_x),
            (xy[:, 1].min() - pad_y, xy[:, 1].max() + pad_y),
        )
    for block_index, block in enumerate(blocks):
        if block_index:
            grid_row += 1
        for column, item in enumerate(block):
            ax = fig.add_subplot(grid[grid_row, column + 1])
            ax.set_axis_off()
            ax.text(0.5, 0.05, item["label"], ha="center", va="bottom", fontsize=7,
                    fontweight="bold", transform=ax.transAxes)
        grid_row += 1
        for row_title, color, order, continuous in rows:
            ax_label = fig.add_subplot(grid[grid_row, 0])
            ax_label.set_axis_off()
            ax_label.text(0.98, 0.5, row_title, rotation=90, ha="right", va="center",
                          fontsize=6, fontweight="bold", transform=ax_label.transAxes)
            for column, item in enumerate(block):
                ax = fig.add_subplot(grid[grid_row, column + 1])
                xy = coords[item["label"]]
                if continuous:
                    ax.scatter(xy[order, 0], xy[order, 1], c=color[order], cmap="viridis",
                               norm=norm, s=0.04, linewidths=0, rasterized=True)
                else:
                    ax.scatter(xy[order, 0], xy[order, 1], c=color[order],
                               s=0.04, linewidths=0, rasterized=True)
                ax.set_xlim(limits[item["label"]][0])
                ax.set_ylim(limits[item["label"]][1])
                bare(ax)
            grid_row += 1
    group_handles = [
        mpl.lines.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=cfg["cell_group_colors"][name],
            markeredgecolor="none", markersize=4, label=name.capitalize(),
        )
        for name in cfg["cell_groups"]
    ]
    dataset_handles = [
        mpl.lines.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=cfg["dataset_colors"][name],
            markeredgecolor="none", markersize=4, label=name,
        )
        for name in cfg["datasets"]
    ]
    ax_group = fig.add_axes([0.04, 0.005, 0.40, 0.11])
    ax_group.axis("off")
    ax_group.legend(handles=group_handles, frameon=False, fontsize=6, loc="center",
                    ncol=3, title="Cell group", title_fontsize=6)
    ax_data = fig.add_axes([0.46, 0.005, 0.24, 0.11])
    ax_data.axis("off")
    ax_data.legend(handles=dataset_handles, frameon=False, fontsize=6, loc="center",
                   ncol=1, title="Dataset", title_fontsize=6)
    cax = fig.add_axes([0.76, 0.035, 0.18, 0.015])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), cax=cax, orientation="horizontal")
    cax.set_title("Stage (pcw)", fontsize=6, pad=2)
    cbar.set_ticks([4, 8, 12, 16, 20])
    cax.tick_params(labelsize=5)
    fig.savefig(path, dpi=cfg["figures"]["model_umap_dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the fetal integration UMAPs and scIB table")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    figures = HERE / "results" / "figures"
    tables = HERE / "results" / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(resolve(root, cfg["atlas"]["metrics"]), index_col=0)
    scored = scored_table(cfg, metrics)
    id_of = {label: model_id for model_id, label in labels(cfg).items()}
    metrics.loc[[id_of[name] for name in scored.index], cfg["metrics"]].to_csv(tables / "metrics_fetal.csv")
    plot_table(cfg, scored, figures / "scores_fetal.png")
    row = scored.loc["LUNGVerse", ["Bio conservation", "Batch correction", "Total"]]
    print("LUNGVerse", row.round(3).to_dict())
    plot_global(cfg, root, figures / "umap_fetal.png")
    plot_models(cfg, root, figures / "umap_models.png")


if __name__ == "__main__":
    main()
