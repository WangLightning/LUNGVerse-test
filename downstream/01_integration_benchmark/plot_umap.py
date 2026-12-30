# -*- coding: utf-8 -*-
"""Draw one UMAP panel per cohort from coordinates stored as Umap_<file_id>.npy.

Both cohorts show all 14 representations, ordered by total score.
Cell coordinates are read from umap_dir and are not written into results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from scanpy.plotting._utils import _set_default_colors_for_categorical_obs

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


def file_stems(cfg: dict) -> dict[str, str]:
    return {item["id"]: str(item.get("file_id", item["id"])) for item in cfg["models"]}


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "svg.fonttype": "none",
    })


def labels(cfg: dict) -> dict[str, str]:
    return {item["id"]: item["label"] for item in cfg["models"]}


def category_colors(series: pd.Series) -> tuple[list[str], list[str], np.ndarray]:
    data = ad.AnnData(obs=pd.DataFrame({"label": series.astype("category")}))
    _set_default_colors_for_categorical_obs(data, "label")
    cats = list(data.obs["label"].cat.categories)
    palette = [str(color) for color in data.uns["label_colors"]]
    codes = series.astype("category").cat.reorder_categories(cats).cat.codes.to_numpy()
    return cats, palette, np.asarray(palette, dtype=object)[codes]


def load_obs(path: Path, columns: list[str]) -> pd.DataFrame:
    data = ad.read_h5ad(path, backed="r")
    missing = [column for column in columns if column not in data.obs.columns]
    if missing:
        raise KeyError(f"{path} is missing columns {missing}")
    obs = data.obs[columns].copy()
    data.file.close()
    return obs


def load_xy(umap_dir: Path, model_id: str, n_cells: int) -> np.ndarray:
    path = umap_dir / f"Umap_{model_id}.npy"
    xy = np.load(path)
    if xy.shape != (n_cells, 2):
        raise ValueError(f"{path} has shape {xy.shape}, expected {(n_cells, 2)}")
    return xy


def limits(xy: np.ndarray, pad: float = 0.04):
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    lo = lo - pad * span
    hi = hi + pad * span
    return (float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))


def plain(ax) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def add_legend(ax, cats, palette, title, ncol, loc, anchor, labelspacing):
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor="none", markersize=3.2, linestyle="None")
        for color in palette
    ]
    legend = ax.legend(
        handles,
        cats,
        title=title,
        loc=loc,
        bbox_to_anchor=anchor,
        ncol=ncol,
        frameon=False,
        fontsize=5,
        title_fontsize=6,
        handletextpad=0.3,
        labelspacing=labelspacing,
        columnspacing=0.8,
        borderaxespad=0.0,
    )
    legend.get_title().set_ha("center")
    return legend


def scatter(ax, xy, colors, order, point_size) -> None:
    ax.scatter(xy[order, 0], xy[order, 1], c=colors[order], s=point_size, linewidths=0, rasterized=True)
    xlim, ylim = limits(xy)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    plain(ax)


def order_by_score(cfg: dict, cohort_name: str, model_ids: list[str]) -> list[str]:
    frame = pd.read_csv(HERE / "results" / "tables" / f"metrics_{cohort_name}.csv", index_col=0)
    bio = frame.loc[model_ids, cfg["bio_metrics"]].astype(float).mean(axis=1)
    batch = frame.loc[model_ids, cfg["batch_metrics"]].astype(float).mean(axis=1)
    total = cfg["bio_weight"] * bio + cfg["batch_weight"] * batch
    return list(total.sort_values(ascending=False).index)


def plot_cohort(cfg: dict, root: Path, cohort_name: str) -> None:
    cohort = cfg["cohorts"][cohort_name]
    adata_path = resolve(root, cohort["adata"])
    umap_dir = resolve(root, cohort["umap_dir"])
    rows = cohort["umap_rows"]
    obs = load_obs(adata_path, [row["column"] for row in rows])
    n_cells = len(obs)
    order = np.random.default_rng(0).permutation(n_cells)
    name = labels(cfg)
    stems = file_stems(cfg)
    model_ids = order_by_score(cfg, cohort_name, [item["id"] for item in cfg["models"]])
    palettes = {row["column"]: category_colors(obs[row["column"]]) for row in rows}
    coords = {model_id: load_xy(umap_dir, stems[model_id], n_cells) for model_id in model_ids}
    per_row = int(cfg["figures"]["umap_per_row"])
    n_blocks = int(np.ceil(len(model_ids) / per_row))
    width, height = cfg["figures"]["umap_cm"]
    fig = plt.figure(figsize=(width * CM, height * CM))
    height_ratios = []
    for _block in range(n_blocks):
        height_ratios.extend([0.14, 1.0, 1.0, 0.05])
    height_ratios.append(1.7)
    grid = fig.add_gridspec(
        len(height_ratios),
        per_row + 1,
        height_ratios=height_ratios,
        width_ratios=[0.28] + [1] * per_row,
        wspace=0.035,
        hspace=0.02,
        left=0.01,
        right=0.995,
        top=0.98,
        bottom=0.02,
    )
    for index, model_id in enumerate(model_ids):
        block, column = divmod(index, per_row)
        row0 = block * 4
        title = fig.add_subplot(grid[row0, column + 1])
        title.set_axis_off()
        title.text(0.5, 0.0, name[model_id], ha="center", va="bottom", fontsize=7, fontweight="bold", transform=title.transAxes)
        for row_index, row in enumerate(rows):
            ax = fig.add_subplot(grid[row0 + 1 + row_index, column + 1])
            scatter(ax, coords[model_id], palettes[row["column"]][2], order, 0.08)
            if column == 0:
                ax.set_ylabel(row["title"], fontsize=6)
                ax.yaxis.set_label_position("left")
    legend_ax = fig.add_subplot(grid[-1, 1:])
    legend_ax.set_axis_off()
    # Stack the two legends. Long disease names do not fit beside the cell-type legend.
    anchors = (("upper center", (0.5, 1.02)), ("lower center", (0.5, -0.02)))
    legends = []
    for row, (loc, anchor) in zip(rows, anchors):
        cats, palette, _colors = palettes[row["column"]]
        legends.append(
            add_legend(
                legend_ax,
                cats,
                palette,
                row["title"],
                int(row["ncol"]),
                loc,
                anchor,
                0.25,
            )
        )
    for legend in legends[:-1]:
        legend_ax.add_artist(legend)
    path = HERE / "results" / "figures" / f"umap_{cohort_name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg["figures"].get("umap_dpi", cfg["figures"]["dpi"]), facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot integration UMAPs from stored coordinates")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    parser.add_argument("--cohort", choices=["healthy", "disease", "both"], default="both")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    names = ("healthy", "disease") if args.cohort == "both" else (args.cohort,)
    for cohort_name in names:
        plot_cohort(cfg, root, cohort_name)


if __name__ == "__main__":
    main()
