# -*- coding: utf-8 -*-
"""Redraw the Mellors neutrophil and Zuani malignant case reviews.

Reads coordinates and scores from root. Writes PNG files under results/figures.
Cell coordinates are not written into results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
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


def plain(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)


def scatter_frame(frame: pd.DataFrame, ax, point_size: float) -> None:
    ordered = frame.sort_values("draw_order")
    colors = ordered["color_hex"].astype(str).map(lambda color: color if color.startswith("#") else f"#{color}")
    ax.scatter(ordered["x"], ordered["y"], c=colors, s=point_size, linewidths=0, rasterized=True)
    plain(ax)


def categorical(frame: pd.DataFrame) -> bool:
    labels = frame["label"].astype(str).unique()
    return not all(text.replace(".", "", 1).replace("-", "", 1).isdigit() for text in labels)


def panel_title(panel: str) -> str:
    if panel.startswith("Zero-shot"):
        return "LUNGVerse embedding"
    if panel.startswith("All cells"):
        return "All cells"
    return panel


def add_legend(ax, frame: pd.DataFrame) -> None:
    if not categorical(frame):
        return
    seen = []
    colors = {}
    for label, color in zip(frame["label"].astype(str), frame["color_hex"].astype(str)):
        if label not in colors:
            colors[label] = color if str(color).startswith("#") else f"#{color}"
            seen.append(label)
    if len(seen) > 12:
        return
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[label], markeredgecolor="none", markersize=3.2)
        for label in seen
    ]
    ax.legend(handles, seen, frameon=False, fontsize=4.5, loc="lower left", borderaxespad=0.1)


def plot_panels(path: Path, destination: Path, dpi: int, point_size: float, ncol: int | None = None) -> None:
    frame = pd.read_csv(path)
    panels = list(dict.fromkeys(frame["panel"].astype(str)))
    columns = ncol or len(panels)
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns * CM, 4.4 * rows * CM), squeeze=False)
    flat = axes.ravel()
    for ax, panel in zip(flat, panels):
        part = frame.loc[frame["panel"].astype(str) == panel]
        scatter_frame(part, ax, point_size)
        ax.set_title(panel_title(panel), fontsize=6)
        add_legend(ax, part)
    for ax in flat[len(panels):]:
        ax.axis("off")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {destination}")


def plot_dot(path: Path, destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path)
    rows = list(dict.fromkeys(frame["row_label"].astype(str)))
    cols = list(dict.fromkeys(frame["col_label"].astype(str)))
    lookup = {
        (str(row.row_label), str(row.col_label)): row
        for row in frame.itertuples(index=False)
    }
    fig, ax = plt.subplots(figsize=(1.15 * len(cols) * CM * 3.2, 0.7 * len(rows) * CM * 4.5))
    for row_index, row_name in enumerate(rows):
        for col_index, col_name in enumerate(cols):
            item = lookup[(row_name, col_name)]
            color = str(item.color_hex)
            if not color.startswith("#"):
                color = f"#{color}"
            ax.scatter(col_index, len(rows) - 1 - row_index, s=28 + 18 * float(item.value), c=color, linewidths=0)
            ax.text(col_index, len(rows) - 1 - row_index, f"{float(item.value):.2f}", ha="center", va="center", fontsize=4.5, color="black")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(reversed(rows)))
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {destination}")
    summary = frame.drop(columns=[column for column in frame.columns if column == "color_hex"])
    table = HERE / "results" / "tables" / f"{destination.stem}.csv"
    summary.to_csv(table, index=False)


def plot_scores(path: Path, destination: Path, dpi: int) -> None:
    frame = pd.read_csv(path, usecols=["group", "cnv_score", "at2_program"])
    groups = ["Malignant", "AT2"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4 * CM, 6.2 * CM))
    for ax, column, title in zip(axes, ("cnv_score", "at2_program"), ("inferCNV score", "AT2 program")):
        values = [frame.loc[frame["group"].eq(group), column].to_numpy() for group in groups]
        parts = ax.violinplot(values, showmedians=True, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor("#9ECAE1")
            body.set_edgecolor("none")
            body.set_alpha(0.9)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(groups)
        ax.set_ylabel(title)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the two annotation case reviews")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    dpi = int(cfg["figures"]["scatter_dpi"])
    table_dpi = int(cfg["figures"]["dpi"])
    out = HERE / "results" / "figures"
    mellors = cfg["audit"]["mellors"]
    zuani = cfg["audit"]["zuani"]
    plot_panels(resolve(root, mellors["annotation"]), out / "audit_mellors_annotation.png", dpi, 0.15)
    plot_panels(resolve(root, mellors["markers"]), out / "audit_mellors_markers.png", dpi, 0.4, ncol=3)
    plot_dot(resolve(root, mellors["dotplot"]), out / "audit_mellors_dotplot.png", table_dpi)
    plot_panels(resolve(root, zuani["annotation"]), out / "audit_zuani_annotation.png", dpi, 0.2)
    plot_scores(resolve(root, zuani["scores"]), out / "audit_zuani_scores.png", table_dpi)
    plot_panels(resolve(root, zuani["cnv"]), out / "audit_zuani_cnv.png", dpi, 0.3)
    plot_panels(resolve(root, zuani["markers"]), out / "audit_zuani_markers.png", dpi, 0.4, ncol=4)


if __name__ == "__main__":
    main()
